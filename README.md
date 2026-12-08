# e3d-qwen

Run a local Qwen model on a Mac mini and let several e3d agent harnesses share it, one job at a time.

This is the setup behind the e3d agents on a headless 24 GB Mac mini: an MLX server, a scheduler that gives each harness a
time slice, launchd files that keep both running, and the guard rails that stop two jobs from locking up the GPU.

![Four harnesses share one Qwen server on a 24 GB Mac mini: a scheduler gives each a window, one generation runs at a time](docs/img/e3d-qwen-diagram.png)

## What you get

- **A Qwen server** (`server/`): Flask on top of `mlx_lm`. Defaults to `Qwen2.5-7B-Instruct-4bit` (about 4.5 GB right after load, about 9 GB with a full
  prompt cache). Per-request LoRA adapters through the `X-Adapter-Path` header. Generation is
  single-flight; when the queue is full (`LLM_MAX_QUEUE_DEPTH`, default 3) callers get a 503 instead of piling on.
  A repetition-loop guard stops runaway generations. It listens on `127.0.0.1` only.
- **A window scheduler** (`scheduler/`): a TOML file says which job owns which minutes of the hour. Jobs run one at a
  time, at most once per hour (or per N-minute bucket), with timeouts that kill the whole process group. Cheap
  background jobs can run alongside. `touch state/MAINTENANCE` pauses everything.
- **launchd templates and an installer** (`launchd/`, `install.sh`, `uninstall.sh`): dry run by default.
- **Adapter retraining** (`training/`, see [`docs/training.md`](docs/training.md)): `run_training.py` pauses the
  scheduler, stops the server, trains each agent's LoRA adapter, rolls it back if the test loss got more than 5%
  worse, otherwise swaps it in atomically, then brings the server back. A gate skips retrains when there is no
  meaningful new data. You supply a small data hook per agent; `example_extract.py` shows how.
- **An eval** (`tools/eval_adapters.py`): replays held-out examples against the base model and against each adapter and
  scores both, so you can check a harness works on your Mac before you train anything.
- **Tests** (`tests/`): 92 tests, including one that checks the scheduler picks the same window as the original
  bash runner for every minute of a day.

## Quickstart

You need an Apple Silicon Mac, macOS, and Python 3.11–3.14 (3.14 is what this was run on; the installer prefers it).

```sh
git clone https://github.com/spacepacket1/e3d-qwen.git && cd e3d-qwen
./install.sh             # dry run: prints every step, changes nothing
./install.sh --apply     # creates .venv, installs two launchd agents, starts them
```

The first start downloads the model from Hugging Face, so give it a few minutes. Then:

```sh
curl -s http://127.0.0.1:5050/health
curl -s http://127.0.0.1:5050/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-Caller: quickstart' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":32}'
tail -f logs/server.err.log logs/scheduler.log
```

### Point the scheduler at your harnesses

```sh
cp scheduler/windows.example.toml scheduler/windows.toml     # install.sh does this for you
$EDITOR scheduler/windows.toml                               # paths, commands, hours
python3 scheduler/e3d_qwen_scheduler.py check --config scheduler/windows.toml
python3 scheduler/e3d_qwen_scheduler.py plan  --config scheduler/windows.toml --at "2026-12-07 06:10"
```

`check` validates the file and that each command exists. `plan` shows which window would own a given minute, so you
can see the schedule before it runs.

### The harnesses

The example config has a window for each. They are separate repos; clone the ones you want next to this one.

| Harness | What it does with Qwen | Example window |
|---|---|---|
| [e3d-trade](https://github.com/spacepacket1/e3d-trade) | scout and harvest agents over on-chain data, four times a day | `trade` |
| [e3d-maps](https://github.com/spacepacket1/e3d-maps) | capital-flow predictions, every hour | `maps` |
| [e3d-corp](https://github.com/spacepacket1/e3d-corp) | daily evidence and opportunity pass, plus a cheap fit-signal check | `corp-discovery`, `corp-fitsignal` |
| [e3d-pilot](https://github.com/spacepacket1/e3d-pilot) | nightly fleet discovery | `pilot-discover` |

Each harness reads its own settings (API keys, instance names) from its own env file. The scheduler loads an
`env_file` per window, so secrets stay out of the TOML.

## How the sharing works

- **One generation at a time.** Two heavy jobs on the GPU at once can crash the whole machine (a GPU firmware problem we hit on the reference Mac mini); the server serializes
  requests and the scheduler serializes jobs. Both exist on purpose.
- **Windows, not a free-for-all.** Exclusive windows are matched in file order and the first match owns that minute. A
  later window never runs in its place because an earlier one already ran this hour.
- **Tag your calls.** Send `X-Caller: <name>` and the server logs it, so you can see who is using the GPU
  (`QWEN_CALLER` in the e3d harnesses). Untagged calls are logged as `anon:<adapter>:<user-agent>`.
- **Maintenance.** `state/MAINTENANCE` blocks new windows; a running one finishes. `state/WINDOW_ACTIVE` holds the
  scheduler's pid, the window name and a timestamp, so a retraining script can wait for a quiet server.
- **Adapters.** The server answers with the base model until a request names an adapter. Each harness can ship its
  own LoRA adapter and select it per call. Adapters are not included in this repo (see below).

## Adapters and the prompt cache

KV computed under one LoRA adapter is not valid for another (the adapter changes the attention projections), so the
cache never shares it:

- Entries are keyed by the model plus an adapter *signature*: the adapter path and the weights file's modification time
  and size. A request on a different adapter misses; it cannot pick up another adapter's prefix.
- Promoting a retrained adapter at the same path changes the signature, so stale entries are never reused.
- The base model has its own signature, so base-model and adapter entries stay separate.
- Entries are not flushed on a swap. They share one LRU budget (`LLM_PROMPT_CACHE_MAX_TOKENS`, default 48,000 tokens,
  least recently used evicted first), so a large entry for one adapter can evict another's.
- A swap reloads the model with the new adapter (about 1.3-1.6 s on the reference machine); it is not a hot swap. The
  scheduler runs one project's window at a time, so swaps are infrequent. The larger cost is a cold prefill when an
  adapter's entry has been evicted.

See `server/prompt_cache.py`.

## Running headless

LaunchAgents start at login, not boot. For a Mac mini with no screen, turn on automatic login, and set
`sudo pmset -a sleep 0` and `sudo pmset -a autorestart 1`. Rotate `logs/*.log` yourself. Details are in
[`docs/install.md`](docs/install.md).

## Develop

```sh
PYTHONPATH=server:scheduler:training:tools python3 -m unittest discover -s tests
```

The server tests need `flask` and `mlx-lm` from `requirements.txt` for anything that imports the server itself; the
scheduler, loop guard, prompt cache and training gate tests need only the standard library.

## Status: what is and is not here

Working and tested: the scheduler, the installer (apply, repeat apply, backup of changed plists, uninstall, in a
sandbox), the server defaults.

Verified on a fresh clone with a new venv: the install dry run, the server answering the quickstart request, and the
prompt cache (a 9.7k-token prompt took 26.7 s the first time and 0.33 s when only the last line changed). That test
found, and `requirements.txt` now fixes, a version problem: an unpinned `mlx` made every request fail.

Not yet verified:

- a full `./install.sh --apply` on a second Mac, and `launchctl bootstrap` loading (tested with `--no-load` only; the
  dry run was tested beside a live install, where it correctly refuses to proceed)
- that each harness gives useful results on the **base model with no adapter**. The reference machine runs adapters
  trained on its own data. A first check ([`docs/base-model-check.md`](docs/base-model-check.md)) found harvest and
  maps produce well-formed output on the base model; scout was not shown to work (it rambled, and one of two replies did
  not parse). Quality of decisions was not measured.

Not included yet:

- **Adapters.** They were trained on e3d's own data. Whether to publish them is undecided.
- **e3d's own data hooks** for the scout, harvest, maps and story adapters (they read private databases). The
  training pipeline is here and configurable; you write the hook for your data.
- A **real training run** has not been done through the new scripts. The tests use a fake `mlx_lm.lora`.

## Reference numbers

From the machine this came from (24 GB Mac mini, 7B 4-bit): about 1,400 calls a day at roughly 28% GPU
utilization, decode around 27 tokens/second (an estimate). Long prompts (over 15k tokens) are about 14% of calls but
about 60% of busy time, mostly prefill. Yours will differ with your prompts.

## License

MIT, see [`LICENSE`](LICENSE).
