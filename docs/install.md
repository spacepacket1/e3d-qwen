# Install on a Mac mini

Requirements: Apple Silicon Mac (MLX needs it), macOS, Python 3.11–3.14 (3.14 is what this was run on), about
9 GB of free memory for the 7B 4-bit model plus a full prompt cache (about 4.5 GB right after load) (the reference machine has 24 GB).

## 1. Preview, then install

```sh
git clone <this repo> e3d-qwen && cd e3d-qwen
./install.sh            # dry run: prints every step, changes nothing
./install.sh --apply    # creates .venv, installs launchd agents, starts them
```

The installer refuses to proceed (without `--force`) if port 5050 is taken or if another e3d scheduler is already
loaded, because two schedulers would fight over the GPU. `./uninstall.sh` removes the agents again and leaves your
venv, state, logs and adapters alone.

The first server start downloads the model from Hugging Face, so give it a few minutes, then:

```sh
curl -s http://127.0.0.1:5050/health
tail -f logs/server.err.log logs/scheduler.log
```

The server answers with the **base model** until a request names an adapter (`X-Adapter-Path` header). It listens on
127.0.0.1 only; it has no authentication, so do not set `LLM_HOST=0.0.0.0` on a network you do not trust.

## 2. Tell the scheduler what to run

`scheduler/windows.toml` is created from `windows.example.toml`. Each `[[window]]` is a job that gets a time slice;
the scheduler runs one at a time so the GPU is never shared. Edit paths and commands for your own harnesses, then:

```sh
python3 scheduler/e3d_qwen_scheduler.py check --config scheduler/windows.toml
python3 scheduler/e3d_qwen_scheduler.py plan  --config scheduler/windows.toml --at "2026-12-07 06:10"
```

Pausing everything (for maintenance or training): `touch state/MAINTENANCE`. No new window starts; a running one
finishes. Remove the file to resume. While a window runs, `state/WINDOW_ACTIVE` holds the scheduler's pid, the window
name and a timestamp, so other jobs can wait for the server to go quiet.

## 3. Running headless

launchd *LaunchAgents* start when your user logs in, not at boot. For a Mac mini with no screen:

- Turn on automatic login for the account that owns the install (System Settings → Users & Groups), so the agents
  come back after a restart or power cut. (FileVault disables automatic login; decide which you need.)
- Keep it awake and bring it back after a power failure. Suggested settings (they need `sudo`, so the installer does not
  touch them): `sudo pmset -a sleep 0` and `sudo pmset -a autorestart 1`.
- Logs grow without bound (the server writes one JSON line per event). Rotate `logs/*.log` yourself, for example with
  `newsyslog`.

## Not yet verified

- A clean install on a second Mac, and the server running the base model through the scheduler end to end.
- `launchctl bootstrap` loading of the rendered agents (tested with `--no-load` only).
- That your harnesses give useful results on the base model with no adapter. A first check is in
  [`base-model-check.md`](base-model-check.md): format works for harvest and maps, scout is unproven.
