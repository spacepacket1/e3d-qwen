# Retraining adapters

The server answers with the base model until a request names a LoRA adapter (`X-Adapter-Path`). This is the part
that keeps those adapters fresh: once a week (or whenever you like) it pulls new data, decides whether a retrain is
worth the downtime, trains, checks the result against the last good run, and only then swaps the adapter in.

You bring one thing: a **data hook** for each agent. Everything else is configuration.

```sh
cp training/training.example.toml training/training.toml
$EDITOR training/training.toml
python3 training/train_adapter.py check --config training/training.toml
python3 training/run_training.py        --config training/training.toml --dry-run   # extract + gate; changes nothing
python3 training/run_training.py        --config training/training.toml             # the real run
```

Run it from your own weekly cron or launchd job. Use the Python from the e3d-qwen `.venv` (it has `mlx_lm`).

## The data hook

Each `[[agent]]` has an `extract_command`: any program that writes these files into `$DATA_DIR`
(`<data_dir>/<agent>`):

| File | Required | Content |
|---|---|---|
| `train.jsonl`, `valid.jsonl`, `test.jsonl` | yes | one JSON object per line, in a format `mlx_lm.lora` accepts (`{"messages": [...]}` or `{"text": "..."}`) |
| `label_dist.json` | no, but needed for gating | `{"real_count": N, ...}`: how many *real* (not synthetic) examples there are |

The hook runs with `AGENT`, `DATA_DIR`, `TRAINING_DATA_ROOT` and `E3D_QWEN_HOME` set, in the agent's `cwd`, with the
agent's `env` / `env_file`. `training/example_extract.py` is the smallest possible hook (split a JSONL file); copy it
for your own data source. The hooks e3d runs for its own agents read a private database and are not part of this repo.

## What a run does

1. **Disk check** (`min_free_gb`).
2. **Extract and gate.** For each agent: run the hook, then `training_gate.py` decides. Train if the real example count
   grew by at least 50 since the last run, or the last run is 21+ days old, or `FORCE_TRAIN=1`
   (`MIN_NEW_REAL_EXAMPLES` and `MAX_TRAINING_AGE_DAYS` override the numbers). If no agent qualifies, nothing is
   stopped and the run exits 0. This exists because retraining on unchanged data only re-rolls eval noise.
3. **Pause the scheduler.** Creates `state/MAINTENANCE`, then waits until no window is running and the server queue
   is empty for three polls in a row (`drain_timeout_seconds`, then it proceeds with a warning).
   `training.toml`'s `state_dir` must equal the scheduler's, or the scheduler won't see the flag.
4. **Free the GPU.** Stops the server's launchd agent (`server_label`). Leave `server_label` empty if you run the server
   yourself; then stop it before training.
5. **Train each agent** into `<adapter>.new` with a generated `mlx_lm` config. The live adapter is untouched.
6. **Check.** Evaluate on `test.jsonl`. If the test loss is more than `regression_tolerance` (5%) worse than the last
   run with status `ok`, discard the new adapter (`rolled_back`).
7. **Promote.** Otherwise rename the live adapter to `<adapter>_backup_<timestamp>` and rename the new one into
   place. Rename is atomic, so the server never reads a half-written adapter. Prune old backups yourself.
8. **Bring the server back**, wait for `/health`, remove `MAINTENANCE`. The flag is removed on every exit path,
   including Ctrl-C, but only if this run created it.

Results go to `state/training_runs.jsonl` (one line per run) and `state/last_training_status.json`.
A run that does not have enough data (`min_train_examples`, default 10), or whose trainer crashes, leaves the
adapter and the runs log alone and reports `skipped` / `failed`.

**The server loads adapters per request**, so a promoted adapter is used from the next request that names it.
Harnesses point at `adapters/<adapter_name>` (default `<agent>_v1`).

## Differences from the original bash scripts

`train_adapter.py` and `run_training.py` replace `train_{scout,harvest,maps}_adapter.sh` and `cron_train_agents.sh`.
Same steps, same 5% rule, same rename-based promotion; in addition: one code path instead of three copies, the
hand-written `sed` over a YAML file is gone (the config is generated), a trainer that exits 0 without writing an adapter
is a failure instead of a crash, and the hard-coded paths, the stale `gunicorn7b` service and the maps-only
data-prep are no longer baked in.

## Tests

`tests/test_training.py` runs the whole pipeline against a fake `mlx_lm.lora`: promote, backup, regression
rollback, crash handling, the gate, the maintenance flag on error and interrupt, and the server being restarted. It
does **not** run a real training; do that once on your machine with a small dataset before trusting it.
