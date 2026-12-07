# Do the harnesses work on the base model (no adapters)?

Short answer from one machine on 2026-12-06: **partly, and not enough was measured to say "yes" for scout.**
This page records what was run, what it showed, and what it does not show. Reproduce it with
`tools/eval_adapters.py` (see its docstring) before you rely on any of it.

Setup: Qwen2.5-7B-Instruct-4bit on the reference Mac mini, temperature 0, max_tokens 6000 (what the harnesses send).
The scheduler was paused with `MAINTENANCE` for the runs, so nothing else generated on the GPU.

## What the runs showed

**Harvest (e3d-trade), 10 real production prompts replayed on the base model.** 10/10 replies were valid raw JSON
with the core keys the prompt asks for (`scan_timestamp`, `portfolio_summary`, `position_reviews`, `exit_candidates`).
2 of 10 omitted `stories_checked`, and the adapter's own replies omit it too from time to time. Median 53 s per call.
This is evidence the base model can follow harvest's output shape. It is **not** evidence it makes good exit decisions:
the decision metric had no variation in this sample, and there is no ground truth for a live position review.

**Scout (e3d-trade), real prompts: only 2 finished in the time allowed. Treat as "unproven", leaning "not ready".**
- One of the two replies was cut off mid-array and did not parse.
- Both replies were far longer than the adapter's (7.3k and 16.6k characters against 2.0k and 1.3k), which is also why
  they took 108 s and 289 s, against 34-81 s for production calls with similar prompt sizes.
- Two samples cannot give a rate. The point is that the base model does not show the same concise behavior and
  needs a proper run with many more prompts, and probably a prompt that caps the number of candidates, before scout is
  run without its adapter.

**Maps (e3d-maps), 23 held-out prompts.** 23/23 valid JSON with all four keys on the base model. The held-out set is
degenerate (every gold answer is `outflow` / `high`), so agreement says nothing about whether either model can
discriminate; the adapter's 100% means it learned the constant, and the base model's 65% on direction means it
sometimes answers `inflow`. Format works on base; usefulness is untested.

**Corp and pilot** have no adapters. They send no `X-Adapter-Path`, so they already run on the base model by
construction (corp's instance env and pilot's `run-fleet-discover.sh` both point at the local server; pilot's log shows
its nightly ideate step scoring candidates with the local model). The quality of their output was not evaluated here.

## A mistake worth knowing about

The first run scored the base model on the held-out `test.jsonl` files and found scout and harvest at 0% valid
structure. **That result is wrong as a verdict on the harnesses**, and I did not use it as one. `test.jsonl` holds the
compact prompt used for training (a ~150-character system prompt, no output schema, under 1k characters in total). The
live harness sends 12-63k characters and spells out `Output shape: {scan_timestamp, candidates[], ...}`. The base model
was being asked for a format nobody told it. What that run does show is that the adapter has learned the output format
and the base model has not, which is a fine reason to have adapters and not a reason to think the harness fails
without them.

So: **score with the prompts your harness really sends.** Your harness probably already logs them (e3d-trade writes
`logs/agent-raw.jsonl`, with the system prompt, user message and reply of every call); convert recent pairs to the
`{"messages": [system, user, assistant]}` shape, with the recorded reply as the reference, and pass
`--no-adapter-pass`. Agreement with a recorded reply measures "does it do what the adapter did", not "is it right".

## What this does not cover

- Quality of decisions (no ground truth was used). Only format, completeness, length and latency were measured.
- The tool-calling path of e3d-trade, which the harvest agent can use. Only the direct (no-tools) path was replayed.
- More than 10 prompts per agent, or any repeat of the scout run with a larger budget.
- A second machine.
