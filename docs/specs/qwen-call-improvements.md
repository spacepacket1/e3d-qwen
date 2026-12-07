# Spec: make the e3d harnesses call the shared Qwen server better

Status: draft for review. Nothing in the harness repos has been changed.
Evidence date: 2026-12-07. Numbers come from the server log (`llm_server.err.log`, last 24 h), the harness source, and
one controlled experiment described below. Anything not measured is labelled.

## Why

One Qwen server serves every harness one request at a time. GPU time is the scarce resource, so how a harness builds
its prompt decides how many jobs fit in a day. Two things are in scope: **performance** (GPU seconds per useful
result) and **effectiveness** (does the call return something the harness can use).

## What the server log says (24 h)

| Caller | Calls | GPU busy | Mean per call | Prefix reused | Notes |
|---|---|---|---|---|---|
| e3d-maps | 1,128 | 18,622 s | 16.5 s | 35% | 168 calls over 20k tokens use 12,048 s at 13% reuse |
| e3d-maps story enrichment (`anon:adapters_story_v1:node`) | 222 | 3,432 s | 15.5 s | 10% | untagged, 2 hit `finish_reason=length`, 2 loop-aborted |
| trading-floor (scout, harvest) | 17 | 1,687 s | 99 s | 8% | one loop-abort, one length cut-off |
| corp, pilot | 0 seen | | | | no calls in this window |

Maps is about 77% of GPU time. Within maps, the 168 large calls are 65% of its time. Model reloads are not the problem:
67 reloads cost 85 s in total.

## The controlled experiment (maps prefix order)

Maps sends `system prompt`, then a user message of `agent prompt + question + Context JSON`. The same ~20k-token context
goes to each question in a cycle, but each agent's own prompt comes first, so the server's prefix cache can reuse only the
shared system prompt (about 1.8k tokens). Observed live: bursts of 4 to 8 calls of ~22k tokens at 62 to 70 s each.

I replayed that shape on the live server with the real maps system prompt and four real agent prompts, a synthetic
~22k-token context, the maps adapter, scheduler paused. Only the order changed:

| Order | Call 1 | Call 2 | Call 3 | Call 4 | Prefix reused on calls 2 to 4 |
|---|---|---|---|---|---|
| Current: agent prompt, then context | 80.7 s | 74.5 s | 74.6 s | 73.8 s | 1,776 of ~24k tokens |
| Context first, agent prompt last | 75.3 s | 5.4 s | 8.0 s | 6.9 s | 22,252 of ~24k tokens |

Limits: the context was synthetic and `max_tokens` was 120, so decode time is understated. The saving is prefill, which
dominates these calls. The real data and real cycle shape were not replayed. Note the cache holds at most 48,000 tokens
(`LLM_PROMPT_CACHE_MAX_TOKENS`), so a context that large cannot be cached at all. A first attempt at ~50k tokens showed
no reuse for that reason.

**Estimate, not a measurement:** if the 168 large calls come in groups of four or more per context, as the burst above
did, reordering saves roughly 8,000 to 9,000 s a day, about a third of all GPU time.

## Replay of a real maps cycle (2026-12-07)

After the experiment above, I implemented the change behind `MAPS_CONTEXT_FIRST` in e3d-maps and replayed the 8
questions of a real cycle (real context fetched read-only, real agent prompts, the maps adapter, production sampling,
scheduler paused). The same 8 questions were sent in both layouts:

| Layout | Total time | Prompt tokens reused | Output valid |
|---|---|---|---|
| Agent prompt first (current) | 560 s | 14% | 8 of 8 |
| Context first | 83 s | 87% | 8 of 8 |

The real context was 43.6k characters, all of it `recent_stories`; the other six keys were empty that day. Prefix sharing
across the 8 prompts, measured without the GPU, went from 24% to 98% of characters.

**What this does not show:** all 8 replies were `null` ("no signal") in both layouts, so the comparison cannot say
whether the reordered prompt changes decisions when there is a signal to find. It shows the speedup is real on real
prompts and that the reordered prompt still parses. Replies were also cleaner: the default layout produced Markdown
fences and trailing commentary on some replies; context-first did not. Before enabling on a live runner, compare a day
of output validity and signal counts.

## Changes

### A. e3d-maps: context first (highest value)

1. `agents/base_agent.py` `build_prompt`: emit `Context JSON` first, then the agent prompt, then the question. Keep
   `sort_keys=True` so the context bytes are identical across agents. Do not put anything per-question (timestamps,
   the question text, the horizon) before the context.
2. Keep one shared `maps_system_prompt.md` as the system message for all agents (already true). If an agent needs
   different system text, move it into the agent prompt after the context.
3. Run the questions of one cycle back to back, grouped by context. Do not interleave with other windows.
4. Acceptance: on a replayed cycle, calls 2..N of a context show `reused_tokens` at or above 90% of `prompt_tokens`
   in the server log, and the parsed output of each agent is unchanged or better on the maps eval set.
5. Risk: adapters were trained with agent-prompt-first examples. Moving the order is a distribution shift. Check the
   output validity and `agree:` metrics with `tools/eval_adapters.py` on real replayed prompts before and after. If it
   drops, retrain the maps adapter with the new order (`docs/training.md`).

### B. e3d-maps: sampling and output shape

- Maps uses `temperature=0.4` and sends no `max_tokens`. Other harnesses use 0. Test 0 for the structured-output agents
  on the same replay set; non-determinism makes before/after comparisons noisy, and the client already strips code
  fences because Qwen does not reliably follow the "no fences" rule. Set an explicit `max_tokens` close to the real need
  (mean completion is about 730 characters) so a runaway cannot hold the GPU.
- Tag story enrichment with `X-Caller` (it shows as `anon:adapters_story_v1:node`).

### C. e3d-trade: prompt order and size

- Scout's user message starts with `Scout task <timestamp>`, portfolio and macro lines, then ~60k characters of story
  data. Everything before the data differs every run, so only the 8k-character system prompt is shared. This matters less
  than maps because scout runs a handful of times a day (17 calls, 1,687 s in the window). The better lever is size: 17k
  tokens takes about 100 s. Trim fields the model does not use (long addresses repeated per story, empty arrays) and cap
  candidates before the prompt is built.
- Harvest's system prompt contains run-specific text (prefix shared with the previous run is shorter than the system
  prompt in 29 of 29 pairs). Move volatile text out of the system message into the user message.
- Cap output with `max_tokens` per agent instead of 6,000 for both.
- Check the macro block of the live scout prompt: it printed `regime=greed` next to `Fear&Greed: 6/100 — Extreme Fear`.
  I did not trace the cause. It may be intended or a bug; verify, because the model is told to obey this block.
- Base-model readiness for scout is unproven (`docs/base-model-check.md`); do not drop the scout adapter on that basis.

### D. e3d-corp and e3d-pilot: be good neighbours

- corp (`lib/llm/localClient.js`): send `X-Caller`; retry with backoff on HTTP 503 (the server returns 503 when its queue
  is full, corp currently fails the call); keep `max_tokens` explicit (2,000 default is fine); default temperature 0.2
  is acceptable.
- pilot (`lib/providers/local`): add `X-Caller`, `max_tokens`, and retry on 503. It uses `curl -fsS -m 120`, and 120 s
  is shorter than one 100 s trade call plus queue wait, so it can time out while waiting. Raise it or retry. Its own
  file lock (`/tmp/e3d-pilot-qwen.lock`) only serializes pilot against pilot, not against the scheduler; rely on the
  scheduler window and the server queue and treat the lock as a fallback.
- Neither was exercised by this evidence: no corp or pilot calls appeared in the log window, and quality was not
  evaluated.

### E. Server and scheduler (this repo)

- Log `prompt_tokens`, `reused_tokens` and caller in one summary line per request so the table above can be produced
  by a script. Ship `tools/qwen_stats.py` (the analysis used here).
- Warn in the log when a prompt exceeds `LLM_PROMPT_CACHE_MAX_TOKENS` (cannot be cached).
- Consider a larger cache or a per-caller pin only after A is measured. Memory use is 8.8 GB resident today.

## Order of work

1. A (maps reorder) behind a flag, measure on a replayed cycle, then enable. Biggest saving, small diff.
2. D and B tags and retries (small, low risk).
3. C trims, with the eval tool as the gate.
4. E.

## Measurement plan

Before and after each change, for a full day: per-caller calls, GPU busy seconds, `reused_tokens / prompt_tokens`,
`finish_reason=length` count, and for maps the share of agent outputs that pass `validate_output`. A change ships only
if busy seconds fall and output validity does not.

## Not covered

- Decision quality of scout, harvest and the maps agents; this spec only protects output validity.
- The real 22k-token maps context (the experiment used synthetic data).
- Whether other cycles group questions the way the observed bursts did.
- Prefill and decode rates per request type beyond the rough fit (about 4 s fixed plus 3.3 s per 1,000 uncached prompt
  tokens in maps).
