#!/usr/bin/env python3
"""Per-caller GPU use from the server log (llm_server.err.log / logs/server.err.log).

  qwen_stats.py LOG --since 2026-12-06T18:20 --until 2026-12-07T18:19 [--caller e3d-maps]

Times are UTC (the `ts` field of each JSON event). Prints calls, GPU busy seconds, mean prompt tokens,
share of prompt tokens served from the prefix cache, and finish reasons.
"""
import argparse, collections, json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--since", default="0000")
    ap.add_argument("--until", default="9999")
    ap.add_argument("--caller", help="substring filter")
    a = ap.parse_args()
    S = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(a.log, errors="ignore"):
        i = line.find('{"ts"')
        if i < 0:
            continue
        try:
            d = json.loads(line[i:])
        except ValueError:
            continue
        if not (a.since <= d["ts"][:16] <= a.until):
            continue
        c = d.get("caller", "?")
        if a.caller and a.caller not in c:
            continue
        e = d.get("event")
        if e == "request_start":
            S[c]["n"].append(1)
        elif e == "gen_end":
            S[c]["gen"].append(d["elapsed_sec"])
            S[c]["ptok"].append(d.get("prompt_tokens", 0))
            S[c]["reuse"].append(d.get("reused_tokens", 0))
        elif e == "request_end":
            S[c]["fin_" + str(d.get("finish_reason"))].append(1)
    print("caller | calls | busy_s | mean_prompt_tok | reuse% | finish")
    rows = []
    for c, v in S.items():
        busy, pt, rr = sum(v["gen"]), sum(v["ptok"]), sum(v["reuse"])
        fin = {k[4:]: len(x) for k, x in v.items() if k.startswith("fin_")}
        mp = pt / len(v["ptok"]) if v["ptok"] else 0
        rows.append((busy, f"{c} | {len(v['n'])} | {busy:.0f} | {mp:.0f} | {100*rr/pt if pt else 0:.0f}% | {fin}"))
    for _, r in sorted(rows, reverse=True):
        print(r)


if __name__ == "__main__":
    main()
