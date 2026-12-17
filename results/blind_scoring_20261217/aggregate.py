"""Unblind the grader scores and summarise per set and setup.

Usage: python results/blind_scoring_20261217/aggregate.py <dir containing scoring/>
Reads scoring/key.json and scoring/scores_*.json; writes scoring/unblinded.json
(saved as results/blind_scores_20261217.json).
"""
import json, sys, glob
from collections import defaultdict
from pathlib import Path

S = Path(sys.argv[1]) / "scoring"
sys.stdout.reconfigure(encoding="utf-8")
key = json.loads((S / "key.json").read_text(encoding="utf-8"))
scores = [s for f in sorted(glob.glob(str(S / "scores_*.json"))) for s in json.loads(Path(f).read_text(encoding="utf-8"))]

rows, seen = [], set()
for s in scores:
    setup = key.get(s["qid"], {}).get(s["label"])
    if setup is None:
        print("UNKNOWN", s["qid"], s["label"]); continue
    seen.add((s["qid"], s["label"]))
    rows.append({**s, "setup": setup, "set": s["qid"].rsplit("-q", 1)[0]})
missing = [(q, l) for q, m in key.items() for l in m if (q, l) not in seen]
print(f"{len(rows)} scored answers, {len(missing)} missing: {missing[:10]}")

agg = defaultdict(lambda: {"n": 0, "pts": 0, "full": 0, "inv": 0, "loose": 0, "read": 0})
for r in rows:
    for set_key in (r["set"], "ALL held-out" if r["set"].startswith("heldout") else None):
        if not set_key: continue
        a = agg[(set_key, r["setup"])]
        a["n"] += 1; a["pts"] += r["correct"]; a["full"] += r["correct"] == 2
        a["inv"] += sum(u.get("kind") == "invented" for u in r.get("unsupported", []))
        a["loose"] += sum(u.get("kind") == "loose" for u in r.get("unsupported", []))
        a["read"] += r.get("readability", 0)

order = ["old-baseline", "old-improved", "new-baseline", "new-improved"]
print(f"\n{'set':14} {'setup':13} {'points':>9} {'fully':>6} {'invented':>9} {'loose':>6} {'readability':>12}")
for set_key in ["dev", "heldout_1", "heldout_2", "heldout_3", "ALL held-out", "everyday"]:
    for setup in order:
        a = agg.get((set_key, setup))
        if not a: continue
        print(f"{set_key:14} {setup:13} {a['pts']:>4}/{2*a['n']:<4} {a['full']:>6} {a['inv']:>9} {a['loose']:>6} {a['read']/a['n']:>12.2f}")

by_q = defaultdict(dict)
for r in rows:
    by_q[r["qid"]][r["setup"]] = r
print("\nImproved setup, old vs new, where the score changed:")
for q in sorted(by_q):
    o, n = by_q[q].get("old-improved"), by_q[q].get("new-improved")
    if o and n and o["correct"] != n["correct"]:
        print(f"  {q}: {o['correct']} -> {n['correct']} | old: {o['note']} | new: {n['note']}")
print("\nInvented claims, by setup:")
for r in rows:
    for u in r.get("unsupported", []):
        if u.get("kind") == "invented":
            print(f"  {r['qid']} {r['setup']}: {u['claim'][:160]}")
(S / "unblinded.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
