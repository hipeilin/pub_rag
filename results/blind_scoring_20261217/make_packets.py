"""Build blinded scoring packets: per question, old/new x baseline/improved answers under random labels.

Used for the blind scoring of 17 December 2026 (see EVALUATION.md, "How answers were scored").
Inputs are the compare_*.json files in results/, compare_20261217_rerun_cutoffs.json, and
everyday_diagnosis_20261217.json (the everyday answers before the prompt changes).

Usage (from the project folder):
    python results/blind_scoring_20261217/make_packets.py . <packet_dir> results/everyday_diagnosis_20261217.json

Writes packet_NN.md files for the graders and key.json (label -> setup) to <packet_dir>.
Graders write scores_NN.json next to them; aggregate.py then unblinds and sums them.
"""
import json, random, sys
from pathlib import Path

repo = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
R = repo / "results"
random.seed(20261217)

def load(name):
    d = json.loads((R / name).read_text(encoding="utf-8"))
    return {r["question"]: r for r in d["rows"]}

def by_cfg(row):
    return {a["config"]: a for a in row["answers"]}

rerun = {r["question"]: r for r in json.loads((R / "compare_20261217_rerun_cutoffs.json").read_text(encoding="utf-8"))["results"]}
old_everyday = {r["question"]: r for r in json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))}

SETS = [("dev", "compare_20261211_011127.json", "compare_20261217_065049.json"),
        ("heldout_1", "compare_20261211_011354.json", "compare_20261217_065205.json"),
        ("heldout_2", "compare_20261211_011447.json", "compare_20261217_065259.json"),
        ("heldout_3", "compare_20261211_011650.json", "compare_20261217_065435.json"),
        ("everyday", None, "compare_20261217_065626.json")]

items, key = [], {}
for set_name, old_f, new_f in SETS:
    new = load(new_f); old = load(old_f) if old_f else {}
    for i, (q, row) in enumerate(new.items(), 1):
        qid = f"{set_name}-q{i:02d}"
        answers = {}
        n = by_cfg(row)
        answers["new-baseline"] = n["baseline"]
        answers["new-improved"] = rerun.get(q, n["improved"])
        if q in old:
            o = by_cfg(old[q]); answers["old-baseline"] = o["baseline"]; answers["old-improved"] = o["improved"]
        elif q in old_everyday:
            answers["old-improved"] = old_everyday[q]
        labels = random.sample("ABCD"[:len(answers)], len(answers))
        key[qid] = {lab: setup for lab, setup in zip(labels, answers)}
        items.append((qid, set_name, row, sorted(zip(labels, answers.values()), key=lambda x: x[0])))

# Chunks of about 8 questions, never mixing sets in a confusing way (order kept).
chunks, cur = [], []
for it in items:
    cur.append(it)
    if len(cur) == 8:
        chunks.append(cur); cur = []
if cur: chunks.append(cur)

for c_i, chunk in enumerate(chunks, 1):
    lines = []
    for qid, set_name, row, labelled in chunk:
        lines += [f"# {qid}", f"Question: {row['question']}", f"Category: {row.get('category','')}",
                  f"Expected answer: {row.get('expected','')}", ""]
        pool = {}
        for _, a in labelled:
            for p in a.get("passages", []):
                pool.setdefault(p["id"], p)
        pid = {cid: f"P{j}" for j, cid in enumerate(pool, 1)}
        lines.append("## Passage pool")
        for cid, p in pool.items():
            lines.append(f"[{pid[cid]}] {p.get('system') or 'ATC paper'} | {p['section']}\n{p['text']}\n")
        for lab, a in labelled:
            cites = ", ".join(f"[{n}]={pid[p['id']]}" for n, p in enumerate(a.get("passages", []), 1))
            lines += [f"## Answer {lab}", f"Stop reason: {a['stop_reason']}",
                      f"Passages this answer saw (its citation number = pool id): {cites or 'none (no passages sent)'}",
                      a["answer"], ""]
        lines.append("-" * 60 + "\n")
    (out / f"packet_{c_i:02d}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"packet_{c_i:02d}.md", len(chunk), "questions", sum(len(l) for l in lines) // 4, "tokens approx",
          [q for q, *_ in chunk][0], "..", [q for q, *_ in chunk][-1])
(out / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
print(len(items), "questions,", sum(len(k) for k in key.values()), "answers")
