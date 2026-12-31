"""
compare_configs.py: answer the same questions with Claude Haiku under different
retrieval settings, and save the results for judging.

By default it compares the baseline setup with the improved one:
    baseline   embedding search only, 5 passages, no per-paper limit, no off-topic check
    improved   hybrid search (embeddings + BM25), 8 passages, max 3 per paper, off-topic check,
               separate searches in the papers the question names (by system name or alias),
               at most 2 passages from overview sections, and a per-paper search
               for questions about several or all papers

Usage:
    python compare_configs.py                       # questions/smoke.txt, baseline vs improved
    python compare_configs.py --file questions/dev.txt     # development set
    python compare_configs.py --file questions/heldout_3.txt   # a held-out set
    python compare_configs.py --blind               # hide which setup produced which answer
    python compare_configs.py --only improved       # run one setup only

Writes a timestamped set of files to results/:
    compare_<time>.md         report to read (open with VS Code's Markdown preview)
    compare_<time>.csv        scoring sheet: fill in the score columns in Excel
    compare_<time>.json       everything, including passages, for later analysis
    compare_<time>_key.json   with --blind only: which label is which setup
"""

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import ask
from ask import answer, DEFAULT_MODEL

HERE = Path(__file__).resolve().parent

CONFIGS = {
    "baseline": {"k": 5, "mode": "embedding", "per_paper": 0, "min_score": 0, "split": False,
                 "overview_max": 0, "broad_fanout": False},
    # ask.py's defaults, so "improved" is always the system as it runs now
    "improved": {"k": ask.DEFAULT_K, "mode": "hybrid", "per_paper": ask.DEFAULT_PER_PAPER,
                 "min_score": ask.DEFAULT_MIN_SCORE, "split": True,
                 "overview_max": ask.DEFAULT_OVERVIEW_MAX, "broad_fanout": True},
}


def load_questions(path: Path) -> list[dict]:
    """Read questions, one per line. Comment lines directly above a question can add
    "# category: ..." and "# expected: ..." notes, which are copied into the report."""
    questions, notes = [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line.lstrip("#").strip()
            for key in ("category", "expected"):
                if body.lower().startswith(key + ":"):
                    notes[key] = body[len(key) + 1:].strip()
            continue
        questions.append({"question": line, **notes})
        notes = {}
    return questions


def run(questions: list[dict], names: list[str], blind: bool) -> list[dict]:
    rows = []
    for i, item in enumerate(questions, start=1):
        question = item["question"]
        print(f"[{i}/{len(questions)}] {question}", file=sys.stderr)
        order = names[:]
        if blind:
            random.shuffle(order)                 # A/B order differs per question
        answers = []
        for label, name in zip("ABCDEFGH", order):
            try:
                result = answer(question, model=DEFAULT_MODEL, **CONFIGS[name])
            except Exception as e:                # keep going if one call fails
                result = {"answer": f"ERROR: {e}", "usage": {}, "stop_reason": "error",
                          "passages": [], "best_similarity": None}
            answers.append({"label": label, "config": name, **result})
        rows.append({"id": f"q{i:02d}", "question": question,
                     "category": item.get("category", ""), "expected": item.get("expected", ""),
                     "answers": answers})
    return rows


def write_markdown(rows: list[dict], path: Path, blind: bool):
    out = ["# Retrieval comparison (Claude Haiku)", ""]
    if not blind:
        for name in sorted({a["config"] for r in rows for a in r["answers"]}):
            out.append(f"- **{name}**: {CONFIGS[name]}")
        out.append("")
    else:
        out += ["Answers are labelled A and B in random order per question. "
                "Score them in the CSV before opening the key file.", ""]
    for r in rows:
        out += [f"## {r['id']}: {r['question']}", ""]
        if r.get("category"):
            out += [f"*Category: {r['category']}*", ""]
        if r.get("expected"):
            out += [f"**Expected:** {r['expected']}", ""]
        for a in r["answers"]:
            u = a["usage"]
            title = f"### Answer {a['label']}" + ("" if blind else f": {a['config']}")
            out += [title, ""]
            if not blind:
                out += [f"*{u.get('input_tokens', '?')} in / {u.get('output_tokens', '?')} out, "
                        f"{u.get('seconds', '?')} s, ~${u.get('est_cost_usd', '?')}, "
                        f"stop: {a.get('stop_reason')}*", ""]
            if a.get("stop_reason") == "max_tokens":
                out += ["**Warning: cut off by the token limit.**", ""]
            out += [a["answer"], ""]
            out += [f"<details><summary>Retrieved passages for answer {a['label']}</summary>", ""]
            for n, p in enumerate(a["passages"], start=1):
                out += [f"**[{n}] {p['paper']}** | {p['section']} "
                        f"(similarity {p['score']:.3f}, keyword {p['bm25']:.1f})", "",
                        f"> {p['text']}", ""]
            out += ["</details>", ""]
        out += ["---", ""]
    path.write_text("\n".join(out), encoding="utf-8")


def write_csv(rows: list[dict], path: Path, blind: bool):
    # utf-8-sig so Excel on Windows shows special characters correctly
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        header = ["id", "category", "question", "expected", "label", "config",
                  "correct (0-2)", "faithful to passages (0-2)", "citations ok (y/n)",
                  "refused correctly (y/n/na)", "right passages retrieved (y/partly/n)", "notes"]
        extra = ["stop_reason", "best_similarity", "input_tokens", "output_tokens",
                 "seconds", "est_cost_usd"]
        # In blind mode, these columns could give the setup away, so leave them out.
        w.writerow(header if blind else header + extra)
        for r in rows:
            for a in r["answers"]:
                row = [r["id"], r.get("category", ""), r["question"], r.get("expected", ""),
                       a["label"], "" if blind else a["config"],
                       "", "", "", "", "", ""]
                if not blind:
                    u = a["usage"]
                    row += [a.get("stop_reason"), a.get("best_similarity"),
                            u.get("input_tokens", ""), u.get("output_tokens", ""),
                            u.get("seconds", ""), u.get("est_cost_usd", "")]
                w.writerow(row)


def summarize(rows: list[dict], names: list[str]):
    print("\nSummary per setup:", file=sys.stderr)
    for name in names:
        ans = [a for r in rows for a in r["answers"] if a["config"] == name]
        cost = sum(a["usage"].get("est_cost_usd", 0) or 0 for a in ans)
        cut = sum(a.get("stop_reason") == "max_tokens" for a in ans)
        off = sum(a.get("stop_reason") == "off_topic" for a in ans)
        papers = [len({p["paper"] for p in a["passages"]}) for a in ans if a["passages"]]
        avg_papers = sum(papers) / len(papers) if papers else 0
        print(f"  {name:10s} ~${cost:.4f} total, {cut} cut off, {off} off-topic, "
              f"avg {avg_papers:.1f} papers per answer", file=sys.stderr)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", type=Path, default=HERE / "questions" / "smoke.txt")
    p.add_argument("--only", choices=list(CONFIGS), help="run a single setup")
    p.add_argument("--blind", action="store_true", help="hide setup names while you judge")
    p.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = p.parse_args()

    names = [args.only] if args.only else list(CONFIGS)
    rows = run(load_questions(args.file), names, args.blind)

    args.out_dir.mkdir(exist_ok=True)
    stem = args.out_dir / f"compare_{datetime.now():%Y%m%d_%H%M%S}"
    meta = {"created": datetime.now().isoformat(timespec="seconds"), "model": DEFAULT_MODEL,
            "configs": {n: CONFIGS[n] for n in names}, "blind": args.blind}

    write_markdown(rows, stem.with_suffix(".md"), args.blind)
    write_csv(rows, stem.with_suffix(".csv"), args.blind)
    if args.blind:
        key = {r["id"]: {a["label"]: a["config"] for a in r["answers"]} for r in rows}
        Path(f"{stem}_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    stem.with_suffix(".json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    summarize(rows, names)
    print(f"\nSaved {stem.name}.md / .csv / .json in {args.out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()