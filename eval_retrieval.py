"""
eval_retrieval.py: measure retrieval alone, with no API calls and no cost.

For every question with a "# key:" line, it checks whether the retrieved passages contain
the key phrases that the answer depends on. It runs the full setup, then the same setup
with one component switched off at a time (an ablation study), plus the original baseline.
If switching a component off doesn't lower the hit rate, that component isn't helping.

Key syntax (in the question files):
    # key: 97 pupils                              one phrase must be retrieved
    # key: Ward ; complete-linkage                all groups must be retrieved
    # key: two workshops | two collaborative workshops     either alternative counts
    # key: BEHAVE::97 pupils                      the phrase must come from that paper
                                                  (system name, or ATC)

Usage:
    python eval_retrieval.py                                   # dev set and the three held-out sets
    python eval_retrieval.py --index index_base.json           # e.g. with a bge-base index
    python eval_retrieval.py --files questions/dev.txt --details

Paths given with --files are relative to the project folder.

Writes results/retrieval_<time>.csv (one row per question and setup).
"""

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import ask

HERE = Path(__file__).resolve().parent
DEFAULT_FILES = ["questions/dev.txt", "questions/heldout_1.txt", "questions/heldout_2.txt",
                 "questions/heldout_3.txt"]

FULL = {"k": ask.DEFAULT_K, "mode": "hybrid", "per_paper": ask.DEFAULT_PER_PAPER, "split": True,
        "overview_max": ask.DEFAULT_OVERVIEW_MAX, "broad_fanout": True}

VARIANTS = {
    "full":            {},
    "no BM25":         {"mode": "embedding"},
    "no paper limit":  {"per_paper": 0},
    "no routing":      {"split": False},
    "no overview cap": {"overview_max": 0},
    "no fan-out":      {"broad_fanout": False},
    "baseline":        {"k": 5, "mode": "embedding", "per_paper": 0, "split": False,
                        "overview_max": 0, "broad_fanout": False},
}


def load_questions(path: Path) -> list[dict]:
    """Questions with their category and key groups; questions without a key are skipped."""
    items, notes = [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line.lstrip("#").strip()
            for name in ("category", "key"):
                if body.lower().startswith(name + ":"):
                    notes[name] = body[len(name) + 1:].strip()
            continue
        if "key" in notes:
            groups = [[alt.strip() for alt in g.split("|")] for g in notes["key"].split(";")]
            items.append({"file": path.name, "question": line,
                          "category": notes.get("category", ""), "groups": groups})
        notes = {}
    return items


def paper_tag(passage: dict) -> str:
    return passage.get("system") or "ATC"


def alt_found(alt: str, passages: list[dict]) -> bool:
    paper, phrase = alt.split("::", 1) if "::" in alt else (None, alt)
    phrase = phrase.lower()
    return any(phrase in p["text"].lower() and (paper is None or paper_tag(p) == paper)
               for p in passages)


def score(groups: list[list[str]], passages: list[dict]) -> float:
    """Fraction of key groups found in the retrieved passages (1.0 = everything needed)."""
    found = sum(any(alt_found(a, passages) for a in group) for group in groups)
    return found / len(groups)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--files", nargs="+", default=DEFAULT_FILES,
                   help="question files, relative to the project folder")
    p.add_argument("--index", type=Path, default=ask.INDEX_PATH, help="index file to test")
    p.add_argument("--details", action="store_true", help="list every question each setup misses")
    p.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = p.parse_args()

    ask.INDEX_PATH = args.index
    model_name = ask.load_index()[0]
    questions = [q for f in args.files for q in load_questions(HERE / f)]
    print(f"Index: {args.index.name} ({model_name}), {len(questions)} questions with keys\n")

    rows, totals = [], defaultdict(list)
    by_cat = defaultdict(lambda: defaultdict(list))
    for name, change in VARIANTS.items():
        settings = {**FULL, **change}
        for q in questions:
            passages = ask.retrieve(q["question"], **settings)
            s = score(q["groups"], passages)
            totals[name].append(s)
            cat = q["category"].split(" (")[0] or "other"
            by_cat[name][cat].append(s)
            rows.append({"setup": name, "file": q["file"], "category": q["category"],
                         "question": q["question"], "score": round(s, 3),
                         "passages": len(passages),
                         "papers": len({paper_tag(x) for x in passages})})

    # Summary table: mean score and number of questions fully covered.
    n = len(questions)
    print(f"{'setup':16s} {'mean':>6s} {'full hits':>10s} {'avg passages':>13s}")
    for name in VARIANTS:
        s = totals[name]
        avg_k = sum(r["passages"] for r in rows if r["setup"] == name) / n
        print(f"{name:16s} {sum(s) / n:6.3f} {sum(x == 1 for x in s):>5d}/{n:<4d} {avg_k:13.1f}")

    cats = sorted({c for name in by_cat for c in by_cat[name]})
    print("\nMean score by category:")
    print(f"{'setup':16s} " + " ".join(f"{c[:11]:>11s}" for c in cats))
    for name in VARIANTS:
        print(f"{name:16s} " + " ".join(
            f"{sum(by_cat[name][c]) / len(by_cat[name][c]):11.2f}" if by_cat[name][c] else f"{'-':>11s}"
            for c in cats))

    # Which questions does each change affect, compared with the full setup?
    full = {r["question"]: r["score"] for r in rows if r["setup"] == "full"}
    print("\nQuestions where a setup differs from full (score change):")
    for name in VARIANTS:
        if name == "full":
            continue
        diffs = [(r["score"] - full[r["question"]], r["question"]) for r in rows
                 if r["setup"] == name and r["score"] != full[r["question"]]]
        worse = sum(d < 0 for d, _ in diffs)
        better = sum(d > 0 for d, _ in diffs)
        print(f"  {name:16s} worse on {worse}, better on {better}")
        if args.details:
            for d, q in sorted(diffs):
                print(f"      {d:+.2f}  {q}")

    if args.details:
        print("\nQuestions the full setup does not fully cover:")
        for r in rows:
            if r["setup"] == "full" and r["score"] < 1:
                print(f"  {r['score']:.2f}  {r['question']}")

    args.out_dir.mkdir(exist_ok=True)
    out = args.out_dir / f"retrieval_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
