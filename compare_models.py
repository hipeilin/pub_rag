"""
compare_models.py: answer the same questions with two models and save the results for judging.

Both models get exactly the same retrieved passages for each question, so any
difference in the answers comes from the model, not from retrieval.

Usage:
    python compare_models.py                                  # test_questions.txt, Sonnet vs Haiku
    python compare_models.py --file my_questions.txt --k 8
    python compare_models.py --blind                          # hide which model wrote which answer

Writes a timestamped set of files to results/:
    compare_<time>.md         side-by-side report (open with VS Code's Markdown preview)
    compare_<time>.csv        scoring sheet: fill in the score columns in Excel
    compare_<time>.json       everything, including full passages, for later analysis
    compare_<time>_key.json   with --blind only: which label is which model
"""

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

from ask import retrieve, generate

HERE = Path(__file__).resolve().parent
DEFAULT_MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5"]


def load_questions(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [q.strip() for q in lines if q.strip() and not q.startswith("#")]


def run(questions: list[str], models: list[str], k: int, blind: bool) -> list[dict]:
    rows = []
    for i, question in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] {question}", file=sys.stderr)
        passages = retrieve(question, k)          # retrieved once, shared by both models

        order = models[:]
        if blind:
            random.shuffle(order)                 # A/B order differs per question
        answers = []
        for label, model in zip("ABCDEFGH", order):
            try:
                result = generate(question, passages, model)
            except Exception as e:                # keep going if one call fails
                result = {"answer": f"ERROR: {e}", "usage": {}}
            answers.append({"label": label, "model": model, **result})

        rows.append({"id": f"q{i:02d}", "question": question,
                     "passages": passages, "answers": answers})
    return rows


def write_markdown(rows: list[dict], path: Path, blind: bool):
    out = ["# Model comparison", ""]
    if blind:
        out += ["Answers are labelled A and B in random order per question. "
                "Score them in the CSV before opening the key file.", ""]
    for r in rows:
        out += [f"## {r['id']}: {r['question']}", ""]
        for a in r["answers"]:
            u = a["usage"]
            if blind:
                out += [f"### Answer {a['label']}", ""]
            else:
                stats = (f"{u.get('input_tokens', '?')} in / {u.get('output_tokens', '?')} out, "
                         f"{u.get('seconds', '?')} s, ~${u.get('est_cost_usd', '?')}")
                out += [f"### Answer {a['label']}: {a['model']}", f"*{stats}*", ""]
            out += [a["answer"], ""]
        out += ["<details><summary>Retrieved passages</summary>", ""]
        for n, p in enumerate(r["passages"], start=1):
            out += [f"**[{n}] {p['paper']}** | {p['section']} (similarity {p['score']:.3f})", "",
                    f"> {p['text']}", ""]
        out += ["</details>", "", "---", ""]
    path.write_text("\n".join(out), encoding="utf-8")


def write_csv(rows: list[dict], path: Path, blind: bool):
    # utf-8-sig so Excel on Windows shows special characters correctly
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        header = ["id", "question", "label", "model",
                  "correct (0-2)", "faithful to passages (0-2)", "citations ok (y/n)",
                  "refused correctly (y/n/na)", "notes"]
        usage_cols = ["input_tokens", "output_tokens", "seconds", "est_cost_usd"]
        # In blind mode, cost and speed would give the model away, so leave them out.
        w.writerow(header if blind else header + usage_cols)
        for r in rows:
            for a in r["answers"]:
                row = [r["id"], r["question"], a["label"], "" if blind else a["model"],
                       "", "", "", "", ""]
                if not blind:
                    row += [a["usage"].get(c, "") for c in usage_cols]
                w.writerow(row)


def summarize(rows: list[dict], models: list[str]):
    print("\nSummary per model:", file=sys.stderr)
    for m in models:
        usages = [a["usage"] for r in rows for a in r["answers"] if a["model"] == m and a["usage"]]
        if not usages:
            print(f"  {m:20s} no successful calls", file=sys.stderr)
            continue
        cost = sum(u.get("est_cost_usd", 0) for u in usages)
        secs = sum(u["seconds"] for u in usages) / len(usages)
        out_tok = sum(u["output_tokens"] for u in usages) / len(usages)
        print(f"  {m:20s} total ~${cost:.4f}, avg {secs:.1f} s, avg {out_tok:.0f} output tokens",
              file=sys.stderr)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", type=Path, default=HERE / "test_questions.txt")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--k", type=int, default=5, help="passages retrieved per question")
    p.add_argument("--blind", action="store_true", help="hide model names while you judge")
    p.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = p.parse_args()

    questions = load_questions(args.file)
    rows = run(questions, args.models, args.k, args.blind)

    args.out_dir.mkdir(exist_ok=True)
    stem = args.out_dir / f"compare_{datetime.now():%Y%m%d_%H%M%S}"
    meta = {"created": datetime.now().isoformat(timespec="seconds"),
            "models": args.models, "k": args.k, "blind": args.blind}

    write_markdown(rows, stem.with_suffix(".md"), args.blind)
    write_csv(rows, stem.with_suffix(".csv"), args.blind)
    if args.blind:
        key = {r["id"]: {a["label"]: a["model"] for a in r["answers"]} for r in rows}
        Path(f"{stem}_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    stem.with_suffix(".json").write_text(
        json.dumps({"meta": meta, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    summarize(rows, args.models)
    print(f"\nSaved {stem.name}.md / .csv / .json in {args.out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
