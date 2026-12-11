"""
export_parity.py: export what ask.py's retrieval does, for the JavaScript parity test.

Free: it uses the local embedding model and makes no API calls.

For every question in questions/*.txt (read like `ask.py --file`) plus a few edge cases
below, it records the query embedding, the embedding and BM25 scores, the chunk IDs that
ask.retrieve() returns (with the default settings and with each ablation setup of
eval_retrieval.py), and the off-topic decision. It also records per-index facts (overview
sections, BM25 vocabulary) so the port's building blocks can be checked one by one.

Usage (from the project folder):
    .venv/Scripts/python demo/parity/export_parity.py
    node demo/parity/parity_test.mjs

Writes demo/parity/parity_cases.json (generated; not committed).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import ask                      # noqa: E402
import eval_retrieval           # noqa: E402

OUT = Path(__file__).with_name("parity_cases.json")

# Questions that exercise code paths the question sets use rarely or not at all.
EDGE_CASES = [
    "How does the ATC data differ from BEHAVE's data?",                 # alias + system name
    "Compare VISID, reVISID and BEHAVE.",                               # three named papers
    "What does the Tracing Carbon exhibit log?",                        # alias only
    "How does reVISID's evaluation compare with the other papers?",     # broad + named
    "Which papers use hierarchical clustering?",                        # broad: fan-out
    "Do both VISID and reVISID use dynamic time warping?",              # "both" without "papers"
    "What are the remaining papers about, apart from VISID?",           # broad
    "how does the visid pilot study work",                              # lowercase name
    "What did revisid's users do in the in-the-wild sessions?",         # lowercase, hyphens
    "What is the pupils’ “systems thinking” in BEHAVE?",   # curly quotes
    "How do the papers handle processes, clustering and techniques?",   # stemming
    "Is there a paper about cooking recipes?",                          # off-topic, says "paper"
    "What is the capital of France?",                                   # off-topic
    "VISID",                                                            # a single word
    "Interactive Transformations: what are the en-route sectors?",      # alias with a colon
]


def read_question_files() -> list[tuple[str, str]]:
    """(file name, question) for every question, read like ask.py --file. Duplicates kept once."""
    seen, out = set(), []
    for path in sorted((ROOT / "questions").glob("*.txt")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for q in [q.strip() for q in lines if q.strip() and not q.startswith("#")]:
            if q not in seen:
                seen.add(q)
                out.append((path.name, q))
    for q in EDGE_CASES:
        if q not in seen:
            seen.add(q)
            out.append(("edge cases", q))
    return out


def floats(values) -> list[float]:
    """float32 values as Python floats: exact, and they round-trip through JSON."""
    return [float(v) for v in values]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    model_name, chunks, matrix, bm25, names = ask.load_index()
    embedder = ask.load_embedder(model_name)

    configs = {name: {**eval_retrieval.FULL, **change}
               for name, change in eval_retrieval.VARIANTS.items()}

    cases, warnings = [], []
    questions = read_question_files()
    for n, (source, question) in enumerate(questions, start=1):
        q = embedder.encode(ask.QUERY_INSTRUCTION + question, normalize_embeddings=True)
        emb = matrix @ q
        kw = bm25.scores(question)
        retrieved = {}
        for name, cfg in configs.items():
            passages = ask.retrieve(question, **cfg)
            retrieved[name] = [p["id"] for p in passages]
            # retrieve() embeds the question again; make sure it got the same scores.
            by_id = {c["id"]: i for i, c in enumerate(chunks)}
            if any(p["score"] != float(emb[by_id[p["id"]]]) for p in passages):
                warnings.append(f"{question!r} ({name}): retrieve() saw different scores")
        best = float(np.max(emb))
        if best != ask.best_similarity(question):
            warnings.append(f"{question!r}: best_similarity() differs")
        refers = ask.refers_to_papers(question)
        cases.append({
            "source": source,
            "question": question,
            "query_embedding": floats(q),
            "emb": floats(emb),
            "kw": floats(kw),
            "tokens": ask.tokenize(question),
            "mentioned": ask.mentioned_papers(question, names),
            "is_broad": bool(ask.BROAD_RE.search(question)),
            "refers_to_papers": refers,
            "best_similarity": best,
            "off_topic": bool(ask.DEFAULT_MIN_SCORE and best < ask.DEFAULT_MIN_SCORE and not refers),
            "retrieved": retrieved,
            # The exact user message ask.generate() would send for this question.
            "user_message": ask.build_user_message(question, ask.retrieve(question)),
        })
        print(f"\r{n}/{len(questions)} questions", end="", flush=True)
    print()

    data = {
        "model": model_name,
        "query_instruction": ask.QUERY_INSTRUCTION,
        "constants": {name: getattr(ask, name) for name in (
            "DEFAULT_K", "DEFAULT_PER_PAPER", "DEFAULT_MIN_SCORE", "RRF_K", "CANDIDATES",
            "DEFAULT_OVERVIEW_MAX", "FANOUT_PER_PAPER", "RELEVANCE_MARGIN")},
        "overview_sections": sorted(ask.OVERVIEW_SECTIONS),
        "stopwords": sorted(ask.STOPWORDS),
        "broad_re": ask.BROAD_RE.pattern,
        "generation": {"model": ask.DEFAULT_MODEL, "max_tokens": ask.MAX_TOKENS,
                       "system_prompt": ask.SYSTEM_PROMPT, "off_topic_answer": ask.OFF_TOPIC_ANSWER},
        "configs": configs,
        "index": {
            "chunk_ids": [c["id"] for c in chunks],
            "is_overview": [ask.is_overview(c["section"]) for c in chunks],
            "bm25_idf": bm25.idf,
            "bm25_lengths": bm25.lengths,
            "bm25_avg_len": bm25.avg_len,
            "names": names,
        },
        "cases": cases,
    }
    OUT.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    sources = Counter(c["source"] for c in cases)
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(cases)} questions, {len(configs)} setups")
    print("  " + ", ".join(f"{name}: {n}" for name, n in sources.items())
          + "  (a question in several files is counted once, under the first file)")
    for w in warnings:
        print("WARNING:", w)


if __name__ == "__main__":
    main()
