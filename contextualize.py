"""
contextualize.py: write a short context sentence for every chunk (contextual retrieval).

For each chunk, Claude Haiku reads the whole paper and the chunk, and writes one or two
sentences saying what the chunk is about within the paper, e.g. "This passage describes
BEHAVE's dataset: interaction logs from 97 pupils, and how they were preprocessed."
build_index.py then adds that sentence to the text used for embedding and keyword search,
so passages can be found by their topic even when their own wording doesn't match the
question. The contexts are used for retrieval only, never shown to Haiku as source text.

This costs money once (roughly a few tens of cents for four papers, less with prompt
caching); building the index and answering questions add no further cost. Contexts are
saved in papers/contexts.json, keyed by chunk content, so rerunning only processes chunks
that are new or changed.

Usage:
    python contextualize.py --dry-run     # show what would be processed and the cost estimate
    python contextualize.py --limit 5     # try it on 5 chunks first
    python contextualize.py --limit 5 --redo   # regenerate those, e.g. after changing the prompt
    python contextualize.py               # process all remaining chunks (asks to confirm)
    python build_index.py                 # then rebuild the index to use the contexts
    python contextualize.py --prune       # remove contexts of chunks that no longer exist (free)
    python contextualize.py --prune --dry-run   # only count what --prune would remove
"""

import argparse
import json
import sys
import time
from pathlib import Path

import build_index as B

HERE = Path(__file__).resolve().parent
MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50          # USD per million tokens; check current pricing

INSTRUCTIONS = """Here is a passage from the research paper above:
<passage>
{chunk}
</passage>
Write ONE short sentence (at most 35 words) that situates this passage within the paper, \
to help a search system find it. Name the system or study (e.g. VISID, BEHAVE, or the air \
traffic control study) and state what the passage is about, including any specific \
numbers, methods or named components it contains. Do not repeat the paper title or the \
author names, do not mention citations, and do not mention what the passage lacks. \
Use only information from the paper. Answer with the sentence only."""


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--papers", type=Path, default=HERE / "papers")
    p.add_argument("--dry-run", action="store_true", help="only report what would be done")
    p.add_argument("--limit", type=int, default=0, help="process at most this many chunks")
    p.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    p.add_argument("--redo", action="store_true", help="regenerate contexts that already exist")
    p.add_argument("--prune", action="store_true",
                   help="remove contexts whose chunk no longer exists; no API calls, nothing generated")
    args = p.parse_args()

    out_file = args.papers / "contexts.json"
    contexts = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}

    records = B.build(args.papers, embed=False)["chunks"]
    if args.prune:
        # Contexts are keyed by chunk content, so a changed or removed chunk leaves its old
        # entry behind. It is never used again, so dropping it changes no results.
        current = {B.chunk_key(r) for r in records if r["section"] not in B.CARD_SECTIONS}
        kept = {key: ctx for key, ctx in contexts.items() if key in current}
        print(f"{len(contexts)} contexts: {len(kept)} kept, {len(contexts) - len(kept)} removed"
              + (" (dry run, nothing written)" if args.dry_run else "") + ".")
        if not args.dry_run and len(kept) < len(contexts):
            out_file.write_text(json.dumps(kept, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"Saved {out_file}")
        return
    todo = [r for r in records if r["section"] not in B.CARD_SECTIONS
            and (args.redo or B.chunk_key(r) not in contexts)]
    if args.limit:
        todo = todo[:args.limit]
    docs = B.paper_texts(args.papers)

    # Rough estimate: every call sends the whole paper (about 4 characters per token).
    est_in = sum(len(docs[r["file"]]) / 4 + 400 for r in todo)
    est_cost = est_in * PRICE_IN / 1e6 + len(todo) * 50 * PRICE_OUT / 1e6
    print(f"{len(records)} chunks, {len(contexts)} already have a context, {len(todo)} to process.")
    print(f"Estimated cost without caching: about ${est_cost:.2f} (prompt caching lowers this).")
    if args.dry_run or not todo:
        return
    if not args.yes and input("Proceed? [y/N] ").strip().lower() != "y":
        return

    import anthropic
    client = anthropic.Anthropic()            # reads ANTHROPIC_API_KEY from the environment
    used_in = used_out = cache_read = 0
    start = time.time()
    for n, r in enumerate(todo, start=1):
        response = client.messages.create(
            model=MODEL,
            max_tokens=120,
            messages=[{"role": "user", "content": [
                # The paper is the same for all chunks of a paper, so mark it for caching.
                {"type": "text", "text": f"<paper title=\"{r['paper']}\">\n{docs[r['file']]}\n</paper>",
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": INSTRUCTIONS.format(chunk=r["text"])},
            ]}],
        )
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        contexts[B.chunk_key(r)] = " ".join(text.split())
        u = response.usage
        used_in += u.input_tokens + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        cache_read += getattr(u, "cache_read_input_tokens", 0) or 0
        used_out += u.output_tokens
        if n % 10 == 0 or n == len(todo):
            out_file.write_text(json.dumps(contexts, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"  {n}/{len(todo)} done ({time.time() - start:.0f} s)", file=sys.stderr)

    print(f"\nSaved {len(contexts)} contexts to {out_file}")
    print(f"Tokens: {used_in} input, {cache_read} read from cache, {used_out} output.")
    print("Example:", next(iter(contexts.values())))
    print("Now rebuild the index: python build_index.py")


if __name__ == "__main__":
    main()