"""
build_index.py: turn research-paper PDFs into a searchable index.

Steps: extract text -> clean -> detect sections -> chunk -> embed -> save JSON.

Usage:
    python build_index.py                               # defaults: papers/ -> index.json
    python build_index.py papers/ index.json            # full run, explicit paths
    python build_index.py papers/ chunks.json --no-embed  # inspect chunks only (don't overwrite
                                                          # index.json: ask.py needs embeddings)
    python build_index.py papers/ index_base.json --model BAAI/bge-base-en-v1.5

Optional files in the papers folder: titles.json (titles, system names, aliases) and
cards.json (author-written summary and key-facts cards per paper, indexed as extra
passages), and contexts.json (generated chunk contexts, see contextualize.py).

Requirements:
    pip install -r requirements.txt
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pymupdf

# The demo embeds questions with the same model on Cloudflare Workers AI
# ("@cf/baai/bge-small-en-v1.5", with CLS pooling; see demo/README.md).
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

CHUNK_WORDS = 220    # target words per chunk
OVERLAP_WORDS = 40   # words repeated between neighbouring chunks

# Lines that are page furniture rather than content.
NOISE_PATTERNS = [
    r"^Authorized licensed use limited to.*",   # IEEE download footer
    r".*Restrictions apply\.?\s*$",
    r"^\d{1,4}$",                                # bare page numbers
    r"^[A-Z]+ ET AL\.:.*",                       # running header, e.g. "YU ET AL.: ..."
    r"^IEEE TRANSACTIONS ON .*",
    r"^© ?\d{4} IEEE.*",
]
NOISE_RE = re.compile("|".join(NOISE_PATTERNS), re.IGNORECASE)

# Section headings differ between templates, so we detect them per style:
#  - IEEE VIS template: headings are set entirely in a bold sans font
#    (e.g. "RELATED WORK", "Event Sequence Summarization"); numbers like
#    "2.1" sit on their own line before the heading.
#  - IEEE journal template: "I. Introduction" and italic "A. Cluster Panel".
ROMAN_HEADING_RE = re.compile(r"^[IVX]{1,5}\.\s+[A-Z][\w ,:&\-–()/']{2,80}$")
LETTER_HEADING_RE = re.compile(r"^[A-H]\.\s+[A-Z][\w ,:&\-–()/']{2,80}$")
SECTION_NUMBER_RE = re.compile(r"^\d{1,2}(\.\d{1,2})*$")

END_SECTIONS = re.compile(r"^(REFERENCES|ACKNOWLEDGMENTS?|ACKNOWLEDGEMENTS?)\s*$", re.IGNORECASE)

# Copyright notice that preprints repeat in the page header (e.g. "(c) 2025 IEEE. This is
# the author's version ... Personal use of this material is permitted."). It wraps over
# several lines, so it is removed both as a whole block and line by line.
NOTICE_RE = re.compile(
    r"author.s version of the article|final version of this record|"
    r"Personal use of this material|Permission from IEEE must be obtained|"
    r"has been accepted for publication in|material is permitted", re.IGNORECASE)

# Blocks on the first page with author e-mails, manuscript dates, DOIs etc.
FRONT_MATTER_BLOCK_RE = re.compile(
    r"E-?mail:|Manuscript received|Digital Object Identifier|are with .{0,40}University")

LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}


def is_heading(text: str, fonts: list[str], size: float) -> bool:
    if len(text.split()) > 12 or size > 12:          # too long, or the paper title
        return False
    if all("SanL-Bold" in f or "Sans-Bold" in f for f in fonts):
        return True
    if ROMAN_HEADING_RE.match(text):
        return True
    if LETTER_HEADING_RE.match(text) and all("Italic" in f for f in fonts):
        return True
    return False


def extract_items(pdf_path: Path) -> tuple[str, list[tuple[str, str]]]:
    """Return the paper title and a list of ("heading" | "text", line) items.

    Stops at the references / acknowledgments, so the reference list and
    author biographies are not indexed.
    """
    doc = pymupdf.open(pdf_path)
    title = (doc.metadata or {}).get("title") or pdf_path.stem.replace("_", " ")
    items, pending_number = [], ""
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            block_text = " ".join(
                s["text"] for l in block.get("lines", []) for s in l["spans"])
            if FRONT_MATTER_BLOCK_RE.search(block_text) or NOTICE_RE.search(block_text):
                continue                                   # author footnotes, copyright notice
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = re.sub(r"\s+", " ", "".join(s["text"] for s in line["spans"])).strip()
                for bad, good in LIGATURES.items():
                    text = text.replace(bad, good)
                if NOISE_RE.match(text) or NOTICE_RE.search(text):
                    continue
                if END_SECTIONS.match(text):
                    return title, items
                fonts = [s["font"] for s in spans]
                size = max(s["size"] for s in spans)
                if SECTION_NUMBER_RE.match(text) and all("Bold" in f for f in fonts):
                    pending_number = text + " "            # e.g. "2.1", heading follows
                    continue
                if is_heading(text, fonts, size):
                    items.append(("heading", pending_number + text))
                else:
                    items.append(("text", text))
                pending_number = ""
    return title, items


SUBSECTION_RE = re.compile(r"^(\d{1,2}\.\d{1,2}|[A-H]\.)\s")


def split_sections(items: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Group lines into (section heading, text) pairs.

    Subsections are labelled with their parent, e.g.
    "II. Domain Background and Motivation > A. Digital Learning Environment".
    """
    sections, parent, heading, buf = [], "Front matter", "Front matter", []
    for kind, line in items:
        if kind == "heading":
            if buf:
                sections.append((heading, join_lines(buf)))
            if SUBSECTION_RE.match(line):
                heading = f"{parent} > {line}"
            else:
                parent = heading = line
            buf = []
        else:
            buf.append(line)
    if buf:
        sections.append((heading, join_lines(buf)))
    return sections


# Hyphenated compounds whose hyphen must survive a line break (e.g. "eye-" + "tracking"
# stays "eye-tracking", while "interac-" + "tion" becomes "interaction"). Filled by
# learn_hyphenation() from all papers before the text is joined.
KEEP_HYPHEN: set[str] = set()


def learn_hyphenation(paper_dir: Path) -> None:
    """Count, across all papers, how often each compound is written with and without a
    hyphen inside a line. A word split at a line break keeps its hyphen when the
    hyphenated spelling is the more common one (e.g. "eye-tracking", "same-start")."""
    from collections import Counter
    hyphenated, merged = Counter(), Counter()
    for pdf in sorted(paper_dir.glob("*.pdf")):
        _, items = extract_items(pdf)
        for kind, line in items:
            if kind != "text":
                continue
            low = line.lower()
            hyphenated.update(re.findall(r"\b[a-z]+-[a-z]+\b", low))
            merged.update(re.findall(r"\b[a-z]+\b", low))
    KEEP_HYPHEN.clear()
    KEEP_HYPHEN.update(h for h, n in hyphenated.items() if n > merged[h.replace("-", "")])


def join_lines(lines: list[str]) -> str:
    """Join PDF lines into prose, repairing words hyphenated across line breaks."""
    text = ""
    for line in lines:
        if text.endswith("-") and line[:1].islower():
            before = re.search(r"([A-Za-z]+)-$", text)
            after = re.match(r"([A-Za-z]+)", line)
            compound = f"{before.group(1)}-{after.group(1)}".lower() if before and after else ""
            if compound in KEEP_HYPHEN:
                text = text + line           # "eye-" + "tracking" -> "eye-tracking"
            else:
                text = text[:-1] + line      # "interac-" + "tion" -> "interaction"
        else:
            text = f"{text} {line}" if text else line
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str) -> list[str]:
    """Split a section into overlapping chunks, preferring sentence boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", text)
    chunks, current = [], []
    for sentence in sentences:
        current.append(sentence)
        if sum(len(s.split()) for s in current) >= CHUNK_WORDS:
            chunks.append(" ".join(current))
            # carry the last sentences forward as overlap
            tail, n = [], 0
            for s in reversed(current):
                n += len(s.split())
                tail.insert(0, s)
                if n >= OVERLAP_WORDS:
                    break
            current = tail
    if current and (not chunks or " ".join(current) not in chunks[-1]):
        chunks.append(" ".join(current))
    return [c for c in chunks if len(c.split()) >= 25]   # drop tiny fragments


CARD_SECTIONS = ("Summary card", "Key facts")


def chunk_key(rec: dict) -> str:
    """Stable id for a chunk's content, used to look up its generated context.
    It survives rebuilds as long as the chunk's paper, section and text are unchanged."""
    import hashlib
    raw = f"{rec['paper']}|{rec['section']}|{rec['text']}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def card_texts(entry) -> list[tuple[str, str]]:
    """cards.json entries are either one summary string, or
    {"summary": "...", "key_facts": "..."}. Returns (section, text) pairs."""
    if isinstance(entry, str):
        entry = {"summary": entry}
    pairs = []
    if entry.get("summary"):
        pairs.append(("Summary card", entry["summary"]))
    if entry.get("key_facts"):
        pairs.append(("Key facts", entry["key_facts"]))
    return [(sec, re.sub(r"\s+", " ", txt).strip()) for sec, txt in pairs]


def paper_texts(paper_dir: Path) -> dict[str, str]:
    """Full cleaned text of each paper, by file name (used by contextualize.py)."""
    learn_hyphenation(paper_dir)
    out = {}
    for pdf in sorted(paper_dir.glob("*.pdf")):
        _, items = extract_items(pdf)
        out[pdf.name] = "\n\n".join(f"## {h}\n{t}" for h, t in split_sections(items))
    return out


def build(paper_dir: Path, embed: bool, model_name: str = EMBED_MODEL) -> dict:
    # Optional papers/titles.json. Each entry is either "Paper title" or
    # {"title": "Paper title", "system": "VISID", "aliases": ["other name", ...]}.
    # Aliases are other ways a question may refer to the paper (e.g. "air traffic control").
    # The system name is added to every chunk of that paper, so retrieval can tell papers
    # about similar systems apart.
    titles_file = paper_dir / "titles.json"
    titles = json.loads(titles_file.read_text(encoding="utf-8")) if titles_file.exists() else {}
    # Optional papers/cards.json: cards per paper, written from the papers, each indexed as an extra
    # passage. A "summary" card covers data, methods, evaluation and future work; a short
    # "key_facts" card lists the key numbers, so count questions can find them.
    cards_file = paper_dir / "cards.json"
    cards = json.loads(cards_file.read_text(encoding="utf-8")) if cards_file.exists() else {}
    # Optional papers/contexts.json, written by contextualize.py: a short generated sentence
    # per chunk that situates it in its paper. Used for retrieval only (embedding and
    # keyword search), never shown to the answering model as source text.
    contexts_file = paper_dir / "contexts.json"
    contexts = json.loads(contexts_file.read_text(encoding="utf-8")) if contexts_file.exists() else {}

    learn_hyphenation(paper_dir)
    records, papers = [], {}
    for pdf in sorted(paper_dir.glob("*.pdf")):
        title, items = extract_items(pdf)
        entry = titles.get(pdf.name, {})
        if isinstance(entry, str):
            entry = {"title": entry}
        if not entry:
            print(f"  note: {pdf.name} has no entry in titles.json "
                  f"(no system name or aliases)", file=sys.stderr)
        title = entry.get("title", title)
        system = entry.get("system", "")
        papers[title] = {"system": system, "aliases": entry.get("aliases", []), "file": pdf.name}
        pieces = [(section, chunk) for section, text in split_sections(items)
                  for chunk in chunk_text(text)]
        pieces += card_texts(cards.get(pdf.name, {}))
        for section, text in pieces:
            rec = {"id": f"c{len(records):04d}", "paper": title, "system": system,
                   "file": pdf.name, "section": section, "text": text}
            ctx = contexts.get(chunk_key(rec))
            if ctx:
                rec["context"] = ctx
            records.append(rec)
        mine = [r for r in records if r["file"] == pdf.name]
        n_cards = sum(r["section"] in CARD_SECTIONS for r in mine)
        n_ctx = sum("context" in r for r in mine)
        print(f"{pdf.name}: {len(mine)} chunks ({n_cards} cards, {n_ctx} with context)",
              file=sys.stderr)

    index = {"model": model_name if embed else None, "papers": papers, "chunks": records}

    if embed:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        # Prefix the paper, section and generated context so each vector knows where
        # the chunk comes from and what it is about.
        texts = [f"{r['paper']}" + (f" ({r['system']})" if r["system"] else "")
                 + f" | {r['section']}\n" + (f"{r['context']}\n" if r.get("context") else "")
                 + r["text"] for r in records]
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        for r, v in zip(records, vectors):
            r["embedding"] = [round(float(x), 5) for x in v]
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    p.add_argument("paper_dir", type=Path, nargs="?", default=here / "papers",
                   help="folder with the PDFs (default: papers/ next to this script)")
    p.add_argument("out", type=Path, nargs="?", default=here / "index.json",
                   help="output file (default: index.json next to this script)")
    p.add_argument("--no-embed", action="store_true", help="skip embeddings (for checking chunks)")
    p.add_argument("--model", default=EMBED_MODEL,
                   help="embedding model, e.g. BAAI/bge-base-en-v1.5 (default: %(default)s)")
    args = p.parse_args()

    index = build(args.paper_dir, embed=not args.no_embed, model_name=args.model)
    args.out.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {len(index['chunks'])} chunks to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()