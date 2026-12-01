"""
build_index.py: turn research-paper PDFs into a searchable index.

Steps: extract text -> clean -> detect sections -> chunk -> embed -> save JSON.

Usage:
    python build_index.py                               # defaults: papers/ -> index.json
    python build_index.py papers/ index.json            # full run, explicit paths
    python build_index.py papers/ index.json --no-embed # inspect chunks only

Requirements:
    pip install pymupdf sentence-transformers
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pymupdf

# The same model exists for the browser as "Xenova/bge-small-en-v1.5"
# (Transformers.js), so questions can later be embedded on the website.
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
            if FRONT_MATTER_BLOCK_RE.search(block_text):
                continue                                   # author/affiliation footnotes
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = re.sub(r"\s+", " ", "".join(s["text"] for s in line["spans"])).strip()
                for bad, good in LIGATURES.items():
                    text = text.replace(bad, good)
                if NOISE_RE.match(text):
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


def join_lines(lines: list[str]) -> str:
    """Join PDF lines into prose, repairing words hyphenated across line breaks."""
    text = ""
    for line in lines:
        if text.endswith("-") and line[:1].islower():
            text = text[:-1] + line          # "interac-" + "tion" -> "interaction"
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


def build(paper_dir: Path, embed: bool) -> dict:
    # Optional papers/titles.json. Each entry is either "Paper title" or
    # {"title": "Paper title", "system": "VISID"}. The system name is added to every
    # chunk of that paper, so retrieval can tell papers about similar systems apart.
    titles_file = paper_dir / "titles.json"
    titles = json.loads(titles_file.read_text(encoding="utf-8")) if titles_file.exists() else {}
    records = []
    for pdf in sorted(paper_dir.glob("*.pdf")):
        title, items = extract_items(pdf)
        entry = titles.get(pdf.name, {})
        if isinstance(entry, str):
            entry = {"title": entry}
        title = entry.get("title", title)
        system = entry.get("system", "")
        for section, text in split_sections(items):
            for chunk in chunk_text(text):
                records.append({
                    "id": f"c{len(records):04d}",
                    "paper": title,
                    "system": system,
                    "file": pdf.name,
                    "section": section,
                    "text": chunk,
                })
        print(f"{pdf.name}: {sum(r['file'] == pdf.name for r in records)} chunks", file=sys.stderr)

    index = {"model": EMBED_MODEL if embed else None, "chunks": records}

    if embed:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBED_MODEL)
        # Prefix the paper and section so each vector knows where it came from.
        texts = [f"{r['paper']}" + (f" ({r['system']})" if r["system"] else "")
                 + f" | {r['section']}\n{r['text']}" for r in records]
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
    args = p.parse_args()

    index = build(args.paper_dir, embed=not args.no_embed)
    args.out.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {len(index['chunks'])} chunks to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
