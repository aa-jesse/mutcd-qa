"""Parse the MUTCD 11th Edition PDF into section-level and paragraph-level records.

Output: data/chunks.jsonl, one record per chunk with section id, title,
part, chapter, provision type (Standard, Guidance, Option, Support),
paragraph numbers and printed page.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pypdfium2 as pdfium

TOC_RE = re.compile(r"^Section (\d[A-Z]\.\d{2}) (.+?)\s*\.{3,}\s*\d+\s*$")
HEAD_RE = re.compile(r"^Section (\d[A-Z]\.\d{2}) ([A-Z].*)$")
CHAPTER_RE = re.compile(r"^CHAPTER (\d[A-Z])\. (.+)$")
LABEL_RE = re.compile(r"^(Standard|Guidance|Option|Support):\s*$")
PARA_RE = re.compile(r"^(\d{2}) (.*)$")
PAGE_HDR = [
    re.compile(r"^Page \d+ MUTCD 11th Edition.*$"),
    re.compile(r"^MUTCD 11th Edition.* Page \d+$"),
    re.compile(r"^(Sect\. .*)?\s*December 20\d\d$"),
    re.compile(r"^December 20\d\d\s*(Sect\. .*)?$"),
    re.compile(r"^Sect\. \d[A-Z]\.\d{2}( to \d[A-Z]\.\d{2})?$"),
    re.compile(r"^(December 20\d\d )?Month 20\d\d$"),
]
SKIP_TRIGGERS = ("intentionally left blank", "Subchapter and Section Organization",
                 "Sign or Plaque Sign Designation", "Sign Designation Section")
TABLE_TOKEN = re.compile(r"^(\d+(\.\d+)?|x|—|-|\*|[A-Z]\d+-\d+\w*|\(\w\)|\d+x)$")


def looks_tabular(line: str) -> bool:
    toks = line.split()
    if len(toks) < 4:
        return False
    return sum(bool(TABLE_TOKEN.match(t)) for t in toks) / len(toks) > 0.4
PAGE_NUM_RE = re.compile(r"(?:^Page (\d+) MUTCD)|(?:MUTCD 11th Edition.* Page (\d+)$)")
FIG_RE = re.compile(r"^(Table|Figure) \d[A-Z]?-\d+[a-z]?\.")
MAX_WORDS = 220
OVERLAP = 40

PART_NAMES = {
    "1": "General", "2": "Signs", "3": "Markings", "4": "Highway Traffic Signals",
    "5": "Automated Vehicles", "6": "Temporary Traffic Control",
    "7": "Traffic Control for School Areas", "8": "Traffic Control for Railroad and Light Rail Transit Grade Crossings",
    "9": "Traffic Control for Bicycle Facilities",
}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def read_pages(pdf_path: Path) -> list[str]:
    doc = pdfium.PdfDocument(str(pdf_path))
    return [doc[i].get_textpage().get_text_range().replace("\r", "") for i in range(len(doc))]


def read_toc(pages: list[str], body_start: int) -> dict[str, str]:
    """Section id -> full title from the table of contents (titles may wrap)."""
    toc: dict[str, str] = {}
    for text in pages[:body_start]:
        lines = [l.strip() for l in text.split("\n")]
        buf = ""
        for line in lines:
            if buf:
                line = buf + " " + line
                buf = ""
            m = TOC_RE.match(line)
            if m:
                toc[m.group(1)] = m.group(2).strip()
            elif re.match(r"^Section \d[A-Z]\.\d{2} ", line):
                buf = line  # wrapped title, join with next line
    return toc


def find_body_start(pages: list[str]) -> int:
    for i, t in enumerate(pages):
        if re.search(r"(?m)^Section 1A\.01 ", t) and "...." not in t:
            return i
    raise RuntimeError("Could not find Section 1A.01 in body")


def parse(pdf_path: Path) -> list[dict]:
    pages = read_pages(pdf_path)
    body_start = find_body_start(pages)
    toc = read_toc(pages, body_start)
    order = sorted(toc)  # ids sort correctly within the MUTCD scheme
    expected = set(toc)

    chunks: list[dict] = []
    cur = None  # current section dict
    chapter = ("", "")
    label = "Support"
    para = None

    def flush():
        nonlocal para
        if cur is not None and para is not None and para["text"].strip() and not FIG_RE.match(para["text"]):
            chunks.append({
                "section": cur["id"], "title": cur["title"],
                "part": cur["id"][0], "part_name": PART_NAMES.get(cur["id"][0], ""),
                "chapter": chapter[0], "chapter_title": chapter[1],
                "type": para["type"], "para": para["num"], "page": para["page"],
                "text": re.sub(r"\s+", " ", para["text"]).strip(),
            })
        para = None

    pending_title = None
    last_num = 0
    in_figure = False
    for pidx in range(body_start, len(pages)):
        lines = [l.rstrip() for l in pages[pidx].split("\n")]
        printed = None
        for l in lines:
            m = PAGE_NUM_RE.search(l.strip())
            if m:
                printed = int(m.group(1) or m.group(2))
                break
        in_figure = False
        for raw in lines:
            line = raw.strip()
            if not line or any(r.match(line) for r in PAGE_HDR):
                continue
            if pending_title is not None:
                # finish a wrapped section heading
                sid, partial = pending_title
                full = toc[sid]
                if norm(full).startswith(norm(partial + line)):
                    partial = partial + " " + line
                    if norm(partial) == norm(full):
                        pending_title = None
                    else:
                        pending_title = (sid, partial)
                    continue
                pending_title = None
            m = CHAPTER_RE.match(line)
            if m:
                chapter = (m.group(1), m.group(2).title())
                continue
            m = HEAD_RE.match(line)
            if m and m.group(1) in expected and norm(toc[m.group(1)]).startswith(norm(m.group(2))):
                flush()
                sid = m.group(1)
                expected.discard(sid)
                cur = {"id": sid, "title": toc[sid]}
                label = "Support"
                last_num = 0
                in_figure = False
                if norm(m.group(2)) != norm(toc[sid]):
                    pending_title = (sid, m.group(2))
                continue
            if cur is None:
                continue
            m = LABEL_RE.match(line)
            if m:
                flush()
                label = m.group(1)
                in_figure = False
                continue
            if FIG_RE.match(line) or line in ("Sign or Plaque", "Sign", "Designation", "Section") or any(t in line for t in SKIP_TRIGGERS) or looks_tabular(line):
                in_figure = True  # skip table and figure text until the next paragraph
                continue
            m = PARA_RE.match(line)
            if m:
                n = int(m.group(1))
                prev = int(para["num"]) if para is not None else last_num
                if n == prev + 1 or (not in_figure and para is None):
                    flush()
                    para = {"num": m.group(1), "type": label, "text": m.group(2), "page": printed}
                    last_num = n
                    in_figure = False
                    continue
            if para is not None and not in_figure:
                para["text"] += " " + line
    flush()
    missing = sorted(expected)
    if missing:
        print(f"warning: {len(missing)} TOC sections not found in body, e.g. {missing[:5]}")
    return chunks


def window(chunks: list[dict]) -> list[dict]:
    """Split long paragraphs (definition lists, long item lists) into overlapping windows.

    Each window keeps the paragraph's lead-in sentence so it stays readable alone.
    """
    out = []
    for c in chunks:
        words = c["text"].split()
        if len(words) <= MAX_WORDS + OVERLAP:
            out.append({**c, "part_idx": 0})
            continue
        lead = " ".join(words[:25]) + " ..."
        step = MAX_WORDS - OVERLAP
        for k, start in enumerate(range(0, len(words), step)):
            piece = " ".join(words[start:start + MAX_WORDS])
            out.append({**c, "part_idx": k, "text": piece if start == 0 else lead + " " + piece})
            if start + MAX_WORDS >= len(words):
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, type=Path)
    ap.add_argument("--out", default=Path("data/chunks.jsonl"), type=Path)
    args = ap.parse_args()
    chunks = window(parse(args.pdf))
    for i, c in enumerate(chunks):
        c["id"] = i
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    n_sec = len({c["section"] for c in chunks})
    print(f"wrote {len(chunks)} paragraph chunks across {n_sec} sections to {args.out}")


if __name__ == "__main__":
    main()
