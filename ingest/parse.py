#!/usr/bin/env python3
"""Parse the sacred-texts HTML extractions of the Garuda Purana (Saroddhara)
translation by Ernest Wood and S. V. Subrahmanyam (1911) into verse-level
chunks with chapter/verse citations.

Input: /tmp/gpu/fetch_*.json (one entry per chapter page, markdown-ish text)
Output: ingest/raw/chNN.txt + ingest/corpus.json
"""
import json
import os
import re
import glob

RAW_DIR = os.path.join(os.path.dirname(__file__), "raw")
os.makedirs(RAW_DIR, exist_ok=True)

ROMAN = {
    "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8,
    "IX": 9, "X": 10, "XI": 11, "XII": 12, "XIII": 13, "XIV": 14, "XV": 15,
    "XVI": 16,
}


def load_pages():
    pages = {}
    for path in sorted(glob.glob("/tmp/gpu/fetch_*.json")):
        for item in json.load(open(path)):
            m = re.search(r"gpu(\d+)\.htm", item["url"])
            if m:
                pages[int(m.group(1))] = item["text"]
    return pages


def strip_wrapper(text):
    """Remove the site header/nav and the footer/footnote apparatus."""
    lines = text.split("\n")
    # Header: everything up to and including the chapter heading line(s).
    start = 0
    for i, line in enumerate(lines):
        if line.startswith("#### "):
            start = i + 1
            break
    body = lines[start:]

    # Footer: cut at the footnote block, the reading-progress line or the copyright.
    cut = len(body)
    for i, line in enumerate(body):
        s = line.strip()
        if s.startswith("Copyright ©") or re.match(r"^\d+ of \d+ ·", s):
            cut = min(cut, i)
        if s.upper() in ("FOOTNOTES", "FOOTNOTES:"):
            cut = min(cut, i)
        # footnote list rows look like "12. 8:5" (number + page:verse ref)
        if re.match(r"^\d+\.\s+\d+:\d+\s*$", s):
            cut = min(cut, i)
    body = body[:cut]

    out = []
    for line in body:
        s = line.rstrip()
        if not s.strip():
            out.append("")
            continue
        if re.match(r"^p\.\s*\d+$", s.strip()):  # page markers from the printed book
            continue
        if s.strip().startswith("## ") or s.strip() == "Collapse chapter list":
            continue
        out.append(s)
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chapter_meta(page_no, text):
    """Chapter number and title from the heading lines."""
    m = re.search(r"^#\s*(.+)$", text, re.M)
    title = None
    for line in text.split("\n"):
        if line.startswith("#### "):
            title = line[5:].strip()
            break
    return title


def split_verses(text):
    """Split body text into [(verse_from, verse_to, text)]."""
    # verse numbers appear at line starts: "12. ", "3-5. "
    parts = re.split(r"(?m)^(\d+(?:\s*-\s*\d+)?)\.\s+", text)
    verses = []
    # parts[0] is any preamble before the first numbered verse
    i = 1
    while i < len(parts) - 1:
        num = parts[i].strip()
        body = parts[i + 1].strip()
        body = re.sub(r"\s+", " ", body).strip()
        body = re.sub(r"\s*Footnotes?\s+\d+\s+notes?\s*$", "", body, flags=re.I)
        if body:
            if "-" in num:
                a, b = [x.strip() for x in num.split("-")]
                verses.append((int(a), int(b), body))
            else:
                verses.append((int(num), int(num), body))
        i += 2
    return verses


def main():
    pages = load_pages()
    # page 02 = introduction, pages 03..18 = chapters I..XVI
    corpus = []
    for page_no in range(2, 19):
        text = pages[page_no]
        body = strip_wrapper(text)
        title = chapter_meta(page_no, text)
        if page_no == 2:
            open(os.path.join(RAW_DIR, "intro.txt"), "w").write(body)
            corpus.append({
                "kind": "introduction",
                "chapter": 0,
                "chapter_title": "Introduction (Sris Chandra Vasu, 1911)",
                "source_url": "https://sacred-texts.com/hin/gpu/gpu02.htm",
                "text": body,
            })
            continue
        ch = page_no - 2  # page 03 -> chapter 1
        open(os.path.join(RAW_DIR, "ch%02d.txt" % ch), "w").write(body)
        verses = split_verses(body)
        corpus.append({
            "kind": "chapter",
            "chapter": ch,
            "chapter_title": title or "",
            "source_url": "https://sacred-texts.com/hin/gpu/gpu%02d.htm" % page_no,
            "verses": [[a, b, t] for a, b, t in verses],
        })
        print("ch%02d  title=%-60s verses=%d" % (ch, (title or "")[:60], len(verses)))

    json.dump(corpus, open(os.path.join(os.path.dirname(__file__), "corpus.json"), "w"),
              ensure_ascii=False, indent=1)
    total = sum(len(c.get("verses", [])) for c in corpus)
    print("chapters:", len([c for c in corpus if c['kind'] == 'chapter']), "verses:", total)


if __name__ == "__main__":
    main()
