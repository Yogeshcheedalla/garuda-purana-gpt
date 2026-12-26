#!/usr/bin/env python3
"""Fetch the source pages for the corpus.

The Garuda Purana (Saroddhara), trans. Ernest Wood & S. V. Subrahmanyam, 1911,
proofed text at sacred-texts.com (public domain in the US, published pre-1923).

Pages: gpu02 = Introduction, gpu03..gpu18 = Chapters I..XVI.
The site sits behind a bot filter for plain curl from some networks, so this
script documents the URLs; parse.py consumes the extracted text saved as
fetch_*.json (one entry per page: {url, text}).
"""
URLS = ["https://sacred-texts.com/hin/gpu/gpu%02d.htm" % n for n in range(2, 19)]
if __name__ == "__main__":
    for u in URLS:
        print(u)
