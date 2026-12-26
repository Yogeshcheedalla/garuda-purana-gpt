#!/usr/bin/env python3
"""Build the retrieval index for Garuda Purana GPT.

- chunks the parsed verses (chapter/verse citations preserved)
- embeds every chunk with all-MiniLM-L6-v2 (ONNX, int8) - the same model the
  browser runs for query embedding via transformers.js
- writes public/data/chunks.json with int8-quantised vectors (base64)

Run: python3 ingest/build_index.py
"""
import base64
import json
import os
import re
import sys

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.join(ROOT, "model", "model_quantized.onnx")
TOKENIZER = os.path.join(ROOT, "model", "tokenizer.json")
OUT = os.path.join(ROOT, "public", "data", "chunks.json")

TARGET_CHARS = 700
MAX_VERSES = 6

ROMAN = ["0", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
         "XI", "XII", "XIII", "XIV", "XV", "XVI"]


def make_chunks(corpus):
    chunks = []
    for sec in corpus:
        if sec["kind"] == "introduction":
            text = re.sub(r"\s+", " ", sec["text"]).strip()
            # split the introduction into paragraph-ish chunks
            paras = [p.strip() for p in re.split(r"(?<=[.!?])\s{2,}", text) if p.strip()]
            buf = ""
            for p in paras:
                if len(buf) + len(p) > TARGET_CHARS and buf:
                    chunks.append({
                        "kind": "introduction",
                        "chapter": 0,
                        "chapter_title": sec["chapter_title"],
                        "ref": "Introduction",
                        "v_from": None,
                        "v_to": None,
                        "source_url": sec["source_url"],
                        "text": buf.strip(),
                    })
                    buf = p
                else:
                    buf = (buf + " " + p).strip()
            if buf:
                chunks.append({
                    "kind": "introduction",
                    "chapter": 0,
                    "chapter_title": sec["chapter_title"],
                    "ref": "Introduction",
                    "v_from": None,
                    "v_to": None,
                    "source_url": sec["source_url"],
                    "text": buf.strip(),
                })
            continue

        verses = sec["verses"]
        i = 0
        while i < len(verses):
            group = []
            size = 0
            while i < len(verses) and len(group) < MAX_VERSES:
                a, b, t = verses[i]
                if group and size + len(t) > TARGET_CHARS:
                    break
                group.append(verses[i])
                size += len(t)
                i += 1
            if not group:
                break
            v_from = group[0][0]
            v_to = group[-1][1]
            vref = ("v. %d" % v_from) if v_from == v_to else ("v. %d-%d" % (v_from, v_to))
            chunks.append({
                "kind": "chapter",
                "chapter": sec["chapter"],
                "chapter_title": sec["chapter_title"].rstrip("."),
                "ref": "Ch. %s, %s" % (ROMAN[sec["chapter"]], vref),
                "v_from": v_from,
                "v_to": v_to,
                "source_url": sec["source_url"],
                "text": " ".join(t for _, _, t in group),
            })
    for n, c in enumerate(chunks):
        c["id"] = "gpu-%03d" % (n + 1)
    return chunks


class Embedder:
    def __init__(self):
        self.tok = Tokenizer.from_file(TOKENIZER)
        self.tok.enable_truncation(max_length=256)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        self.sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts, batch_size=16):
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encs = self.tok.encode_batch(batch)
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]  # (B, T, 384)
            m = mask[..., None].astype(np.float32)
            summed = (hidden * m).sum(axis=1)
            counts = np.clip(m.sum(axis=1), 1e-9, None)
            emb = summed / counts
            emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)
            out.append(emb.astype(np.float32))
        return np.vstack(out)


def quantize(mat):
    """int8 per-vector symmetric quantisation."""
    scales = np.abs(mat).max(axis=1) / 127.0
    scales[scales == 0] = 1e-6
    q = np.round(mat / scales[:, None]).astype(np.int8)
    return q, scales.astype(np.float32)


def main():
    corpus = json.load(open(os.path.join(HERE, "corpus.json")))
    chunks = make_chunks(corpus)
    print("chunks:", len(chunks), "chars:", sum(len(c["text"]) for c in chunks))

    emb = Embedder()
    # embed with a short title prefix so chapter context helps retrieval
    texts = ["%s. %s" % (c["chapter_title"], c["text"]) for c in chunks]
    vecs = emb.encode(texts)
    print("vectors:", vecs.shape)

    q, scales = quantize(vecs)
    blob = base64.b64encode(q.tobytes()).decode()

    payload = {
        "meta": {
            "corpus": "Garuda Purana (Saroddhara), trans. Ernest Wood & S. V. Subrahmanyam, 1911",
            "license": "Public domain (published 1911)",
            "source": "https://sacred-texts.com/hin/gpu/index.htm",
            "model": "Xenova/all-MiniLM-L6-v2 (int8 ONNX, mean pooled, L2 normalised)",
            "dim": int(vecs.shape[1]),
            "count": len(chunks),
            "quant": "int8 per-vector, scale = max|v|/127",
        },
        "dim": int(vecs.shape[1]),
        "vecs": blob,
        "scales": [float(s) for s in scales],
        "chunks": chunks,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(payload, open(OUT, "w"), ensure_ascii=False)
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")

    # sanity check: nearest neighbours for a few probes
    def search(qtext, k=5):
        v = emb.encode([qtext])[0]
        sims = vecs @ v
        idx = np.argsort(-sims)[:k]
        print("\nQ:", qtext)
        for j in idx:
            print("  %.3f %s :: %s" % (sims[j], chunks[j]["ref"], chunks[j]["text"][:110]))

    for probe in ["What happens to the soul after death?",
                  "What are the torments of Yama's hell?",
                  "What gifts should be given to a dying man?",
                  "What is the price of bitcoin today?"]:
        search(probe)


if __name__ == "__main__":
    main()
