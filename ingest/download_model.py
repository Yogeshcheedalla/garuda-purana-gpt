#!/usr/bin/env python3
"""Download the embedding model used at build time and in the browser.

Both sides use the same int8 ONNX export of all-MiniLM-L6-v2, so vectors
produced here match query vectors produced by transformers.js in the browser.
"""
import os
import urllib.request

BASE = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/"
FILES = {"model/model_quantized.onnx": "onnx/model_quantized.onnx",
         "model/tokenizer.json": "tokenizer.json"}

if __name__ == "__main__":
    for dest, src in FILES.items():
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest):
            print("have", dest)
            continue
        print("downloading", src)
        urllib.request.urlretrieve(BASE + src, dest)
        print("  ->", dest, os.path.getsize(dest) // 1024, "KB")
