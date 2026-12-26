# Garuda Purana GPT

A retrieval-augmented question-answering app over the **Garuda Purana (Sāroddhāra)**, in the 1911 English translation by Ernest Wood and S. V. Subrahmanyam.

**Live:** https://garuda-purana-gpt.vercel.app

Ask a question and the app retrieves the passages that answer it, then has a language model answer **only** from those passages, quoting them and citing chapter and verse. If nothing relevant is retrieved, it refuses instead of inventing an answer.

```
question
   │
   ├─ (Telugu / Hindi) translate to English ──► /api/translate ──► Gemini
   │
   ├─ embed question ........ all-MiniLM-L6-v2 (int8 ONNX, runs in the browser)
   │
   ├─ cosine search over 304 precomputed passage vectors
   │
   ├─ best score < 0.32 ─────────────────────► refuse (no LLM call at all)
   │
   └─ top-6 passages ──► /api/answer ──► Gemini 2.5 Flash (Groq fallback)
                                   └─► grounded answer + citations, or a refusal
```

## What is real

- **Corpus.** 16 chapters, 651 verses of the Sāroddhāra, split into 304 passages. Each keeps its chapter, verse range and source URL. Source: the proofed public-domain text at sacred-texts.com; the raw chapter text is committed under `ingest/raw/`.
- **Embeddings.** Real sentence embeddings, not keyword search. `all-MiniLM-L6-v2` (384-dim, int8 ONNX) embedded every passage at build time (`ingest/build_index.py`). The **same model runs in the browser** through transformers.js to embed the question, and the app does the cosine search over the int8 vectors itself.
- **Citations.** The model only sees the retrieved passages and must cite them by number; the UI maps each citation back to the passage with its chapter and verse, expandable in place.
- **Refusal, two layers.**
  1. *Retrieval layer:* if the best passage scores below 0.32 the app refuses without calling the language model at all.
  2. *Model layer:* above the threshold, the model is instructed to return `refused: true` when the passages do not answer the question.
  Both are demonstrated in the screenshots: an off-topic question scored 0.12 and was refused at the retrieval layer; a Bitcoin question retrieved plausible-looking passages and was refused by the model.
- **Multilingual.** Telugu and Hindi questions are translated to English for retrieval only, then answered in the question's language with the English source quoted. The corpus itself is English; there is no Sanskrit or Telugu text in the index.
- **No secrets in the repo.** `GEMINI_API_KEY` / `GROQ_API_KEY` live in Vercel environment variables.

## What is not there (honest limits)

- The corpus is **one abridged English translation** (the Sāroddhāra, the death-and-rebirth section), not the full 8,000-verse Purana and not the Sanskrit mūla. Questions about chapters the Sāroddhāra does not cover are refused, correctly but unhelpfully.
- Retrieval is dense-only (no BM25 hybrid, no reranker), so very specific verse lookups ("Ch. III, v. 65") are weak.
- The English text is a 1911 translation with 1911 diction and transliteration (`Viṣṇu`, `Garuḍa`).
- Telugu/Hindi retrieval quality depends on the translation step: if the translation misses a scripture term, the wrong passages come back.
- `all-MiniLM-L6-v2` is English-only, which is why the translation step exists. A multilingual embedding model would remove that dependency at the cost of a ~120 MB download.
- Free-tier rate limits apply to the generation API; a burst of traffic will hit them.

## Run it locally

```bash
npm install                       # only for the ingest tooling
python3 -m pip install onnxruntime tokenizers numpy
python3 ingest/download_model.py  # all-MiniLM-L6-v2 int8 ONNX (~23 MB)
python3 ingest/parse.py           # chapters -> verses (needs the fetched pages)
python3 ingest/build_index.py     # passages -> public/data/chunks.json

# serve the static site and the api/ functions (Vercel CLI)
npx vercel dev
```

`GEMINI_API_KEY` and/or `GROQ_API_KEY` must be set in the environment; either provider alone is enough.

## Layout

```
public/index.html      chat UI
public/app.js          in-browser embedding, cosine search, rendering
public/styles.css
public/data/chunks.json  304 passages + int8 vectors (base64) + metadata
api/answer.js          grounded generation, JSON-mode, refusal, Groq fallback
api/translate.js       Telugu/Hindi -> English query translation
api/health.js          which providers are configured
ingest/parse.py        chapter pages -> verse-level corpus
ingest/build_index.py  chunking + ONNX embedding + int8 quantisation
ingest/raw/*.txt       source text as fetched
```

## Licence

Code: MIT. Source text: public domain (published 1911, proofed by sacred-texts.com). Not affiliated with any publisher or institution; a reading aid over one translation, not a substitute for the Sanskrit text or a teacher.
