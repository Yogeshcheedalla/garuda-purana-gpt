# Garuda Purana GPT

A retrieval-augmented question-answering app over the **Garuda Purana (Sāroddhāra)**, in the 1911 English translation by Ernest Wood and S. V. Subrahmanyam.

**Live:** https://garuda-purana-gpt.vercel.app

Ask a question and the app retrieves the passages that answer it, then has a language model answer **only** from those passages, quoting them and citing chapter and verse. Ask something the text does not cover and it says so and answers it generally, clearly labelled as not from the Purana. It never invents a verse either way.

```
question
   │
   ├─ greeting / "what can you do" / short non-question
   │        └──► /api/answer (assistant mode) ──► normal assistant reply, no retrieval
   │
   ├─ (Telugu / Hindi) translate to English ──► /api/translate ──► Gemini
   │
   ├─ embed question ........ all-MiniLM-L6-v2 (int8 ONNX, runs in the browser)
   ├─ keyword score ......... BM25 over the same passages, in the browser
   ├─ fuse .................. reciprocal rank fusion (dense 1.0, keyword 0.7)
   │
   ├─ no grounding (dense < 0.30 and keyword weak)
   │        └──► /api/answer (general mode) ──► helpful answer, labelled "not from the Purana"
   │
   └─ grounded ──► /api/answer (grounded mode) ──► quoted, cited answer
                                └─► if the passages do not answer it: general mode, labelled
```

## What is real

- **Corpus.** 16 chapters, 651 verses of the Sāroddhāra, split into 304 passages. Each keeps its chapter, verse range and source URL. Source: the proofed public-domain text at sacred-texts.com; the raw chapter text is committed under `ingest/raw/`.
- **Hybrid retrieval.** Two retrievers run over the same 304 passages and their rankings are fused with reciprocal rank fusion (dense weight 1.0, keyword 0.7, damping k=60):
  - *Dense:* real sentence embeddings, not keyword search. `all-MiniLM-L6-v2` (384-dim, int8 ONNX) embedded every passage at build time (`ingest/build_index.py`); the **same model runs in the browser** through transformers.js to embed the question, and the app does the cosine search over the int8 vectors itself.
  - *Keyword:* BM25, built in the browser at load from the same passages (`buildKeywordIndex` in `public/app.js`), with the chapter title and verse reference in the indexed text so "Ch. III" or "Tamisra" hits.

  Dense alone was weak on exact verse lookups and on rare transliterated names, which is exactly where BM25 is strong; BM25 alone drowns in common words, which is where the embeddings are strong. Fusing them fixed the verse lookups without loosening the grounding test, which still uses the dense score.
- **Citations.** The model only sees the retrieved passages and must cite them by number; the UI maps each citation back to the passage with its chapter and verse, expandable in place.
- **Intent gate.** Greetings ("hi", "namaste", "thanks"), questions about the app itself ("what can you do", "which text is this") and short turns that are plainly not questions never reach retrieval. There is nothing in a scripture corpus to retrieve for "hello", so the gate sends them to the model in *assistant* mode: a short, ordinary reply saying what the app is, what the text covers and one or two example questions to tap. No citations, no match score, no refusal panel. It runs before the embedding model is even loaded. English, Telugu and Hindi. Real questions are untouched: "What is Yama?" goes to retrieval; "Yama" alone gets the gate's gentle prompt.
- **Off-topic questions get a real answer, clearly labelled.** If the text does not cover the question (dense score under 0.30 and no strong keyword hit), the app answers it in *general* mode and labels the bubble **"general answer · not from the Purana"**, with the best scripture score shown underneath as supporting detail. The same happens when passages were retrieved but the model judges they do not answer the question. Nothing is a dead end, and the label is never hidden.
- **The integrity rule that survives all of it.** The app never invents a verse, never fabricates a chapter or verse number, and never presents general knowledge as scripture. A grounded answer quotes and cites; a general answer carries no citation at all and says it is not from the text.
- **The grounding test.** Two checks decide whether an answer is allowed to claim scripture:
  1. *Retrieval:* the dense score must reach 0.30, or a keyword hit must be strong (BM25 >= 6.0). Below that, the question is treated as outside the text.
  2. *Model:* even with passages in hand, the model returns `refused: true` when they do not answer the question, and the app then falls back to a labelled general answer.

  A grounded answer is quoted and cited. A general answer carries no citation, no verse, and the label "not from the Purana". Neither invents scripture.
- **Multilingual.** Telugu and Hindi questions are translated to English for retrieval only, then answered in the question's language with the English source quoted. The corpus itself is English; there is no Sanskrit or Telugu text in the index.
- **No secrets in the repo.** `GEMINI_API_KEY` / `GROQ_API_KEY` live in Vercel environment variables.

## What is not there (honest limits)

- The corpus is **one abridged English translation** (the Sāroddhāra, the death-and-rebirth section), not the full 8,000-verse Purana and not the Sanskrit mūla. Questions about chapters the Sāroddhāra does not cover are refused, correctly but unhelpfully.
- No cross-encoder reranker: fusion picks the six passages the model sees, and a reranker would pick better ones on ambiguous questions.
- The English text is a 1911 translation with 1911 diction and transliteration (`Viṣṇu`, `Garuḍa`).
- Telugu/Hindi retrieval quality depends on the translation step: if the translation misses a scripture term, the wrong passages come back. BM25 runs on the English translation of the question for the same reason.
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
