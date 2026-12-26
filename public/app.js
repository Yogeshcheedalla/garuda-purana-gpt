/* Garuda Purana GPT — client
 *
 * Retrieval runs here: the question is embedded with all-MiniLM-L6-v2
 * (transformers.js, int8 ONNX) and matched against passage vectors that were
 * precomputed at build time. Generation happens server-side in /api/answer,
 * which receives only the retrieved passages.
 */

const RELEVANCE_THRESHOLD = 0.32; // cosine; below this the app refuses without an LLM call
const TOP_K = 6;

const state = {
  index: null,
  extractor: null,
  modelState: "idle", // idle | loading | ready | failed
  lang: "auto",
  busy: false,
};

const el = {
  chat: document.getElementById("chat"),
  form: document.getElementById("ask"),
  input: document.getElementById("q"),
  send: document.getElementById("send"),
  status: document.getElementById("status"),
  engine: document.getElementById("engine"),
};

/* ---------------- index ---------------- */

function b64ToInt8(b64) {
  const bin = atob(b64);
  const out = new Int8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = (bin.charCodeAt(i) << 24) >> 24;
  return out;
}

async function loadIndex() {
  if (state.index) return state.index;
  const res = await fetch("/data/chunks.json");
  if (!res.ok) throw new Error("index fetch failed: " + res.status);
  const raw = await res.json();
  state.index = {
    meta: raw.meta,
    dim: raw.dim,
    chunks: raw.chunks,
    vecs: b64ToInt8(raw.vecs),
    scales: Float32Array.from(raw.scales),
  };
  el.engine.textContent =
    "Retrieval: all-MiniLM-L6-v2 · " + raw.chunks.length + " passages · in-browser";
  return state.index;
}

/* ---------------- embedding model ---------------- */

async function getExtractor() {
  if (state.extractor) return state.extractor;
  if (state.modelState === "loading") {
    while (state.modelState === "loading") await new Promise((r) => setTimeout(r, 150));
    return state.extractor;
  }
  state.modelState = "loading";
  setStatus("loading the embedding model (about 23 MB, once per browser)…");
  try {
    const mod = await import("https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2");
    mod.env.allowLocalModels = false;
    mod.env.useBrowserCache = true;
    const extractor = await mod.pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", {
      quantized: true,
      progress_callback: (p) => {
        if (p && p.status === "progress" && p.total) {
          const pct = Math.round((p.loaded / p.total) * 100);
          setStatus("loading the embedding model… " + pct + "%");
        }
      },
    });
    state.extractor = extractor;
    state.modelState = "ready";
    setStatus("");
    return extractor;
  } catch (err) {
    state.modelState = "failed";
    console.error("embedding model failed", err);
    setStatus("");
    return null;
  }
}

async function embed(text) {
  const extractor = await getExtractor();
  if (!extractor) return null;
  const out = await extractor(text, { pooling: "mean", normalize: true });
  return Float32Array.from(out.data);
}

/* ---------------- retrieval ---------------- */

function search(qvec, k = TOP_K) {
  const { chunks, vecs, scales, dim } = state.index;
  const scores = new Float32Array(chunks.length);
  for (let i = 0; i < chunks.length; i++) {
    let dot = 0;
    const off = i * dim;
    for (let j = 0; j < dim; j++) dot += vecs[off + j] * qvec[j];
    scores[i] = dot * scales[i]; // dequantise int8 -> float, both unit vectors
  }
  const order = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a]);
  return order.slice(0, k).map((i) => ({ chunk: chunks[i], score: scores[i] }));
}

/* ---------------- language ---------------- */

const hasTelugu = (s) => /[\u0C00-\u0C7F]/.test(s);
const hasDevanagari = (s) => /[\u0900-\u097F]/.test(s);

function answerLanguage(q) {
  if (state.lang !== "auto") return state.lang;
  if (hasTelugu(q)) return "te";
  if (hasDevanagari(q)) return "hi";
  return "en";
}

async function toEnglish(q) {
  // Non-Latin questions are translated for retrieval only; the answer comes back
  // in the question's own language.
  if (!hasTelugu(q) && !hasDevanagari(q)) return q;
  try {
    const res = await fetch("/api/translate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ text: q }),
    });
    if (!res.ok) throw new Error("translate " + res.status);
    const data = await res.json();
    return (data.english || "").trim() || q;
  } catch (err) {
    console.warn("translate failed, embedding original", err);
    return q;
  }
}

/* ---------------- rendering ---------------- */

function setStatus(t) {
  el.status.textContent = t || "";
}

function addUser(text) {
  const div = document.createElement("div");
  div.className = "msg user";
  div.innerHTML = '<div class="bubble"></div>';
  div.querySelector(".bubble").textContent = text;
  el.chat.appendChild(div);
  scrollDown();
}

function addBot(html, cls = "") {
  const div = document.createElement("div");
  div.className = "msg bot " + cls;
  div.innerHTML = '<div class="bubble"></div>';
  div.querySelector(".bubble").innerHTML = html;
  el.chat.appendChild(div);
  scrollDown();
  return div;
}

function scrollDown() {
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
}

const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function passagesHtml(passages, openFirst = false) {
  return passages
    .map(
      (p, i) => `
    <details class="passage" ${openFirst && i === 0 ? "open" : ""}>
      <summary>[${i + 1}] ${esc(p.ref)} — ${esc(p.chapter_title || "")}</summary>
      <p>${esc(p.text)}</p>
    </details>`
    )
    .join("");
}

function citationChips(passages, used) {
  if (!used || !used.length) return "";
  const chips = used
    .map((n) => {
      const p = passages[n - 1];
      if (!p) return "";
      return `<span class="cite" data-n="${n}" title="${esc(p.text.slice(0, 180))}">[${n}] ${esc(p.ref)}</span>`;
    })
    .join("");
  return `<div class="cites">${chips}</div>`;
}

/* ---------------- answer flow ---------------- */

async function ask(question) {
  if (state.busy || !question.trim()) return;
  state.busy = true;
  el.send.disabled = true;
  addUser(question);

  try {
    await loadIndex();
    const answerLang = answerLanguage(question);

    // 1. retrieval
    const englishQuery = await toEnglish(question);
    const qvec = await embed(englishQuery);

    if (!qvec) {
      // embedding model unavailable -> server-side lexical fallback
      setStatus("embedding model unavailable — using server-side lexical retrieval");
      const res = await fetch("/api/answer", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ question, lang: answerLang, fallback: "bm25" }),
      });
      const data = await res.json();
      renderAnswer(data, data.passages || [], { mode: "lexical fallback", best: null });
      return;
    }

    const hits = search(qvec);
    const best = hits.length ? hits[0].score : 0;
    const keep = hits.filter((h) => h.score >= RELEVANCE_THRESHOLD);
    setStatus("retrieved " + keep.length + " passages · best match " + best.toFixed(2));

    // 2. retrieval-level refusal: no LLM call at all
    if (!keep.length) {
      renderRefusal(question, [], best, "retrieval");
      return;
    }

    const passages = keep.map((h, i) => ({
      n: i + 1,
      ref: h.chunk.ref,
      chapter_title: h.chunk.chapter_title,
      text: h.chunk.text,
      source_url: h.chunk.source_url,
      score: Number(h.score.toFixed(3)),
    }));

    // 3. grounded generation
    const res = await fetch("/api/answer", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question, lang: answerLang, passages }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "answer failed");
    renderAnswer(data, passages, { mode: "embeddings", best });
  } catch (err) {
    console.error(err);
    addBot(
      `<p class="muted">Something went wrong: ${esc(err.message)}. Please try again.</p>`
    );
  } finally {
    state.busy = false;
    el.send.disabled = false;
    setStatus("");
  }
}

function renderAnswer(data, passages, info) {
  if (data.refused) {
    renderRefusal(data.question || "", passages, info.best, "model", data.reason);
    return;
  }
  const paras = String(data.answer || "")
    .split(/\n{2,}/)
    .filter((p) => p.trim())
    .map((p) => `<p>${esc(p).replace(/\[(\d+)\]/g, '<sup>[$1]</sup>')}</p>`)
    .join("");
  const html = `
    ${paras}
    ${citationChips(passages, data.citations || [])}
    ${passagesHtml(passages)}
    <div class="trace">retrieval: ${info.mode} · ${passages.length} passages${
    info.best != null ? " · best " + info.best.toFixed(2) : ""
  } · ${esc(data.provider || "model")}</div>`;
  addBot(html);
}

function renderRefusal(question, passages, best, layer, reason) {
  const why =
    layer === "retrieval"
      ? `No passage in the Garuda Purāṇa Sāroddhāra scored high enough to answer this. Best match: ${
          best != null ? best.toFixed(2) : "n/a"
        } (threshold ${RELEVANCE_THRESHOLD}). The app refuses rather than invent an answer.`
      : reason ||
        "The retrieved passages do not answer this question, so the model refused instead of speculating.";
  const html = `
    <div class="refusal">
      <span class="tag">no grounded answer</span>
      <p>${esc(why)}</p>
      <p class="muted">This corpus is the Sāroddhāra — 16 chapters on death, the journey of the soul, Yama's realm, funeral rites and rebirth. It does not cover topics outside the text.</p>
      ${
        passages.length
          ? `<p class="muted">Closest passages retrieved:</p>${passagesHtml(passages.slice(0, 3))}`
          : ""
      }
      <div class="trace">refusal layer: ${layer} · threshold ${RELEVANCE_THRESHOLD}</div>
    </div>`;
  addBot(html);
}

/* ---------------- wiring ---------------- */

el.form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = el.input.value.trim();
  if (!q) return;
  el.input.value = "";
  ask(q);
});

document.querySelectorAll(".chip.q").forEach((btn) => {
  btn.addEventListener("click", () => ask(btn.textContent.trim()));
});

document.querySelectorAll(".langbar button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".langbar button").forEach((b) => b.classList.remove("on"));
    btn.classList.add("on");
    state.lang = btn.dataset.lang;
  });
});

const about = document.getElementById("about");
document.getElementById("aboutlink").addEventListener("click", (e) => {
  e.preventDefault();
  about.showModal();
});
document.getElementById("closeabout").addEventListener("click", () => about.close());

// warm the index (not the model) so the first question feels instant
loadIndex().catch((e) => console.error(e));
