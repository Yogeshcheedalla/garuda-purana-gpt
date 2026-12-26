/* Garuda Purana GPT — client
 *
 * Retrieval runs here: the question is embedded with all-MiniLM-L6-v2
 * (transformers.js, int8 ONNX) and matched against passage vectors that were
 * precomputed at build time. Generation happens server-side in /api/answer,
 * which receives only the retrieved passages.
 */

const GROUNDING_THRESHOLD = 0.30; // dense cosine below this, and no strong keyword hit -> general answer
const KEYWORD_THRESHOLD = 6.0;    // BM25 score strong enough to count as on-topic on its own
const TOP_K = 6;                  // passages passed to the answer model
const RRF_K = 60;                 // reciprocal rank fusion damping
const W_DENSE = 1.0, W_KEYWORD = 0.7;

const state = {
  index: null,
  extractor: null,
  modelState: "idle", // idle | loading | ready | failed
  lang: "auto",
  busy: false,
};

/* ---------------- intent gate ----------------
 * Greetings, thanks and questions about the app itself never touch retrieval.
 * There is nothing in a scripture corpus to retrieve for "hi", and a refusal
 * panel is the wrong answer to it. The gate runs before the embedding model
 * is even loaded, so it costs nothing and returns instantly.
 */

const GREETINGS = [
  "hi", "hii", "hiii", "hello", "helo", "hey", "heyy", "yo", "namaste", "namaskar",
  "namaskaram", "good morning", "good afternoon", "good evening", "good night", "gm", "gn",
  "thanks", "thank you", "thankyou", "thx", "ty", "ok", "okay", "k", "cool", "nice", "great",
  "bye", "goodbye", "see you", "see ya",
  "నమస్కారం", "నమస్తే", "హాయ్", "హలో", "ధన్యవాదాలు", "థాంక్స్", "బై", "సరే",
  "नमस्ते", "नमस्कार", "हाय", "हैलो", "धन्यवाद", "शुक्रिया", "ठीक", "अलविदा",
];

const META_RE = /(who are you|what are you|what is this|what's this|what can you do|what can i ask|how does this work|how do you work|what do you do|which text|what text|what is the garuda purana|what is garuda purana|what model|are you (chatgpt|gpt|an ai|a bot)|what are your sources|where does this come from|what language)/i;
const META_RE_NATIVE = /(నువ్వు ఎవరు|మీరు ఎవరు|ఇది ఏమిటి|ఏం చేయగలవు|ఏమి చేయగలవు|यह क्या है|तुम कौन हो|आप कौन हैं|तुम क्या कर सकते हो)/;
const QUESTION_WORDS = /\b(what|why|how|when|where|who|which|whose|is|are|was|were|does|do|did|can|could|should|would|will|tell|explain|describe|means|meaning)\b|\?|ఏమి|ఎందుకు|ఎలా|ఎప్పుడు|ఎక్కడ|ఎవరు|ఏది|क्या|क्यों|कैसे|कब|कहाँ|कौन/iu;

function normalize(s) {
  return s
    .toLowerCase()
    .replace(/[^\p{L}\p{M}\p{N}\s?]/gu, "")
    .replace(/\s+/g, " ")
    .trim();
}

function intentGate(raw) {
  const q = raw.trim();
  const n = normalize(q);
  if (!n) return { type: "smalltalk" };
  if (GREETINGS.includes(n)) return { type: "greeting" };
  const words = n.split(" ").filter(Boolean);
  if (!QUESTION_WORDS.test(q) && words.length <= 3 && GREETINGS.includes(words[0])) {
    return { type: "greeting" };
  }
  if (META_RE.test(q) || META_RE_NATIVE.test(q)) return { type: "meta" };
  const hasQuestion = QUESTION_WORDS.test(q);
  if (!hasQuestion && words.length <= 3) return { type: "smalltalk" };
  return null;
}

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
  state.index.keyword = buildKeywordIndex(state.index.chunks);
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

function denseScores(qvec) {
  const { chunks, vecs, scales, dim } = state.index;
  const scores = new Float32Array(chunks.length);
  for (let i = 0; i < chunks.length; i++) {
    let dot = 0;
    const off = i * dim;
    for (let j = 0; j < dim; j++) dot += vecs[off + j] * qvec[j];
    scores[i] = dot * scales[i]; // dequantise int8 -> float, both unit vectors
  }
  return scores;
}

/* ---- keyword retrieval: BM25 over the same passages, in the browser ---- */

const STOP = new Set(
  ("a an the of to in on for and or is are was were be been being what which who whom how why when where does do did " +
    "it its this that these those with as at by from about into than then there their his her they he she you your i " +
    "me my we our not no if but so such can could should would may might will shall have has had tell explain describe")
    .split(" ")
);

function tokenize(text) {
  const raw = String(text).toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
  return raw.filter((w) => w.length > 2 && !STOP.has(w));
}

function buildKeywordIndex(chunks) {
  const docs = chunks.map((c) => {
    const tf = new Map();
    const words = tokenize(c.text + " " + (c.chapter_title || "") + " " + c.ref);
    for (const w of words) tf.set(w, (tf.get(w) || 0) + 1);
    return { tf, len: words.length };
  });
  const df = new Map();
  for (const d of docs) for (const w of d.tf.keys()) df.set(w, (df.get(w) || 0) + 1);
  const avg = docs.reduce((a, d) => a + d.len, 0) / (docs.length || 1);
  return { docs, df, avg, N: docs.length };
}

function keywordScores(queryText) {
  const idx = state.index.keyword;
  const q = [...new Set(tokenize(queryText))];
  const out = new Float32Array(state.index.chunks.length);
  if (!q.length) return out;
  const k1 = 1.4, b = 0.75;
  for (let i = 0; i < idx.docs.length; i++) {
    const d = idx.docs[i];
    let s = 0;
    for (const w of q) {
      const f = d.tf.get(w) || 0;
      if (!f) continue;
      const df = idx.df.get(w) || 0;
      const idf = Math.log(1 + (idx.N - df + 0.5) / (df + 0.5));
      s += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + (b * d.len) / idx.avg)));
    }
    out[i] = s;
  }
  return out;
}

/** Reciprocal rank fusion of the dense and keyword rankings. */
function hybridSearch(qvec, queryText, k = TOP_K) {
  const dense = denseScores(qvec);
  const kw = keywordScores(queryText);
  const n = dense.length;

  const rankOf = (scores) => {
    const order = Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a]);
    const rank = new Int32Array(n).fill(n);
    order.forEach((idx, r) => { rank[idx] = r; });
    return rank;
  };
  const dRank = rankOf(dense);
  const kRank = rankOf(kw);

  const fused = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    fused[i] = W_DENSE / (RRF_K + dRank[i] + 1) + W_KEYWORD / (RRF_K + kRank[i] + 1);
  }
  const order = Array.from(fused.keys()).sort((a, b) => fused[b] - fused[a]);

  let bestDense = 0, bestKeyword = 0;
  for (let i = 0; i < n; i++) {
    if (dense[i] > bestDense) bestDense = dense[i];
    if (kw[i] > bestKeyword) bestKeyword = kw[i];
  }

  return {
    bestDense,
    bestKeyword,
    topical: bestDense >= GROUNDING_THRESHOLD || bestKeyword >= KEYWORD_THRESHOLD,
    hits: order.slice(0, k).map((i) => ({
      chunk: state.index.chunks[i],
      fused: fused[i],
      dense: dense[i],
      keyword: kw[i],
      denseRank: dRank[i] + 1,
      keywordRank: kRank[i] + 1,
    })),
  };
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
    const answerLang = answerLanguage(question);

    // 0. greetings and questions about the app: a normal assistant reply,
    //    no retrieval, no match score, no refusal panel
    const gate = intentGate(question);
    if (gate) {
      await assistantReply(gate.type, question, answerLang);
      return;
    }

    await loadIndex();

    // 1. hybrid retrieval: dense vectors + BM25, fused by reciprocal rank
    const englishQuery = await toEnglish(question);
    const qvec = await embed(englishQuery);

    if (!qvec) {
      // embedding model unavailable -> keyword-only, server side
      setStatus("embedding model unavailable — keyword retrieval only");
      const res = await fetch("/api/answer", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ question, lang: answerLang, fallback: "bm25" }),
      });
      const data = await res.json();
      if (!res.ok || data.refused) {
        await generalReply(question, answerLang, null);
        return;
      }
      renderAnswer(data, data.passages || [], { dense: null, keyword: null });
      return;
    }

    const { hits, bestDense, bestKeyword, topical } = hybridSearch(qvec, englishQuery, TOP_K);
    setStatus(
      "dense " + bestDense.toFixed(2) + " · keyword " + bestKeyword.toFixed(1) +
        (topical ? " · grounded answer" : " · general answer")
    );

    // 2. nothing in the text covers this: answer it generally, labelled as such
    if (!topical) {
      await generalReply(question, answerLang, bestDense);
      return;
    }

    const passages = hits.map((h, i) => ({
      n: i + 1,
      ref: h.chunk.ref,
      chapter_title: h.chunk.chapter_title,
      text: h.chunk.text,
      source_url: h.chunk.source_url,
      score: Number(h.dense.toFixed(3)),
    }));

    // 3. grounded generation from the retrieved passages
    const res = await fetch("/api/answer", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question, lang: answerLang, mode: "grounded", passages }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "answer failed");

    // 4. passages retrieved but they do not answer it: say so, answer generally
    if (data.refused) {
      await generalReply(question, answerLang, bestDense, "model");
      return;
    }
    renderAnswer(data, passages, { dense: bestDense, keyword: bestKeyword });
  } catch (err) {
    console.error(err);
    addBot(`<p class="muted">Something went wrong: ${esc(err.message)}. Please try again.</p>`);
  } finally {
    state.busy = false;
    el.send.disabled = false;
    setStatus("");
  }
}

function renderAnswer(data, passages, info) {
  const paras = String(data.answer || "")
    .split(/\n{2,}/)
    .filter((p) => p.trim())
    .map((p) => `<p>${esc(p).replace(/\[(\d+)\]/g, '<sup>[$1]</sup>')}</p>`)
    .join("");
  const html = `
    ${paras}
    ${citationChips(passages, data.citations || [])}
    ${passagesHtml(passages)}
    <div class="trace">hybrid retrieval · ${passages.length} passages${
    info.dense != null ? " · best dense " + info.dense.toFixed(2) : ""
  }${info.keyword != null ? " · best keyword " + info.keyword.toFixed(1) : ""} · ${esc(data.provider || "model")}</div>`;
  addBot(html);
}

const GATE_TEXT = {
  greeting: {
    en: "Namaste. I answer questions from the <strong>Garuda Purana</strong> — the Sāroddhāra, in the 1911 Wood &amp; Subrahmanyam translation — by retrieving passages and quoting them with chapter and verse. Ask me something like:",
    te: "నమస్కారం. నేను <strong>గరుడ పురాణం</strong> (సారోద్ధార, 1911 వుడ్ మరియు సుబ్రహ్మణ్యం అనువాదం) నుండి సంబంధిత పద్యాలను వెతికి, అధ్యాయం మరియు శ్లోకం సంఖ్యతో సహా చెబుతాను. ఇలా అడగండి:",
    hi: "नमस्ते। मैं <strong>गरुड पुराण</strong> (सारोद्धार, 1911 वुड और सुब्रमण्यम अनुवाद) से संबंधित श्लोक ढूँढकर, अध्याय और श्लोक संख्या के साथ उत्तर देता हूँ। ऐसे पूछें:",
  },
  meta: {
    en: "I am a retrieval-augmented reader of the <strong>Garuda Purana (Sāroddhāra)</strong> — 16 chapters on death, the journey of the soul, Yama's realm, funeral rites and rebirth, in the 1911 Wood &amp; Subrahmanyam translation. Every answer comes from passages pulled out of that text and quoted with chapter and verse; when nothing relevant is retrieved I say so and answer generally instead, clearly marked as not from the text. I never invent a verse or pass general knowledge off as scripture.",
    te: "నేను <strong>గరుడ పురాణం (సారోద్ధార)</strong> కోసం ఒక రిట్రీవల్ సహాయకుడిని — మరణం, ఆత్మ ప్రయాణం, యమ లోకం, అంత్యక్రియలు మరియు పునర్జన్మ గురించిన 16 అధ్యాయాలు, 1911 వుడ్ మరియు సుబ్రహ్మణ్యం అనువాదంలో. ప్రతి సమాధానం ఆ పాఠం నుండి తీసిన పద్యాల ఆధారంగానే ఉంటుంది, అధ్యాయం-శ్లోకం సంఖ్యతో సహా. సంబంధిత పద్యాలు దొరకనప్పుడు నేను ఊహించకుండా నిరాకరిస్తాను. పాఠంలో లేని విషయాల గురించి సమాధానం చెప్పను.",
    hi: "मैं <strong>गरुड पुराण (सारोद्धार)</strong> के लिए एक रिट्रीवल सहायक हूँ — मृत्यु, आत्मा की यात्रा, यमलोक, अंत्येष्टि और पुनर्जन्म पर 16 अध्याय, 1911 वुड और सुब्रमण्यम अनुवाद में। हर उत्तर उसी पाठ से लिए गए श्लोकों पर आधारित होता है, अध्याय और श्लोक संख्या के साथ। संबंधित श्लोक न मिलने पर मैं अनुमान लगाने के बजाय मना कर देता हूँ। पाठ से बाहर की बातों का उत्तर नहीं देता।",
  },
  smalltalk: {
    en: "I did not catch a question there. I only answer from the text of the Garuda Purana, so ask me something the scripture might cover:",
    te: "అందులో ప్రశ్న కనిపించలేదు. నేను గరుడ పురాణం పాఠం నుండి మాత్రమే సమాధానం చెబుతాను, కాబట్టి ఇలా అడగండి:",
    hi: "इसमें कोई प्रश्न नहीं दिखा। मैं केवल गरुड पुराण के पाठ से उत्तर देता हूँ, इसलिए ऐसे पूछें:",
  },
};

const GATE_EXAMPLES = {
  en: ["What happens to the soul after death?", "What are the torments of Yama's hell?", "What gifts should be given to a dying man?"],
  te: ["మరణం తర్వాత ఆత్మకు ఏమి జరుగుతుంది?", "యముని నరకంలో ఎలాంటి హింసలు ఉన్నాయి?"],
  hi: ["मृत्यु के बाद आत्मा का क्या होता है?", "यम के नरक में कैसे कष्ट हैं?"],
};

function exampleChips(lang) {
  const l = GATE_EXAMPLES[lang] ? lang : "en";
  return `<div class="chips">${GATE_EXAMPLES[l]
    .map((q) => `<button class="chip q">${esc(q)}</button>`)
    .join("")}</div>`;
}

function paragraphs(text) {
  return String(text)
    .split(/\n{2,}/)
    .filter((p) => p.trim())
    .map((p) => `<p>${esc(p).replace(/\n/g, "<br>")}</p>`)
    .join("");
}

/** Greeting / meta: a normal assistant reply. No retrieval, no citations. */
async function assistantReply(type, question, lang) {
  try {
    const res = await fetch("/api/answer", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question, lang, mode: "assistant", intent: type }),
    });
    const data = await res.json();
    if (!res.ok || !data.answer) throw new Error(data.error || "no answer");
    addBot(
      `${paragraphs(data.answer)}${exampleChips(lang)}` +
        `<div class="trace">assistant reply · no retrieval · ${esc(data.provider || "model")}</div>`
    );
  } catch (err) {
    // model unreachable: the static text still answers, still no refusal panel
    const l = GATE_TEXT[type][lang] ? lang : "en";
    addBot(
      `<p>${GATE_TEXT[type][l]}</p>${exampleChips(l)}<div class="trace">assistant reply · no retrieval</div>`
    );
  }
}

/** Off-topic, or retrieved passages that do not answer: a general answer,
 *  clearly marked as not from the text, with no verses and no citations. */
async function generalReply(question, lang, bestDense, cause = "threshold") {
  const scoreLine =
    bestDense == null ? "no scripture match" : "best scripture match " + bestDense.toFixed(2);
  const why =
    cause === "model"
      ? "passages were retrieved but they do not answer this"
      : "under the " + GROUNDING_THRESHOLD.toFixed(2) + " grounding threshold";
  try {
    const res = await fetch("/api/answer", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question, lang, mode: "general" }),
    });
    const data = await res.json();
    if (!res.ok || !data.answer) throw new Error(data.error || "no answer");
    addBot(
      `<span class="tag general">general answer · not from the Purana</span>${paragraphs(data.answer)}` +
        `<div class="trace">${scoreLine} · ${why} · no verses cited · ${esc(data.provider || "model")}</div>`,
      "general-msg"
    );
  } catch (err) {
    addBot(
      `<span class="tag general">general answer · not from the Purana</span>` +
        `<p>The language model is unreachable right now, so I cannot give a general answer either. I can still quote the text itself: ask something the Garuda Purana covers — death, the soul's journey, Yama's realm, funeral rites, rebirth.</p>` +
        `<div class="trace">${scoreLine} · generation unavailable</div>`,
      "general-msg"
    );
  }
}

/* ---------------- wiring ---------------- */

el.form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = el.input.value.trim();
  if (!q) return;
  el.input.value = "";
  ask(q);
});

// delegated: suggestion chips are added dynamically (intro card, intent gate)
el.chat.addEventListener("click", (e) => {
  const chip = e.target.closest(".chip.q");
  if (chip) ask(chip.textContent.trim());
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
