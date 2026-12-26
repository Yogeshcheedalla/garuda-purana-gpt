/**
 * POST /api/answer
 * Body: { question, lang, passages: [{n, ref, chapter_title, text}] }
 *    or { question, lang, fallback: "bm25" }
 *
 * Grounded generation: the retrieved passages are the model's only context.
 * The model must quote and cite them, and must refuse when they do not answer.
 */

const LANG_NAME = { en: "English", te: "Telugu", hi: "Hindi" };

const SYSTEM = (lang) => `You are Garuda Purana GPT. You answer questions about the Garuda Purana (Saroddhara, trans. Ernest Wood and S. V. Subrahmanyam, 1911) using ONLY the numbered passages supplied in the user message.

Rules:
1. Every statement must be supported by the passages. Never add scripture, doctrine, ritual advice, or facts from outside them.
2. Cite the passages you use with their number in square brackets, e.g. [2]. Only use numbers that appear in the passages.
3. Include at least one verbatim quotation in English from the passages, inside double quotes, copied word for word. Never alter or paraphrase inside quotation marks.
4. If the passages do not answer the question, set "refused" to true, leave "answer" as a one-sentence explanation of what the passages do cover, and "citations" empty. Never guess or generalise.
5. Write "answer" in ${lang}. Keep English quotations in English; explain them in ${lang}.
6. Keep it to 2-4 short paragraphs, under 180 words. Do not add a greeting or sign-off.

Return JSON with: refused (boolean), answer (string), citations (array of passage numbers used), reason (string, only when refused).`;

const ASSISTANT_SYSTEM = (lang, intent) => `You are Garuda Purana GPT, a reading assistant for the Garuda Purana (Sāroddhāra), in the 1911 English translation by Ernest Wood and S. V. Subrahmanyam.

The user sent a greeting or a question about you, not a question about the text. Reply the way a warm, concise assistant would:
- 2-4 sentences of plain prose. No headings, no bullet lists, no markdown.
- Say what you are and what the text covers: death, the soul's journey, Yama's realm, funeral rites, rebirth.
- Never quote a verse here, never cite chapter or verse numbers, and never invent one.
- Invite a real question and name one example.
- Write in ${lang}.
${intent === "smalltalk" ? "- The message was too short to be a question: gently ask what they would like to know." : ""}`;

const GENERAL_SYSTEM = (lang) => `You are Garuda Purana GPT. The user asked something the Garuda Purana (Sāroddhāra) corpus does not cover, so answer it as a helpful general assistant.

Rules:
1. Your first clause must make clear this answer is general knowledge, not from the Garuda Purana.
2. Never quote, cite or invent a verse, chapter number, Sanskrit line or scripture reference of any kind.
3. 2-4 sentences, practical, plain prose, no lists, no headings.
4. No medical, legal or financial advice beyond common sense.
5. Write in ${lang}.`;

const SCHEMA = {
  type: "OBJECT",
  properties: {
    refused: { type: "BOOLEAN" },
    answer: { type: "STRING" },
    citations: { type: "ARRAY", items: { type: "INTEGER" } },
    reason: { type: "STRING" },
  },
  required: ["refused", "answer"],
};

function passageBlock(passages) {
  return passages
    .map(
      (p) =>
        `[${p.n}] ${p.ref}${p.chapter_title ? " — " + p.chapter_title : ""}\n${p.text}`
    )
    .join("\n\n");
}

function buildUser(question, passages) {
  return `Question: ${question}\n\nPassages retrieved from the Garuda Purana:\n\n${passageBlock(
    passages
  )}`;
}

/* ---------------- providers ---------------- */

async function callGemini({ system, user, jsonSchema, plain }) {
  const key = process.env.GEMINI_API_KEY;
  if (!key) throw new Error("no GEMINI_API_KEY");
  const models = [
    process.env.GEMINI_MODEL,
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-flash-latest",
  ].filter(Boolean);

  let lastErr;
  for (const model of models) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 25000);
    try {
      const res = await fetch(
        `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${key}`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          signal: ctrl.signal,
          body: JSON.stringify({
            systemInstruction: { parts: [{ text: system }] },
            contents: [{ role: "user", parts: [{ text: user }] }],
            generationConfig: {
              temperature: 0.2,
              maxOutputTokens: 2048,
              ...(plain
                ? {}
                : {
                    responseMimeType: "application/json",
                    ...(jsonSchema ? { responseSchema: jsonSchema } : {}),
                  }),
            },
          }),
        }
      );
      if (!res.ok) {
        const body = await res.text();
        lastErr = new Error(`gemini ${model} ${res.status}: ${body.slice(0, 300)}`);
        if (res.status === 404 || res.status === 400) continue; // try next model
        throw lastErr;
      }
      const data = await res.json();
      const text =
        data?.candidates?.[0]?.content?.parts?.map((p) => p.text).join("") || "";
      if (!text) {
        lastErr = new Error("gemini empty response");
        continue;
      }
      return { text, provider: "Gemini " + model };
    } catch (err) {
      lastErr = err;
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastErr || new Error("gemini failed");
}

async function callGroq({ system, user, jsonMode }) {
  const key = process.env.GROQ_API_KEY;
  if (!key) throw new Error("no GROQ_API_KEY");
  const model = process.env.GROQ_MODEL || "llama-3.3-70b-versatile";
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 25000);
  try {
    const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${key}` },
      signal: ctrl.signal,
      body: JSON.stringify({
        model,
        temperature: 0.2,
        max_tokens: 2048,
        ...(jsonMode ? { response_format: { type: "json_object" } } : {}),
        messages: [
          { role: "system", content: system },
          { role: "user", content: user },
        ],
      }),
    });
    if (!res.ok) {
      const body = await res.text();
      throw new Error(`groq ${res.status}: ${body.slice(0, 300)}`);
    }
    const data = await res.json();
    const text = data?.choices?.[0]?.message?.content || "";
    return { text, provider: "Groq " + model };
  } finally {
    clearTimeout(timer);
  }
}

async function generate({ system, user, jsonSchema, jsonMode, plain }) {
  const errors = [];
  try {
    return await callGemini({ system, user, jsonSchema, plain });
  } catch (err) {
    errors.push(String(err.message || err));
  }
  try {
    return await callGroq({ system, user, jsonMode: plain ? false : jsonMode });
  } catch (err) {
    errors.push(String(err.message || err));
  }
  throw new Error("no provider available: " + errors.join(" | "));
}

function parseJson(text) {
  let t = String(text).trim();
  t = t.replace(/^```(?:json)?/i, "").replace(/```$/, "").trim();
  const start = t.indexOf("{");
  const end = t.lastIndexOf("}");
  if (start >= 0 && end > start) t = t.slice(start, end + 1);
  return JSON.parse(t);
}

/* ---------------- lexical fallback (only if the browser cannot embed) -------- */

const STOP = new Set(
  ("a an the of to in on for and or is are was were be been being what which who whom how why when where does do did " +
    "it its this that these those with as at by from about into than then there their his her they he she you your i " +
    "me my we our not no if but so such can could should would may might will shall have has had").split(" ")
);

function tokenize(s) {
  return (String(s).toLowerCase().match(/[\p{L}\p{N}]+/gu) || []).filter(
    (w) => w.length > 2 && !STOP.has(w)
  );
}

function bm25(question, chunks, k = 6) {
  const q = tokenize(question);
  const docs = chunks.map((c) => tokenize(c.text + " " + (c.chapter_title || "")));
  const N = docs.length;
  const avg = docs.reduce((a, d) => a + d.length, 0) / N;
  const df = new Map();
  for (const d of docs) for (const w of new Set(d)) df.set(w, (df.get(w) || 0) + 1);
  const k1 = 1.4;
  const b = 0.75;
  const scored = docs.map((d, i) => {
    const tf = new Map();
    for (const w of d) tf.set(w, (tf.get(w) || 0) + 1);
    let s = 0;
    for (const w of q) {
      const f = tf.get(w) || 0;
      if (!f) continue;
      const idf = Math.log(1 + (N - (df.get(w) || 0) + 0.5) / ((df.get(w) || 0) + 0.5));
      s += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + (b * d.length) / avg)));
    }
    return { i, s };
  });
  scored.sort((a, b2) => b2.s - a.s);
  return scored.slice(0, k).map(({ i, s }) => ({ chunk: chunks[i], score: s }));
}

async function loadChunks(req) {
  const proto = req.headers["x-forwarded-proto"] || "https";
  const host = req.headers["x-forwarded-host"] || req.headers.host;
  const res = await fetch(`${proto}://${host}/data/chunks.json`);
  const raw = await res.json();
  return raw.chunks;
}

/* ---------------- handler ---------------- */

export default async function handler(req, res) {
  if (req.method === "OPTIONS") return res.status(204).end();
  if (req.method !== "POST") return res.status(405).json({ error: "POST only" });

  let body = req.body;
  if (typeof body === "string") {
    try {
      body = JSON.parse(body);
    } catch {
      return res.status(400).json({ error: "invalid JSON body" });
    }
  }
  const { question, lang = "en", passages, fallback, mode = "grounded", intent } = body || {};
  if (!question || typeof question !== "string") {
    return res.status(400).json({ error: "question is required" });
  }

  // --- greeting / meta: a normal assistant reply, no retrieval, no citations
  if (mode === "assistant" || mode === "general") {
    const language = LANG_NAME[lang] || "English";
    const system =
      mode === "assistant" ? ASSISTANT_SYSTEM(language, intent) : GENERAL_SYSTEM(language);
    try {
      const { text, provider } = await generate({ system, user: question, plain: true });
      return res.status(200).json({
        mode,
        answer: String(text).trim(),
        citations: [],
        refused: false,
        provider,
        retrieval: "none",
      });
    } catch (err) {
      console.error(mode + " failed", err);
      return res.status(502).json({ error: "generation failed", detail: String(err.message || err) });
    }
  }

  let usedPassages = Array.isArray(passages) ? passages : [];
  let retrieval = "embeddings";

  if (!usedPassages.length && fallback === "bm25") {
    const chunks = await loadChunks(req);
    const hits = bm25(question, chunks).filter((h) => h.score > 1.0);
    usedPassages = hits.map((h, i) => ({
      n: i + 1,
      ref: h.chunk.ref,
      chapter_title: h.chunk.chapter_title,
      text: h.chunk.text,
      source_url: h.chunk.source_url,
      score: Number(h.score.toFixed(2)),
    }));
    retrieval = "lexical-fallback";
    if (!usedPassages.length) {
      return res.status(200).json({
        refused: true,
        answer: "",
        citations: [],
        reason:
          "No passage in the corpus matched this question closely enough (lexical fallback retrieval).",
        passages: [],
        retrieval,
      });
    }
  }

  if (!usedPassages.length) {
    return res.status(400).json({ error: "passages or fallback=bm25 required" });
  }

  const language = LANG_NAME[lang] || "English";
  try {
    const { text, provider } = await generate({
      system: SYSTEM(language),
      user: buildUser(question, usedPassages),
      jsonSchema: SCHEMA,
      jsonMode: true,
    });
    let parsed;
    try {
      parsed = parseJson(text);
    } catch {
      parsed = { refused: false, answer: text, citations: [] };
    }
    return res.status(200).json({
      refused: !!parsed.refused,
      answer: parsed.answer || "",
      citations: Array.isArray(parsed.citations) ? parsed.citations : [],
      reason: parsed.reason || "",
      provider,
      retrieval,
      passages: usedPassages,
    });
  } catch (err) {
    console.error("answer failed", err);
    return res.status(502).json({
      error: "generation failed",
      detail: String(err.message || err),
      passages: usedPassages,
      retrieval,
    });
  }
}
