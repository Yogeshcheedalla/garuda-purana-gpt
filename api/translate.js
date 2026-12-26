/**
 * POST /api/translate  { text }
 * -> { english, provider }
 *
 * Telugu / Hindi questions are translated to English only so the (English)
 * embedding model can retrieve the right passages. The answer itself is
 * generated in the user's language by /api/answer.
 */

async function geminiTranslate(text) {
  const key = process.env.GEMINI_API_KEY;
  if (!key) throw new Error("no GEMINI_API_KEY");
  const models = [process.env.GEMINI_MODEL, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"].filter(Boolean);
  let lastErr;
  for (const model of models) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 20000);
    try {
      const res = await fetch(
        `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${key}`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          signal: ctrl.signal,
          body: JSON.stringify({
            systemInstruction: {
              parts: [
                {
                  text:
                    "Translate the user's question into clear English for a search engine. " +
                    "Keep proper nouns and scripture terms (Yama, Garuda, Vishnu, shraddha) transliterated. " +
                    "Output only the English translation, nothing else.",
                },
              ],
            },
            contents: [{ role: "user", parts: [{ text }] }],
            generationConfig: { temperature: 0, maxOutputTokens: 200 },
          }),
        }
      );
      if (!res.ok) {
        const body = await res.text();
        lastErr = new Error(`gemini ${model} ${res.status}: ${body.slice(0, 200)}`);
        if (res.status === 404 || res.status === 400) continue;
        throw lastErr;
      }
      const data = await res.json();
      const out = data?.candidates?.[0]?.content?.parts?.map((p) => p.text).join("").trim();
      if (!out) {
        lastErr = new Error("empty translation");
        continue;
      }
      return { english: out, provider: "Gemini " + model };
    } catch (err) {
      lastErr = err;
    } finally {
      clearTimeout(timer);
    }
  }
  throw lastErr || new Error("gemini translate failed");
}

async function groqTranslate(text) {
  const key = process.env.GROQ_API_KEY;
  if (!key) throw new Error("no GROQ_API_KEY");
  const model = process.env.GROQ_MODEL || "llama-3.3-70b-versatile";
  const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json", authorization: `Bearer ${key}` },
    body: JSON.stringify({
      model,
      temperature: 0,
      max_tokens: 200,
      messages: [
        {
          role: "system",
          content:
            "Translate the user's question into clear English for a search engine. Keep proper nouns and scripture terms transliterated. Output only the translation.",
        },
        { role: "user", content: text },
      ],
    }),
  });
  if (!res.ok) throw new Error(`groq ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const data = await res.json();
  return { english: (data?.choices?.[0]?.message?.content || "").trim(), provider: "Groq " + model };
}

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "POST only" });
  let body = req.body;
  if (typeof body === "string") {
    try {
      body = JSON.parse(body);
    } catch {
      return res.status(400).json({ error: "invalid JSON body" });
    }
  }
  const text = (body && body.text) || "";
  if (!text.trim()) return res.status(400).json({ error: "text is required" });

  const errors = [];
  for (const fn of [geminiTranslate, groqTranslate]) {
    try {
      const out = await fn(text);
      return res.status(200).json(out);
    } catch (err) {
      errors.push(String(err.message || err));
    }
  }
  return res.status(502).json({ error: "translation failed", detail: errors.join(" | ") });
}
