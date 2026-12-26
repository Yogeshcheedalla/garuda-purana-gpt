export default function handler(req, res) {
  res.status(200).json({
    ok: true,
    gemini: !!process.env.GEMINI_API_KEY,
    groq: !!process.env.GROQ_API_KEY,
    gemini_model: process.env.GEMINI_MODEL || "gemini-2.5-flash",
    groq_model: process.env.GROQ_MODEL || "llama-3.3-70b-versatile",
  });
}
