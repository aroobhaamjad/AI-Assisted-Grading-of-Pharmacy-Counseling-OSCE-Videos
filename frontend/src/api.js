// All calls to the FastAPI backend. Paths are relative, so the same build works behind
// the Vite dev proxy (npm run dev) and when FastAPI serves the built app itself.
async function request(path, options = {}) {
  const res = await fetch(path, options);
  const text = await res.text();
  let body = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = text;
  }
  if (!res.ok) {
    const detail = body && body.detail !== undefined ? body.detail : body;
    const msg = Array.isArray(detail) ? detail.map((d) => (typeof d === "string" ? d : d.msg)).join("; ") : String(detail || res.statusText);
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return body;
}

const json = (method, data) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data ?? {}),
});

export const api = {
  health: () => request("/api/health"),
  rubric: () => request("/api/rubric"),
  videos: () => request("/api/videos"),
  video: (id) => request(`/api/videos/${id}`),
  upload: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/api/videos", { method: "POST", body: form });
  },
  process: (id, opts) => request(`/api/videos/${id}/process`, json("POST", opts)),
  transcript: (id) => request(`/api/videos/${id}/transcript`),
  grade: (id) => request(`/api/videos/${id}/grade`),
  review: (id) => request(`/api/videos/${id}/review`),
  saveReview: (id, data) => request(`/api/videos/${id}/review`, json("POST", data)),
  history: (id) => request(`/api/videos/${id}/review/history`),
  audioUrl: (id) => `/api/videos/${id}/audio`,
  evaluation: () => request("/api/evaluation/results"),
  runAgreement: (split = "all") => request(`/api/evaluation/grading?split=${split}`, { method: "POST" }),
};

export function fmtTime(sec) {
  if (sec === null || sec === undefined) return "";
  const s = Math.floor(sec);
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

export function fmtDuration(sec) {
  if (!sec && sec !== 0) return "–";
  const s = Math.round(sec);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export const pct = (x) => (x === null || x === undefined ? "–" : `${(x * 100).toFixed(1)}%`);
export const num = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
