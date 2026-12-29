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
    const msg = Array.isArray(detail)
      ? detail.map((d) => (typeof d === "string" ? d : d.msg)).join("; ")
      : String(detail || res.statusText);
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
  upload: (file, medications = "", studentName = "") => {
    const form = new FormData();
    form.append("file", file);
    form.append("medications", medications);
    form.append("student_name", studentName);
    return request("/api/videos", { method: "POST", body: form });
  },
  setMedications: (id, medications) =>
    request(`/api/videos/${id}/medications`, json("PUT", { medications })),
  setName: (id, studentName) =>
    request(
      `/api/videos/${id}/name`,
      json("PUT", { student_name: studentName }),
    ),
  process: (id, opts) =>
    request(`/api/videos/${id}/process`, json("POST", opts)),
  transcript: (id) => request(`/api/videos/${id}/transcript`),
  grade: (id) => request(`/api/videos/${id}/grade`),
  review: (id) => request(`/api/videos/${id}/review`),
  saveReview: (id, data) =>
    request(`/api/videos/${id}/review`, json("POST", data)),
  history: (id) => request(`/api/videos/${id}/review/history`),
  deleteVideo: (id) => request(`/api/videos/${id}`, { method: "DELETE" }),
  sessions: () => request("/api/sessions"),
  session: (name) => request(`/api/sessions/${encodeURIComponent(name)}`),
  currentSession: () => request("/api/session/current"),
  archiveSession: (name = "", overwrite = false) =>
    request("/api/sessions/archive", json("POST", { name, overwrite })),
  restoreSession: (name) =>
    request(`/api/sessions/${encodeURIComponent(name)}/restore`, {
      method: "POST",
    }),
  renameSession: (name, newName) =>
    request(
      `/api/sessions/${encodeURIComponent(name)}/rename`,
      json("PUT", { name: newName }),
    ),
  deleteSession: (name) =>
    request(`/api/sessions/${encodeURIComponent(name)}`, { method: "DELETE" }),
  resetSession: ({
    archive = false,
    name = "",
    update_existing = false,
  } = {}) =>
    request(
      "/api/session/reset",
      json("POST", { archive, name, update_existing }),
    ),
  audioUrl: (id) => `/api/videos/${id}/audio`,
  evaluation: () => request("/api/evaluation/results"),
  runAgreement: (split = "all") =>
    request(`/api/evaluation/grading?split=${split}`, { method: "POST" }),
  exportScoresUrl: (format = "xlsx") => `/api/export/scores?format=${format}`,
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

export const pct = (x) =>
  x === null || x === undefined ? "–" : `${(x * 100).toFixed(1)}%`;
export const num = (x, d = 3) =>
  x === null || x === undefined ? "–" : Number(x).toFixed(d);

// "Viberzi (generic: eluxadoline)" for each station medication
export function stationText(station) {
  if (!station || !station.medications || station.medications.length === 0)
    return "";
  return station.medications
    .map((m) => {
      const other = [];
      const brand = (m.brand || []).filter(
        (b) => b.toLowerCase() !== m.entered.toLowerCase(),
      );
      const generic = (m.generic || []).filter(
        (g) => g.toLowerCase() !== m.entered.toLowerCase(),
      );
      if (generic.length) other.push(`generic: ${generic.join(", ")}`);
      if (brand.length) other.push(`brand: ${brand.join(", ")}`);
      return other.length ? `${m.entered} (${other.join("; ")})` : m.entered;
    })
    .join(", ");
}
