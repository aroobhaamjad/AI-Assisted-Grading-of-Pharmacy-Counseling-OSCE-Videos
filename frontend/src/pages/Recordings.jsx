import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmtDuration } from "../api.js";

const STAGES = [
  ["transcribe", "Transcribe"],
  ["diarize", "Speakers"],
  ["extract", "Extract"],
  ["match", "Match"],
  ["grade", "Grade"],
];

function StatusBadge({ rec }) {
  const job = rec.job;
  if (job && (job.state === "queued" || job.state === "running")) {
    return (
      <span className="badge info">
        <span className="spinner" /> {job.state === "queued" ? "Queued" : `Running: ${job.stage || "starting"}`}
      </span>
    );
  }
  const cls = {
    failed: "bad", reviewed: "ok", graded: "accent", validated: "neutral", received: "neutral",
  }[rec.status] || "neutral";
  return <span className={`badge ${cls}`}>{rec.status}</span>;
}

function StageDots({ stages, job }) {
  return (
    <div className="stages">
      {STAGES.map(([key, label]) => {
        const running = job && job.state === "running" && job.stage === key;
        return (
          <span key={key} className={`stage ${stages[key] ? "done" : ""} ${running ? "running" : ""}`} title={label}>
            {label}
          </span>
        );
      })}
    </div>
  );
}

function Upload({ onDone }) {
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState(null);
  const [drag, setDrag] = useState(false);
  const input = useRef(null);

  const send = async (file) => {
    if (!file) return;
    setBusy(true);
    setMsg(null);
    try {
      const rec = await api.upload(file);
      setMsg({ ok: true, text: `Registered as ${rec.anon_id}. The original file name was not stored.` });
      onDone();
    } catch (e) {
      setMsg({ ok: false, text: e.message });
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  };

  return (
    <div
      className={`dropzone ${drag ? "drag" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); send(e.dataTransfer.files[0]); }}
    >
      <div>
        <strong>Add an approved recording</strong>
        <div className="muted small">.mp4, .mov, .mp3, .wav or .m4a. Drag a file here or</div>
      </div>
      <button className="btn" disabled={busy} onClick={() => input.current?.click()}>
        {busy ? "Uploading…" : "Choose file"}
      </button>
      <input ref={input} type="file" hidden accept=".mp4,.mov,.mp3,.wav,.m4a" onChange={(e) => send(e.target.files[0])} />
      {msg && <div className={`notice ${msg.ok ? "ok" : "bad"}`}>{msg.text}</div>}
    </div>
  );
}

export default function Recordings() {
  const [rows, setRows] = useState(null);
  const [error, setError] = useState(null);
  const [rerun, setRerun] = useState({});

  const load = useCallback(() => {
    api.videos().then((r) => { setRows(r); setError(null); }).catch((e) => setError(e.message));
  }, []);

  useEffect(() => { load(); }, [load]);

  // Poll while something is queued or running.
  const active = rows?.some((r) => r.job && ["queued", "running"].includes(r.job.state));
  useEffect(() => {
    if (!active) return;
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, [active, load]);

  const process = async (id) => {
    try {
      await api.process(id, rerun[id] ? { from_stage: rerun[id] } : {});
      load();
    } catch (e) {
      alert(e.message);
    }
  };

  const reviewed = rows?.filter((r) => r.review?.status === "final").length ?? 0;
  const graded = rows?.filter((r) => r.stages.grade).length ?? 0;
  const flagged = rows?.reduce((n, r) => n + (r.ai_totals?.criteria_needing_review || 0), 0) ?? 0;

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Recordings</h1>
          <p className="muted">Anonymised OSCE recordings, pipeline progress and review status.</p>
        </div>
      </div>

      {rows && (
        <div className="kpis">
          <div className="kpi"><div className="kpi-val">{rows.length}</div><div className="kpi-label">Recordings</div></div>
          <div className="kpi"><div className="kpi-val">{graded}</div><div className="kpi-label">AI-graded</div></div>
          <div className="kpi"><div className="kpi-val">{reviewed}</div><div className="kpi-label">Final reviews</div></div>
          <div className="kpi"><div className="kpi-val">{flagged}</div><div className="kpi-label">Criteria flagged for review</div></div>
        </div>
      )}

      <Upload onDone={load} />

      {error && <div className="notice bad">Could not reach the API: {error}. Is it running (uvicorn api:app)?</div>}
      {!rows && !error && <p className="muted">Loading…</p>}
      {rows && rows.length === 0 && <div className="empty">No recordings yet. Add one above.</div>}

      {rows && rows.length > 0 && (
        <div className="card table-card">
          <table className="table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Length</th>
                <th>Status</th>
                <th>Pipeline</th>
                <th className="right">AI score</th>
                <th className="right">Final</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const busy = r.job && ["queued", "running"].includes(r.job.state);
                const complete = r.stages.grade;
                return (
                  <tr key={r.anon_id}>
                    <td className="mono strong">{r.anon_id}</td>
                    <td>{fmtDuration(r.duration_sec)}</td>
                    <td>
                      <StatusBadge rec={r} />
                      {(r.status === "failed" || r.job?.state === "failed") && (
                        <div className="error-text" title={r.error || r.job?.error}>{r.error || r.job?.error}</div>
                      )}
                    </td>
                    <td><StageDots stages={r.stages} job={r.job} /></td>
                    <td className="right">
                      {r.ai_totals ? `${r.ai_totals.suggested} / ${r.ai_totals.max_ai_scorable}` : "–"}
                      {r.ai_totals?.criteria_needing_review > 0 && (
                        <div className="small warn-text">{r.ai_totals.criteria_needing_review} to review</div>
                      )}
                    </td>
                    <td className="right">
                      {r.review ? (
                        <>
                          {r.review.final_total}
                          <div className="small muted">{r.review.status}</div>
                        </>
                      ) : "–"}
                    </td>
                    <td className="actions">
                      <select
                        className="select"
                        value={rerun[r.anon_id] || ""}
                        onChange={(e) => setRerun({ ...rerun, [r.anon_id]: e.target.value })}
                        disabled={busy}
                        title="Which stages to run"
                      >
                        <option value="">Missing stages</option>
                        {STAGES.map(([k, l]) => <option key={k} value={k}>Re-run from {l}</option>)}
                      </select>
                      <button className="btn secondary" disabled={busy || (complete && !rerun[r.anon_id])} onClick={() => process(r.anon_id)}>
                        Process
                      </button>
                      <Link className="btn" to={`/recordings/${r.anon_id}`}>
                        {complete ? "Review" : "Open"}
                      </Link>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <p className="muted small">
        Processing runs on this computer's CPU, one recording at a time. Transcription and grading can take
        several minutes per recording.
      </p>
    </div>
  );
}
