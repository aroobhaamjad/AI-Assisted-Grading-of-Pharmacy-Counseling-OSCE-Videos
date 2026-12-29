import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmtDuration, stationText } from "../api.js";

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
        <span className="spinner" />{" "}
        {job.state === "queued"
          ? "Queued"
          : `Running: ${job.stage || "starting"}`}
      </span>
    );
  }
  const cls =
    {
      failed: "bad",
      reviewed: "ok",
      graded: "accent",
      validated: "neutral",
      received: "neutral",
    }[rec.status] || "neutral";
  return <span className={`badge ${cls}`}>{rec.status}</span>;
}

function StageDots({ stages, job }) {
  return (
    <div className="stages">
      {STAGES.map(([key, label]) => {
        const running = job && job.state === "running" && job.stage === key;
        return (
          <span
            key={key}
            className={`stage ${stages[key] ? "done" : ""} ${running ? "running" : ""}`}
            title={label}
          >
            {label}
          </span>
        );
      })}
    </div>
  );
}

function StudentCell({ rec, onSaved }) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState("");
  const [busy, setBusy] = useState(false);
  const named = !!(rec.student_name && rec.student_name.trim());

  const save = async () => {
    setBusy(true);
    try {
      await api.setName(rec.anon_id, value);
      setEditing(false);
      onSaved();
    } catch (e) {
      alert(e.message);
    } finally {
      setBusy(false);
    }
  };

  if (editing) {
    return (
      <div className="station-edit">
        <input
          id={`name-${rec.anon_id}`}
          className="input"
          value={value}
          autoFocus
          placeholder="Student name"
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && save()}
        />
        <button className="btn secondary small" disabled={busy} onClick={save}>
          Save
        </button>
        <button
          className="btn secondary small"
          onClick={() => setEditing(false)}
        >
          Cancel
        </button>
      </div>
    );
  }
  return (
    <div className="student-name">
      <span className="strong">{rec.name}</span>
      {!named && rec.original_filename && (
        <span className="muted small" title="From the uploaded file name">
          (file)
        </span>
      )}
      <button
        className="link small"
        onClick={() => {
          setValue(named ? rec.student_name : "");
          setEditing(true);
        }}
      >
        {named ? "Edit" : "Set name"}
      </button>
    </div>
  );
}

function StationCell({ rec, onSaved }) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState("");
  const [busy, setBusy] = useState(false);
  const text = stationText(rec.station);
  const flagged = rec.station?.medications?.some(
    (m) => m.needs_review || m.note,
  );

  const save = async () => {
    setBusy(true);
    try {
      await api.setMedications(rec.anon_id, value);
      setEditing(false);
      onSaved();
    } catch (e) {
      alert(e.message);
    } finally {
      setBusy(false);
    }
  };

  if (editing) {
    return (
      <div className="station-edit">
        <input
          id={`meds-${rec.anon_id}`}
          className="input"
          value={value}
          autoFocus
          placeholder="e.g. Viberzi"
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && save()}
        />
        <button className="btn secondary small" disabled={busy} onClick={save}>
          Save
        </button>
        <button
          className="btn secondary small"
          onClick={() => setEditing(false)}
        >
          Cancel
        </button>
      </div>
    );
  }
  return (
    <div className="station">
      {text ? (
        <span title={rec.station?.note || ""}>{text}</span>
      ) : (
        <span className="muted">–</span>
      )}
      {flagged && (
        <span
          className="badge warn"
          title="Not found exactly in RxNorm, or not looked up yet"
        >
          check
        </span>
      )}
      <button
        className="link small"
        onClick={() => {
          setValue((rec.station?.entered || []).join(", "));
          setEditing(true);
        }}
      >
        {text ? "Edit" : "Add"}
      </button>
    </div>
  );
}

function Upload({ onDone }) {
  const [meds, setMeds] = useState("");
  const [student, setStudent] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState(null);
  const [drag, setDrag] = useState(false);
  const input = useRef(null);

  const send = async (fileList) => {
    const files = Array.from(fileList || []).filter(Boolean);
    if (files.length === 0) return;
    setBusy(true);
    setMsg(null);
    const done = [];
    const failed = [];
    // A student name only makes sense for a single file; names for the rest
    // are set afterward with "Set name" (they default to the filename).
    const nameFor = files.length === 1 ? student : "";
    for (const file of files) {
      try {
        const rec = await api.upload(file, meds, nameFor);
        done.push(rec);
      } catch (e) {
        failed.push(`${file.name}: ${e.message}`);
      }
    }
    if (done.length === 1 && failed.length === 0) {
      const rec = done[0];
      const st = stationText(rec.station);
      setMsg({
        ok: true,
        text: `Registered “${rec.name}” as ${rec.anon_id}${st ? ` · station medication: ${st}` : ""}.`,
      });
    } else if (done.length && !failed.length) {
      setMsg({ ok: true, text: `Registered ${done.length} recordings.` });
    } else if (done.length && failed.length) {
      setMsg({
        ok: false,
        text: `Registered ${done.length}; ${failed.length} failed — ${failed.join("; ")}`,
      });
    } else {
      setMsg({ ok: false, text: failed.join("; ") });
    }
    if (done.length) {
      setMeds("");
      setStudent("");
      onDone();
    }
    setBusy(false);
    if (input.current) input.current.value = "";
  };

  return (
    <div
      className={`dropzone ${drag ? "drag" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDrag(true);
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        send(e.dataTransfer.files);
      }}
    >
      <div className="upload-text">
        <strong>Add an approved recording</strong>
        <div className="muted small">
          .mp4, .mov, .mp3, .wav or .m4a. Drag files here or choose one or more.
        </div>
      </div>
      <label className="upload-meds">
        <span className="label">Student name (optional)</span>
        <input
          id="upload-student"
          className="input"
          value={student}
          placeholder="e.g. Jane Smith"
          disabled={busy}
          onChange={(e) => setStudent(e.target.value)}
        />
      </label>
      <label className="upload-meds">
        <span className="label">Medication(s) for this station</span>
        <input
          id="upload-meds"
          className="input"
          value={meds}
          placeholder="e.g. Viberzi"
          disabled={busy}
          onChange={(e) => setMeds(e.target.value)}
        />
      </label>
      <button
        className="btn"
        disabled={busy}
        onClick={() => input.current?.click()}
      >
        {busy ? "Uploading…" : "Choose file(s)"}
      </button>
      <input
        ref={input}
        type="file"
        hidden
        multiple
        accept=".mp4,.mov,.mp3,.wav,.m4a"
        onChange={(e) => send(e.target.files)}
      />
      {msg && (
        <div className={`notice ${msg.ok ? "ok" : "bad"}`}>{msg.text}</div>
      )}
    </div>
  );
}

export default function Recordings() {
  const [rows, setRows] = useState(null);
  const [error, setError] = useState(null);
  const [rerun, setRerun] = useState({});
  const [resetOpen, setResetOpen] = useState(false);
  const [saveFirst, setSaveFirst] = useState(true);
  const [saveMode, setSaveMode] = useState("update"); // "update" an opened session, or "new"
  const [sessionName, setSessionName] = useState("");
  const [origin, setOrigin] = useState(null); // saved session the live data was opened from
  const [resetBusy, setResetBusy] = useState(false);
  const [vocab, setVocab] = useState(() => {
    try {
      return localStorage.getItem("osce.vocab") || "";
    } catch {
      return "";
    }
  });
  const changeVocab = (v) => {
    setVocab(v);
    try {
      localStorage.setItem("osce.vocab", v);
    } catch {
      /* storage unavailable */
    }
  };

  const load = useCallback(() => {
    api
      .videos()
      .then((r) => {
        setRows(r);
        setError(null);
      })
      .catch((e) => setError(e.message));
    api
      .currentSession()
      .then((d) => setOrigin(d.name))
      .catch(() => setOrigin(null));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  // Poll while something is queued or running.
  const active = rows?.some(
    (r) => r.job && ["queued", "running"].includes(r.job.state),
  );
  useEffect(() => {
    if (!active) return;
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, [active, load]);

  const process = async (id) => {
    try {
      const opts = rerun[id] ? { from_stage: rerun[id] } : {};
      if (vocab) opts.whisper_vocab = vocab;
      await api.process(id, opts);
      load();
    } catch (e) {
      alert(e.message);
    }
  };

  const reviewed =
    rows?.filter((r) => r.review?.status === "final").length ?? 0;
  const graded = rows?.filter((r) => r.stages.grade).length ?? 0;
  const flagged =
    rows?.reduce(
      (n, r) => n + (r.ai_totals?.criteria_needing_review || 0),
      0,
    ) ?? 0;

  const exportScores = (format) => {
    const a = document.createElement("a");
    a.href = api.exportScoresUrl(format);
    a.rel = "noopener";
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  const removeRecording = async (r) => {
    if (
      !window.confirm(
        `Delete “${r.name}” (${r.anon_id})?\n\n` +
          `This permanently removes the recording, its AI results and any saved grade. ` +
          `This cannot be undone.`,
      )
    )
      return;
    try {
      await api.deleteVideo(r.anon_id);
      load();
    } catch (e) {
      alert(e.message);
    }
  };

  const updating = saveFirst && !!origin && saveMode === "update";
  const savingNew = saveFirst && !updating;

  const startNewSession = async () => {
    const n = rows?.length ?? 0;
    let message;
    if (updating) {
      message =
        `Update the saved session “${origin}” with the current ${n} recording(s), ` +
        `then clear the screen to start a new session?`;
    } else if (savingNew) {
      message =
        `Save the current ${n} recording(s)${sessionName ? ` as “${sessionName}”` : ""}, ` +
        `then clear the screen to start a new session?`;
    } else {
      message =
        `Permanently delete all ${n} recording(s) and their grades to start a new session?\n\n` +
        `This cannot be undone. Turn on “Save this session first” if you want to keep them.`;
    }
    if (!window.confirm(message)) return;
    setResetBusy(true);
    try {
      const res = await api.resetSession({
        archive: saveFirst,
        update_existing: updating,
        name: savingNew ? sessionName : "",
      });
      setResetOpen(false);
      setSessionName("");
      setSaveMode("update");
      load();
      alert(
        res.archived
          ? `${updating ? "Updated" : "Saved as"} “${res.archived.name}”. ` +
              `Cleared ${res.cleared} recording(s) — ready for a new session.`
          : `Cleared ${res.cleared} recording(s) — ready for a new session.`,
      );
    } catch (e) {
      alert(e.message);
    } finally {
      setResetBusy(false);
    }
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Recordings</h1>
          <p className="muted">
            OSCE recordings, pipeline progress and review status.
          </p>
        </div>
        <div className="export-actions">
          <span className="small muted">Export all student scores</span>
          <div className="export-buttons">
            <button
              className="btn secondary"
              disabled={!graded}
              title={
                graded
                  ? "Download an Excel spreadsheet of every recording's scores"
                  : "No graded recordings yet"
              }
              onClick={() => exportScores("xlsx")}
            >
              Excel
            </button>
            <button
              className="btn secondary"
              disabled={!graded}
              title={
                graded
                  ? "Download a PDF of every recording's scores"
                  : "No graded recordings yet"
              }
              onClick={() => exportScores("pdf")}
            >
              PDF
            </button>
            <button
              className="btn secondary"
              disabled={!rows || rows.length === 0 || active}
              title={
                active
                  ? "Wait for processing to finish"
                  : "Save and/or clear this session to start a new one"
              }
              onClick={() => setResetOpen((v) => !v)}
            >
              Start new session
            </button>
          </div>
        </div>
      </div>

      {resetOpen && (
        <div className="card session-panel">
          <div className="session-panel-head">
            <strong>Start a new grading session</strong>
            <button className="link small" onClick={() => setResetOpen(false)}>
              Close
            </button>
          </div>
          <p className="muted small">
            This clears every recording and grade from the screen so the next
            session starts fresh. Your rubric, medications and any previously
            saved sessions are kept.
          </p>
          {origin && (
            <p className="muted small">
              This session was opened from the saved session “{origin}”.
            </p>
          )}
          <label className="session-row">
            <input
              type="checkbox"
              checked={saveFirst}
              onChange={(e) => setSaveFirst(e.target.checked)}
            />
            <span>Save this session first (so you can keep these grades)</span>
          </label>
          {saveFirst && origin && (
            <div className="session-save-opts">
              <label className="session-row">
                <input
                  type="radio"
                  name="savemode"
                  checked={saveMode === "update"}
                  onChange={() => setSaveMode("update")}
                />
                <span>Update the saved session “{origin}” (recommended)</span>
              </label>
              <label className="session-row">
                <input
                  type="radio"
                  name="savemode"
                  checked={saveMode === "new"}
                  onChange={() => setSaveMode("new")}
                />
                <span>Save as a new session instead</span>
              </label>
              {saveMode === "new" && (
                <label className="session-row">
                  <span className="label small">
                    New session name (optional)
                  </span>
                  <input
                    className="input"
                    value={sessionName}
                    placeholder="e.g. Fall 2026 — Station A"
                    onChange={(e) => setSessionName(e.target.value)}
                  />
                </label>
              )}
            </div>
          )}
          {saveFirst && !origin && (
            <label className="session-row">
              <span className="label small">Session name (optional)</span>
              <input
                className="input"
                value={sessionName}
                placeholder="e.g. Fall 2026 — Station A"
                onChange={(e) => setSessionName(e.target.value)}
              />
            </label>
          )}
          <div className="session-actions-row">
            <button
              className="btn danger"
              disabled={resetBusy}
              onClick={startNewSession}
            >
              {resetBusy
                ? "Working…"
                : updating
                  ? "Update & clear"
                  : saveFirst
                    ? "Save & clear"
                    : "Clear without saving"}
            </button>
            <button
              className="btn secondary small"
              onClick={() => setResetOpen(false)}
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {rows && (
        <div className="kpis">
          <div className="kpi">
            <div className="kpi-val">{rows.length}</div>
            <div className="kpi-label">Recordings</div>
          </div>
          <div className="kpi">
            <div className="kpi-val">{graded}</div>
            <div className="kpi-label">AI-graded</div>
          </div>
          <div className="kpi">
            <div className="kpi-val">{reviewed}</div>
            <div className="kpi-label">Final reviews</div>
          </div>
          <div className="kpi">
            <div className="kpi-val">{flagged}</div>
            <div className="kpi-label">Criteria flagged for review</div>
          </div>
        </div>
      )}

      <Upload onDone={load} />

      <div className="process-settings">
        <label htmlFor="vocab-mode" className="small">
          Transcription: expect the station's drug names
        </label>
        <select
          id="vocab-mode"
          className="select"
          value={vocab}
          onChange={(e) => changeVocab(e.target.value)}
        >
          <option value="">Off</option>
          <option value="prompt">On (prompt)</option>
          <option value="hotwords">On (hotwords)</option>
        </select>
        <span className="muted small">
          Applies to Process. Choose the mode that wins in Model selection.
        </span>
      </div>

      {error && (
        <div className="notice bad">
          Could not reach the API: {error}. Is it running (uvicorn api:app)?
        </div>
      )}
      {!rows && !error && <p className="muted">Loading…</p>}
      {rows && rows.length === 0 && (
        <div className="empty">No recordings yet. Add one above.</div>
      )}

      {rows && rows.length > 0 && (
        <div className="card table-card">
          <table className="table">
            <thead>
              <tr>
                <th>Student</th>
                <th>ID</th>
                <th>Length</th>
                <th>Station medication</th>
                <th>Status</th>
                <th>Pipeline</th>
                <th className="right">AI score</th>
                <th className="right">Final</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const busy =
                  r.job && ["queued", "running"].includes(r.job.state);
                const complete = r.stages.grade;
                return (
                  <tr key={r.anon_id}>
                    <td>
                      <StudentCell rec={r} onSaved={load} />
                    </td>
                    <td className="mono small muted">{r.anon_id}</td>
                    <td>{fmtDuration(r.duration_sec)}</td>
                    <td>
                      <StationCell rec={r} onSaved={load} />
                    </td>
                    <td>
                      <StatusBadge rec={r} />
                      {(r.status === "failed" || r.job?.state === "failed") && (
                        <div
                          className="error-text"
                          title={r.error || r.job?.error}
                        >
                          {r.error || r.job?.error}
                        </div>
                      )}
                    </td>
                    <td>
                      <StageDots stages={r.stages} job={r.job} />
                    </td>
                    <td className="right">
                      {r.ai_totals
                        ? `${r.ai_totals.suggested} / ${r.ai_totals.max_ai_scorable}`
                        : "–"}
                      {r.ai_totals?.criteria_needing_review > 0 && (
                        <div className="small warn-text">
                          {r.ai_totals.criteria_needing_review} to review
                        </div>
                      )}
                    </td>
                    <td className="right">
                      {r.review ? (
                        <>
                          {r.review.final_total}
                          <div className="small muted">{r.review.status}</div>
                        </>
                      ) : (
                        "–"
                      )}
                    </td>
                    <td className="actions">
                      <select
                        className="select"
                        value={rerun[r.anon_id] || ""}
                        onChange={(e) =>
                          setRerun({ ...rerun, [r.anon_id]: e.target.value })
                        }
                        disabled={busy}
                        title="Which stages to run"
                      >
                        <option value="">Missing stages</option>
                        {STAGES.map(([k, l]) => (
                          <option key={k} value={k}>
                            Re-run from {l}
                          </option>
                        ))}
                      </select>
                      <button
                        className="btn secondary small"
                        disabled={busy || (complete && !rerun[r.anon_id])}
                        onClick={() => process(r.anon_id)}
                      >
                        Process
                      </button>
                      <Link
                        className="btn small"
                        to={`/recordings/${r.anon_id}`}
                      >
                        {complete ? "Review" : "Open"}
                      </Link>
                      <button
                        className="btn ghost-danger small"
                        disabled={busy}
                        title="Delete this recording and its results"
                        onClick={() => removeRecording(r)}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <p className="muted small">
        Processing runs on this computer's CPU, one recording at a time.
        Transcription and grading can take several minutes per recording.
      </p>
    </div>
  );
}
