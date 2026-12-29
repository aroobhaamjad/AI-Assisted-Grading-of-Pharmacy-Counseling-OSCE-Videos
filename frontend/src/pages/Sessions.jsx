import { Fragment, useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api.js";

function fmtDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function SessionDetail({ name }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let alive = true;
    api
      .session(name)
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(e.message));
    return () => {
      alive = false;
    };
  }, [name]);

  if (error)
    return (
      <div className="notice bad">Could not open this session: {error}</div>
    );
  if (!data) return <p className="muted small">Loading…</p>;
  if (!data.recordings.length)
    return <p className="muted small">This saved session has no recordings.</p>;

  return (
    <table className="table">
      <thead>
        <tr>
          <th>Student</th>
          <th>ID</th>
          <th className="right">AI score</th>
          <th className="right">Final</th>
          <th>Review</th>
        </tr>
      </thead>
      <tbody>
        {data.recordings.map((r) => (
          <tr key={r.anon_id}>
            <td>{r.name}</td>
            <td className="mono small muted">{r.anon_id}</td>
            <td className="right">
              {r.ai_totals
                ? `${r.ai_totals.suggested} / ${r.ai_totals.max_ai_scorable}`
                : "–"}
            </td>
            <td className="right">{r.final_total ?? "–"}</td>
            <td>
              {r.review_status ? (
                <span
                  className={`badge ${r.review_status === "final" ? "ok" : "neutral"}`}
                >
                  {r.review_status}
                </span>
              ) : (
                <span className="muted small">not reviewed</span>
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function Sessions() {
  const [rows, setRows] = useState(null);
  const [error, setError] = useState(null);
  const [open, setOpen] = useState(null); // which session is expanded
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();

  const load = useCallback(() => {
    api
      .sessions()
      .then((r) => {
        setRows(r);
        setError(null);
      })
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const openSession = async (s) => {
    if (
      !window.confirm(
        `Open the saved session “${s.name}” as the current session?\n\n` +
          `Your current session is saved automatically first, so nothing is lost. ` +
          `You can switch back any time from this page.`,
      )
    )
      return;
    setBusy(true);
    try {
      const res = await api.restoreSession(s.name);
      alert(
        `Opened “${s.name}”.` +
          (res.auto_saved
            ? ` Your previous session was saved as “${res.auto_saved}”.`
            : ""),
      );
      navigate("/");
    } catch (e) {
      alert(e.message);
    } finally {
      setBusy(false);
    }
  };

  const renameSession = async (s) => {
    const next = window.prompt("New name for this saved session:", s.name);
    if (next === null) return;
    try {
      await api.renameSession(s.name, next);
      if (open === s.name) setOpen(next.trim());
      load();
    } catch (e) {
      alert(e.message);
    }
  };

  const deleteSession = async (s) => {
    if (
      !window.confirm(
        `Delete the saved session “${s.name}” permanently?\n\nThis cannot be undone.`,
      )
    )
      return;
    try {
      await api.deleteSession(s.name);
      if (open === s.name) setOpen(null);
      load();
    } catch (e) {
      alert(e.message);
    }
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Saved sessions</h1>
          <p className="muted">
            Grading sessions you saved from the Recordings page. Open one any
            time to view or continue it — your current work is saved
            automatically when you switch.
          </p>
        </div>
      </div>

      {error && (
        <div className="notice bad">
          Could not reach the API: {error}. Is it running (uvicorn api:app)?
        </div>
      )}
      {!rows && !error && <p className="muted">Loading…</p>}
      {rows && rows.length === 0 && (
        <div className="empty">
          No saved sessions yet. On the Recordings page, use “Start new session”
          and turn on “Save this session first”.
        </div>
      )}

      {rows && rows.length > 0 && (
        <div className="card table-card">
          <table className="table">
            <thead>
              <tr>
                <th>Session</th>
                <th>Saved</th>
                <th className="right">Recordings</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {rows.map((s) => (
                <Fragment key={s.name}>
                  <tr>
                    <td>
                      <button
                        className="link"
                        onClick={() => setOpen(open === s.name ? null : s.name)}
                        title="Show the recordings in this session"
                      >
                        <strong>{s.name}</strong>
                      </button>
                    </td>
                    <td className="muted small">{fmtDate(s.saved_at)}</td>
                    <td className="right">{s.count ?? "–"}</td>
                    <td className="actions">
                      <button
                        className="btn secondary small"
                        onClick={() => setOpen(open === s.name ? null : s.name)}
                      >
                        {open === s.name ? "Hide" : "View"}
                      </button>
                      <button
                        className="btn small"
                        disabled={busy}
                        onClick={() => openSession(s)}
                        title="Load this session back into the Recordings screen"
                      >
                        Open
                      </button>
                      <button
                        className="btn secondary small"
                        onClick={() => renameSession(s)}
                      >
                        Rename
                      </button>
                      <button
                        className="btn ghost-danger small"
                        onClick={() => deleteSession(s)}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                  {open === s.name && (
                    <tr className="detail-row">
                      <td colSpan={4}>
                        <SessionDetail name={s.name} />
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
