import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, fmtTime } from "../api.js";

const FILTERS = [
  ["all", "All"],
  ["review", "Needs review"],
  ["awarded", "Points suggested"],
  ["notobserved", "Not observed"],
  ["changed", "Changed by me"],
];

function readReviewer() {
  try {
    return localStorage.getItem("osce.reviewer") || "";
  } catch {
    return "";
  }
}
function writeReviewer(v) {
  try {
    localStorage.setItem("osce.reviewer", v);
  } catch {
    /* storage unavailable */
  }
}

function Highlight({ text, quote }) {
  if (!quote) return <>{text}</>;
  const i = text.toLowerCase().indexOf(quote.toLowerCase());
  if (i < 0) return <>{text}</>;
  return (
    <>
      {text.slice(0, i)}
      <mark>{text.slice(i, i + quote.length)}</mark>
      {text.slice(i + quote.length)}
    </>
  );
}

function ConfidenceBadge({ level }) {
  if (!level) return null;
  const cls = { high: "ok", medium: "warn", low: "bad" }[level];
  return <span className={`badge ${cls}`}>{level} confidence</span>;
}

function ScorePicker({ max, value, onChange, disabled }) {
  return (
    <div className="score-picker" role="radiogroup">
      {Array.from({ length: max + 1 }, (_, i) => (
        <button
          key={i}
          type="button"
          role="radio"
          aria-checked={value === i}
          className={value === i ? "on" : ""}
          disabled={disabled}
          onClick={() => onChange(i)}
        >
          {i}
        </button>
      ))}
    </div>
  );
}

function CriterionCard({ c, decision, setDecision, onSeek, readOnly }) {
  const [open, setOpen] = useState(false);
  const ai = c.suggested_points;
  const changed =
    ai !== null &&
    ai !== undefined &&
    decision.final_points !== null &&
    decision.final_points !== ai;
  return (
    <div
      className={`criterion ${c.needs_review ? "flagged" : ""}`}
      id={`crit-${c.criterion_id}`}
    >
      <div className="crit-head">
        <div>
          <span className="crit-id mono">{c.criterion_id}</span>
          <span className="crit-name">{c.name}</span>
        </div>
        <div className="crit-max">
          {c.max_points} pt{c.max_points > 1 ? "s" : ""}
        </div>
      </div>

      <div className="crit-meta">
        {c.instructor_only ? (
          <span className="badge neutral">Instructor only</span>
        ) : (
          <>
            <span className="ai-score">
              AI: <strong>{ai}</strong> / {c.max_points}
            </span>
            <ConfidenceBadge level={c.confidence} />
            {c.needs_review && <span className="badge bad">Review</span>}
            {c.points_basis === "not-observed" && (
              <span className="badge neutral">Not observed</span>
            )}
            {changed && <span className="badge accent">Changed</span>}
          </>
        )}
        <button className="link small" onClick={() => setOpen(!open)}>
          {open ? "Hide" : "Show"} criterion text
        </button>
      </div>
      {open && <p className="crit-desc">{c.description}</p>}

      {c.components && (
        <ul className="components">
          {c.components.map((comp) => (
            <li key={comp.name} className={comp.met ? "met" : "unmet"}>
              <span className="tick">{comp.met ? "✓" : "✗"}</span>
              <span className="comp-name">{comp.name}</span>
              {comp.met && (
                <>
                  <button
                    className="time"
                    onClick={() => onSeek(comp.start, comp.turn)}
                  >
                    {fmtTime(comp.start)}
                  </button>
                  <span className="muted">“{comp.quote}”</span>
                </>
              )}
            </li>
          ))}
        </ul>
      )}

      {c.evidence?.length > 0 && (
        <div className="evidence">
          {c.evidence.map((e) => (
            <div key={e.turn} className="evidence-row">
              <button
                className="time"
                onClick={() => onSeek(e.start, e.turn)}
                title="Play from here"
              >
                ▶ {e.start_ts || fmtTime(e.start)}
              </button>
              <span>
                <Highlight text={e.text} quote={e.quote} />
              </span>
            </div>
          ))}
        </div>
      )}

      {!c.instructor_only && (
        <div className="explain">
          {c.justification && (
            <p>
              <span className="label">Why</span>
              {c.justification}
            </p>
          )}
          {c.feedback && (
            <p>
              <span className="label">Feedback</span>
              {c.feedback}
            </p>
          )}
          {c.evidence_gaps && (
            <p>
              <span className="label">Gaps</span>
              {c.evidence_gaps}
            </p>
          )}
          {c.rejected_claims?.length > 0 && (
            <p className="small muted">
              <span className="label">Rejected</span>
              {c.rejected_claims.map((r, i) => {
                const v =
                  r.value &&
                  typeof r.value === "object" &&
                  !Array.isArray(r.value)
                    ? `${r.value.name || ""} "${r.value.quote || ""}" (line ${r.value.turn})`
                    : `line(s) ${Array.isArray(r.value) ? r.value.join(", ") : r.value}`;
                return (
                  <span key={i}>
                    {i > 0 ? "; " : ""}
                    {v}: {r.reason}
                  </span>
                );
              })}
            </p>
          )}
          {c.confidence_reasons?.length > 0 && c.confidence !== "high" && (
            <p className="small muted">
              <span className="label">Confidence</span>
              {c.confidence_reasons.join("; ")}
            </p>
          )}
        </div>
      )}

      <div className="decision">
        <div>
          <div className="label">Instructor score</div>
          <ScorePicker
            max={c.max_points}
            value={decision.final_points}
            disabled={readOnly}
            onChange={(v) => setDecision({ ...decision, final_points: v })}
          />
        </div>
        {changed && !readOnly && (
          <button
            className="link small"
            onClick={() => setDecision({ ...decision, final_points: ai })}
          >
            Reset to AI ({ai})
          </button>
        )}
        <input
          className="input comment"
          placeholder="Comment (optional)"
          value={decision.comment}
          disabled={readOnly}
          onChange={(e) =>
            setDecision({ ...decision, comment: e.target.value })
          }
        />
      </div>
    </div>
  );
}

// Results written by the original rule-based scoring.py (results_version 1.x) have no "run"
// section, use "scored_at", and list evidence as {turn_ids, quote, start}. Convert them so the
// page can show them, and mark them so the instructor knows they are not LLM-grader results.
function normalizeGrade(g) {
  if (!g || !Array.isArray(g.criteria)) return null;
  const legacy = !g.run || String(g.results_version || "").startsWith("1.");
  const criteria = g.criteria.map((c) => ({
    ...c,
    max_points: c.max_points ?? c.max_score ?? 0,
    evidence: (c.evidence || []).map((e) => {
      const turn =
        e.turn ?? (Array.isArray(e.turn_ids) ? e.turn_ids[0] : undefined);
      return {
        ...e,
        turn,
        start_ts: e.start_ts ?? fmtTime(e.start),
        text: e.text ?? e.quote ?? "",
        quote: e.quote ?? null,
      };
    }),
  }));
  return {
    ...g,
    legacy,
    criteria,
    graded_at: g.graded_at || g.scored_at || null,
    run: g.run || {
      model: "rule-based scorer",
      prompt_version: g.results_version || "1.0",
    },
    totals: g.totals || { suggested: 0, max_ai_scorable: 0 },
    warnings: g.warnings || [],
  };
}

export default function Review() {
  const { id } = useParams();
  const [rec, setRec] = useState(null);
  const [grade, setGrade] = useState(undefined);
  const [transcript, setTranscript] = useState(undefined);
  const [rubric, setRubric] = useState(null);
  const [saved, setSaved] = useState(null);
  const [decisions, setDecisions] = useState({});
  const [penalty, setPenalty] = useState(0);
  const [overall, setOverall] = useState("");
  const [reviewer, setReviewer] = useState(readReviewer());
  const [filter, setFilter] = useState("all");
  const [activeTurn, setActiveTurn] = useState(null);
  const [msg, setMsg] = useState(null);
  const [saving, setSaving] = useState(false);
  const [editingFinal, setEditingFinal] = useState(false);
  const audio = useRef(null);

  useEffect(() => {
    api
      .video(id)
      .then(setRec)
      .catch((e) => setMsg({ ok: false, text: e.message }));
    api.rubric().then(setRubric);
    api
      .grade(id)
      .then((g) => setGrade(normalizeGrade(g)))
      .catch(() => setGrade(null));
    api
      .transcript(id)
      .then(setTranscript)
      .catch(() => setTranscript(null));
    api
      .review(id)
      .then(setSaved)
      .catch(() => setSaved(null));
  }, [id]);

  // Rows to show: AI results if graded, otherwise the bare rubric.
  const criteria = useMemo(() => {
    if (grade) return grade.criteria;
    if (!rubric) return [];
    return rubric.criteria.map((c) => ({
      criterion_id: c.criterion_id,
      name: c.name,
      description: c.description,
      max_points: c.max_score,
      instructor_only: rubric.instructor_only.includes(c.criterion_id),
      suggested_points: null,
      evidence: [],
    }));
  }, [grade, rubric]);

  // Start from the saved review if there is one, else from the AI suggestions.
  useEffect(() => {
    if (!criteria.length || saved === undefined) return;
    const fromSaved = {};
    (saved?.criteria || []).forEach((d) => {
      fromSaved[d.criterion_id] = d;
    });
    const init = {};
    criteria.forEach((c) => {
      const s = fromSaved[c.criterion_id];
      init[c.criterion_id] = {
        final_points: s ? s.final_points : (c.suggested_points ?? null),
        comment: s ? s.comment || "" : "",
      };
    });
    setDecisions(init);
    if (saved) {
      setPenalty(saved.penalty_points || 0);
      setOverall(saved.overall_comment || "");
    }
  }, [criteria, saved]);

  const isFinal = saved?.status === "final";
  const readOnly = isFinal && !editingFinal;

  const seek = (sec, turn) => {
    setActiveTurn(turn);
    const el = document.getElementById(`turn-${turn}`);
    if (el) el.scrollIntoView({ block: "center", behavior: "smooth" });
    if (audio.current && sec !== null && sec !== undefined) {
      audio.current.currentTime = sec;
      audio.current.play().catch(() => {});
    }
  };

  const visible = criteria.filter((c) => {
    const d = decisions[c.criterion_id];
    if (filter === "review") return c.needs_review;
    if (filter === "awarded") return (c.suggested_points || 0) > 0;
    if (filter === "notobserved") return c.points_basis === "not-observed";
    if (filter === "changed")
      return (
        d &&
        c.suggested_points !== null &&
        c.suggested_points !== undefined &&
        d.final_points !== c.suggested_points
      );
    return true;
  });

  const checklist = Object.values(decisions).reduce(
    (n, d) => n + (d.final_points ?? 0),
    0,
  );
  const missing = criteria.filter(
    (c) =>
      decisions[c.criterion_id]?.final_points === null ||
      decisions[c.criterion_id]?.final_points === undefined,
  );
  const maxTotal = criteria.reduce((n, c) => n + c.max_points, 0);

  const save = async (status) => {
    if (!reviewer.trim()) {
      setMsg({ ok: false, text: "Enter your name as the reviewer first." });
      return;
    }
    if (status === "final") {
      if (missing.length) {
        setMsg({
          ok: false,
          text: `Choose a score for ${missing.map((c) => `${c.criterion_id} (${c.name})`).join(", ")} in the bar below. The AI does not score ${missing.length === 1 ? "it" : "them"}.`,
        });
        return;
      }
      const summary = grade
        ? `\n\n${acceptedCount} AI score(s) accepted as suggested, ${changedCount} changed by you.`
        : "";
      if (
        !window.confirm(
          `Publish the final grade for ${id}: ${checklist - (Number(penalty) || 0)} / ${maxTotal}?${summary}`,
        )
      )
        return;
    }
    setSaving(true);
    setMsg(null);
    try {
      const body = {
        reviewer: reviewer.trim(),
        status,
        penalty_points: Number(penalty) || 0,
        overall_comment: overall,
        criteria: criteria
          .filter(
            (c) =>
              decisions[c.criterion_id]?.final_points !== null &&
              decisions[c.criterion_id]?.final_points !== undefined,
          )
          .map((c) => ({
            criterion_id: c.criterion_id,
            ...decisions[c.criterion_id],
          })),
      };
      const r = await api.saveReview(id, body);
      setSaved(r);
      setEditingFinal(false);
      setMsg({
        ok: true,
        text:
          status === "final"
            ? `Final grade published (version ${r.version}).`
            : `Draft saved (version ${r.version}).`,
      });
    } catch (e) {
      setMsg({ ok: false, text: e.message });
    } finally {
      setSaving(false);
    }
  };

  const instructorOnly = criteria.filter((c) => c.instructor_only);
  const changedCount = criteria.filter((c) => {
    const d = decisions[c.criterion_id];
    return (
      d &&
      c.suggested_points !== null &&
      c.suggested_points !== undefined &&
      d.final_points !== c.suggested_points
    );
  }).length;
  const acceptedCount = criteria.filter((c) => {
    const d = decisions[c.criterion_id];
    return (
      d &&
      c.suggested_points !== null &&
      c.suggested_points !== undefined &&
      d.final_points === c.suggested_points
    );
  }).length;

  const counts = {
    review: criteria.filter((c) => c.needs_review).length,
    notobserved: criteria.filter((c) => c.points_basis === "not-observed")
      .length,
  };

  return (
    <div className="page review-page">
      <div className="page-head">
        <div>
          <Link to="/" className="link small">
            ← Recordings
          </Link>
          <h1 className="mono">{id}</h1>
          <p className="muted">
            {rec ? `Status: ${rec.status}` : ""}
            {grade &&
              grade.graded_at &&
              ` · Graded ${new Date(grade.graded_at).toLocaleString()}`}
            {grade &&
              ` · ${grade.run.model}${grade.run.prompt_version ? ` (prompt ${grade.run.prompt_version})` : ""}`}
          </p>
        </div>
        <div className="totals">
          <div className="total-box">
            <div className="kpi-label">AI suggestion</div>
            <div className="kpi-val">
              {grade ? grade.totals.suggested : "–"}
              <span className="of">
                {" "}
                / {grade ? grade.totals.max_ai_scorable : "–"}
              </span>
            </div>
          </div>
          <div className="total-box strong-box">
            <div className="kpi-label">Instructor total</div>
            <div className="kpi-val">
              {checklist - (Number(penalty) || 0)}
              <span className="of"> / {maxTotal}</span>
            </div>
          </div>
        </div>
      </div>

      {grade === null && (
        <div className="notice warn">
          This recording has not been AI-graded yet. You can still grade it
          manually, or process it from the Recordings page.
        </div>
      )}
      {grade?.legacy && (
        <div className="notice warn">
          This AI result was made by the old rule-based scorer (scoring.py), not
          the LLM grader, so it has no confidence or feedback. To get the LLM
          grader's result: on the Recordings page choose
          <strong> Re-run from Grade</strong> and press Process.
        </div>
      )}
      {grade?.warnings?.length > 0 && (
        <div className="notice warn">
          {grade.warnings.map((w) => (
            <div key={w}>{w}</div>
          ))}
        </div>
      )}
      {grade && !isFinal && (
        <div className="notice info">
          All AI-suggested scores are already filled in. Change only the ones
          you disagree with, then press
          <strong> Publish final grade</strong> in the bar at the bottom.
        </div>
      )}
      {isFinal && (
        <div className="notice ok">
          Final grade saved by {saved.reviewer} on{" "}
          {new Date(saved.saved_at).toLocaleString()} (version {saved.version}).
          {!editingFinal && (
            <button className="link" onClick={() => setEditingFinal(true)}>
              {" "}
              Edit and publish a new version
            </button>
          )}
        </div>
      )}

      <div className="review-grid">
        <section>
          <div className="filters">
            {FILTERS.map(([k, l]) => (
              <button
                key={k}
                className={`chip ${filter === k ? "on" : ""}`}
                onClick={() => setFilter(k)}
              >
                {l}
                {counts[k] !== undefined ? ` (${counts[k]})` : ""}
              </button>
            ))}
          </div>
          {visible.map((c) => (
            <CriterionCard
              key={c.criterion_id}
              c={c}
              decision={
                decisions[c.criterion_id] || { final_points: null, comment: "" }
              }
              setDecision={(d) => {
                setDecisions({ ...decisions, [c.criterion_id]: d });
                setMsg(null);
              }}
              onSeek={seek}
              readOnly={readOnly}
            />
          ))}
          {visible.length === 0 && (
            <div className="empty">No criteria match this filter.</div>
          )}

          <div className="card finalize">
            <div className="label">Optional</div>
            <div className="row">
              <label className="field narrow">
                <span className="label">Penalty points</span>
                <input
                  className="input"
                  type="number"
                  min="0"
                  value={penalty}
                  disabled={readOnly}
                  onChange={(e) =>
                    setPenalty(Math.max(0, Number(e.target.value)))
                  }
                />
              </label>
              <label className="field">
                <span className="label">Overall comment</span>
                <textarea
                  className="input"
                  rows="2"
                  value={overall}
                  disabled={readOnly}
                  onChange={(e) => setOverall(e.target.value)}
                />
              </label>
            </div>
          </div>
        </section>

        <aside className="side">
          <div className="card sticky">
            <div className="side-head">
              <strong>Recording</strong>
              {transcript?.role_confident === false && (
                <span className="badge warn" title={transcript.role_source}>
                  Roles guessed
                </span>
              )}
            </div>
            {rec?.stages?.transcribe ? (
              <audio
                ref={audio}
                controls
                preload="metadata"
                src={api.audioUrl(id)}
                className="audio"
              />
            ) : (
              <p className="muted small">Audio appears after transcription.</p>
            )}
            <div className="transcript">
              {transcript === undefined && (
                <p className="muted">Loading transcript…</p>
              )}
              {transcript === null && (
                <p className="muted">No transcript yet.</p>
              )}
              {transcript?.turns.map((t) => (
                <div
                  key={t.turn}
                  id={`turn-${t.turn}`}
                  className={`turn ${t.role || ""} ${activeTurn === t.turn ? "active" : ""}`}
                  onClick={() => seek(t.start, t.turn)}
                >
                  <div className="turn-meta">
                    <span className="mono">[{t.turn}]</span>{" "}
                    {t.role ? t.role.toUpperCase() : t.speaker || ""} ·{" "}
                    {fmtTime(t.start)}
                  </div>
                  <div>{t.text}</div>
                </div>
              ))}
            </div>
          </div>
        </aside>
      </div>

      <div className="action-bar">
        <div className="bar-info">
          <div className="bar-total">
            Final <strong>{checklist - (Number(penalty) || 0)}</strong> /{" "}
            {maxTotal}
          </div>
          {grade && (
            <div className="small muted">
              {acceptedCount} accepted as suggested ·{" "}
              <span className={changedCount ? "accent-text" : ""}>
                {changedCount} changed
              </span>
            </div>
          )}
        </div>
        {instructorOnly.map((c) => (
          <div key={c.criterion_id} className="bar-field" title={c.description}>
            <span className="label">
              {c.criterion_id} {c.name.replace(" assessment", "")}
            </span>
            <ScorePicker
              max={c.max_points}
              value={decisions[c.criterion_id]?.final_points ?? null}
              disabled={readOnly}
              onChange={(v) => {
                setDecisions({
                  ...decisions,
                  [c.criterion_id]: {
                    ...(decisions[c.criterion_id] || { comment: "" }),
                    final_points: v,
                  },
                });
                setMsg(null);
              }}
            />
          </div>
        ))}
        <label className="bar-field">
          <span className="label">Reviewer</span>
          <input
            className="input"
            value={reviewer}
            disabled={readOnly}
            placeholder="Your name"
            onChange={(e) => {
              setReviewer(e.target.value);
              writeReviewer(e.target.value);
            }}
          />
        </label>
        <div className="bar-actions">
          {!isFinal && (
            <button
              className="btn secondary"
              disabled={saving}
              onClick={() => save("draft")}
            >
              Save draft
            </button>
          )}
          <button
            className="btn"
            disabled={saving || readOnly}
            onClick={() => save("final")}
          >
            {isFinal ? "Publish new version" : "Publish final grade"}
          </button>
        </div>
        {msg && (
          <div className={`notice bar-msg ${msg.ok ? "ok" : "bad"}`}>
            {msg.text}
          </div>
        )}
      </div>
    </div>
  );
}
