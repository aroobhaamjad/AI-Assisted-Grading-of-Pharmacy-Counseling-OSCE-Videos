import { useEffect, useState } from "react";
import { api, num, pct } from "../api.js";

function Metric({ label, value, hint }) {
  return (
    <div className="metric">
      <div className="metric-val">{value}</div>
      <div className="metric-label">{label}</div>
      {hint && <div className="small muted">{hint}</div>}
    </div>
  );
}

function PRF({ title, m }) {
  if (!m) return null;
  return (
    <tr>
      <td>{title}</td>
      <td className="right">{num(m.precision)}</td>
      <td className="right">{num(m.recall)}</td>
      <td className="right">{num(m.f1)}</td>
    </tr>
  );
}

function Section({ title, subtitle, children, action }) {
  return (
    <section className="card eval-section">
      <div className="section-head">
        <div>
          <h2>{title}</h2>
          {subtitle && <p className="muted small">{subtitle}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}

function Agreement({ data }) {
  const entries = Object.entries(data.systems || {});
  if (!entries.length) return <p className="muted">No recording has both instructor scores and AI results yet.</p>;
  return entries.map(([name, s]) => (
    <div key={name} className="subsection">
      <h3>{name === "llm_grader" ? "LLM grader (Stage 8)" : "Rule-based baseline"}</h3>
      <div className="metrics">
        <Metric label="Recordings" value={s.recordings.length} />
        <Metric label="Exact agreement" value={pct(s.pooled.exact_agreement)} hint={`${s.pooled.n_items} criterion scores`} />
        <Metric label="Cohen's kappa" value={num(s.pooled.kappa)} />
        <Metric label="ICC(2,1) totals" value={num(s.totals.icc_2_1)} hint={`mean |diff| ${num(s.totals.mean_abs_difference, 2)}`} />
      </div>
      <details>
        <summary>Per criterion</summary>
        <table className="table compact">
          <thead><tr><th>Criterion</th><th className="right">n</th><th className="right">Agreement</th><th className="right">Kappa</th><th className="right">Weighted κ</th><th className="right">AI mean</th><th className="right">Instructor mean</th></tr></thead>
          <tbody>
            {Object.entries(s.per_criterion).map(([cid, c]) => (
              <tr key={cid}>
                <td className="mono">{cid}</td><td className="right">{c.n}</td><td className="right">{pct(c.exact_agreement)}</td>
                <td className="right">{num(c.kappa)}</td><td className="right">{num(c.weighted_kappa_quadratic)}</td>
                <td className="right">{num(c.ai_mean, 2)}</td><td className="right">{num(c.instructor_mean, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  ));
}


const MS_COLUMNS = {
  embedding: [
    ["Recall@1", (c) => num(c.recall_at_k?.["1"])], ["Recall@3", (c) => num(c.recall_at_k?.["3"])],
    ["Recall@5", (c) => num(c.recall_at_k?.["5"])], ["Recall@10", (c) => num(c.recall_at_k?.["10"])],
    ["MRR", (c) => num(c.mrr)], ["s / recording", (c) => num(c.seconds_per_recording, 2)],
  ],
  llm: [
    ["Kappa", (c) => num(c.kappa)], ["Agreement", (c) => pct(c.exact_agreement)], ["ICC totals", (c) => num(c.icc_2_1)],
    ["Mean |diff|", (c) => num(c.mean_abs_difference, 2)], ["s / recording", (c) => num(c.seconds_per_recording, 0)],
    ["Verification issues", (c) => pct(c.verification_issue_rate)],
  ],
  whisper: [
    ["WER", (c) => pct(c.wer)], ["Strict WER", (c) => pct(c.wer_strict)], ["Medication recall", (c) => pct(c.medication_recall)],
    ["Dosage F1", (c) => pct(c.dosage_f1)], ["s / recording", (c) => num(c.seconds_per_recording, 0)],
    ["Real-time factor", (c) => num(c.real_time_factor, 2)],
  ],
};
const MS_TITLES = { embedding: "Embedding model (Stage 7)", llm: "Grading LLM (Stage 8)", whisper: "Whisper model size (Step 2)" };

function ModelSelection({ r }) {
  const cols = MS_COLUMNS[r.component] || [];
  const rows = [...r.candidates, ...(r.baseline ? [{ ...r.baseline, ok: true, baseline: true }] : [])];
  return (
    <div className="subsection">
      <h3>{MS_TITLES[r.component] || r.component}</h3>
      <p className="small muted">
        Split: {r.split} · {r.ids.length} recording{r.ids.length === 1 ? "" : "s"} · Rule: {r.selection_rule}
      </p>
      <div className="table-scroll">
        <table className="table compact">
          <thead>
            <tr><th>Model</th>{cols.map(([h]) => <th key={h} className="right">{h}</th>)}</tr>
          </thead>
          <tbody>
            {rows.map((c) => (
              <tr key={c.model} className={c.model === r.suggested ? "suggested" : ""}>
                <td className="mono">
                  {c.model}
                  {c.model === r.suggested && <span className="badge ok" style={{ marginLeft: 8 }}>suggested</span>}
                  {c.baseline && <span className="badge neutral" style={{ marginLeft: 8 }}>baseline</span>}
                </td>
                {c.ok
                  ? cols.map(([h, f]) => <td key={h} className="right">{f(c)}</td>)
                  : <td colSpan={cols.length} className="error-cell">failed: {c.error || "see console"}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="small muted">{r.metric_note}</p>
    </div>
  );
}

export default function Evaluation() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState(null);

  const load = () => api.evaluation().then(setData).catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  const recompute = async () => {
    setBusy(true);
    setMsg(null);
    try {
      await api.runAgreement("all");
      await load();
    } catch (e) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  if (error) return <div className="page"><div className="notice bad">{error}</div></div>;
  if (!data) return <div className="page"><p className="muted">Loading…</p></div>;

  const keys = Object.keys(data);
  const werFiles = keys.filter((k) => /^OSCE_\d+$/.test(k) && data[k].wer);
  const derFiles = keys.filter((k) => k.startsWith("diarization_"));
  const extraction = keys.filter((k) => k.startsWith("extraction_eval_"));
  const matching = keys.filter((k) => k.startsWith("matching_eval_"));
  const agreement = keys.filter((k) => k.startsWith("grading_agreement_"));
  const selection = keys.filter((k) => k.startsWith("model_selection_") && data[k].candidates);
  const summary = data.summary;

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Evaluation</h1>
          <p className="muted">Each stage measured against human reference data (files in data/evaluations).
            With only a few recordings, treat these numbers as preliminary.</p>
        </div>
      </div>

      <Section
        title="Agreement with instructor grades"
        subtitle="AI suggested scores vs. instructor scores from data/gold/instructor_scores.xlsx (C28 excluded)."
        action={<button className="btn" disabled={busy} onClick={recompute}>{busy ? "Computing…" : "Recompute"}</button>}
      >
        {msg && <div className="notice bad">{msg}</div>}
        {agreement.length === 0 && !msg && <p className="muted">Not computed yet. Add instructor_scores.xlsx and press Recompute.</p>}
        {agreement.map((k) => <div key={k}><p className="small muted">Split: {data[k].split} · {data[k].evaluated_at}</p><Agreement data={data[k]} /></div>)}
      </Section>

      <Section
        title="Model selection"
        subtitle="Candidate models compared on the dev recordings (python model_selection.py). The suggestion follows the stated rule; the final choice is documented by the team."
      >
        {selection.length === 0 && <p className="muted">No comparisons yet (python model_selection.py embeddings / llm / whisper).</p>}
        {selection.map((k) => <ModelSelection key={k} r={data[k]} />)}
      </Section>

      <Section title="Transcription (Step 2)" subtitle="Word error rate after normalization, and clinical entity accuracy.">
        {summary && (
          <div className="metrics">
            <Metric label="Corpus WER" value={pct(summary.wer?.wer)} hint={`${summary.recordings?.length} recordings`} />
            <Metric label="Strict WER" value={pct(summary.wer_strict?.wer)} />
            <Metric label="Medication F1" value={pct(summary.entities?.medications?.f1)} />
            <Metric label="Dosage F1" value={pct(summary.entities?.dosages?.f1)} />
          </div>
        )}
        {werFiles.length > 0 ? (
          <table className="table compact">
            <thead><tr><th>Recording</th><th className="right">WER</th><th className="right">Strict WER</th><th className="right">Medication recall</th><th className="right">Terms F1</th></tr></thead>
            <tbody>
              {werFiles.map((k) => (
                <tr key={k}>
                  <td className="mono">{k}</td><td className="right">{pct(data[k].wer.wer)}</td><td className="right">{pct(data[k].wer_strict?.wer)}</td>
                  <td className="right">{pct(data[k].entities?.medications?.recall)}</td><td className="right">{pct(data[k].entities?.terms?.f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <p className="muted">No transcription evaluations yet (python evaluation_transcription.py --all).</p>}
      </Section>

      <Section title="Speaker diarization (Step 3)" subtitle="Diarization error rate (lower is better).">
        {derFiles.length > 0 ? (
          <table className="table compact">
            <thead><tr><th>Recording</th><th className="right">DER</th><th className="right">Collar (s)</th></tr></thead>
            <tbody>{derFiles.map((k) => <tr key={k}><td className="mono">{data[k].id}</td><td className="right">{pct(data[k].der)}</td><td className="right">{data[k].collar}</td></tr>)}</tbody>
          </table>
        ) : <p className="muted">No saved DER results yet (python evaluate_diarization.py … --save).</p>}
      </Section>

      <Section title="Entity & behaviour extraction (Step 4)" subtitle="Precision / recall / F1 against human annotations.">
        {extraction.length === 0 && <p className="muted">Not computed yet (python evaluate_extraction.py).</p>}
        {extraction.map((k) => (
          <div key={k} className="subsection">
            <p className="small muted">Split: {k.replace("extraction_eval_", "")} · {data[k].n_transcripts} transcripts</p>
            <table className="table compact">
              <thead><tr><th>Layer</th><th className="right">Precision</th><th className="right">Recall</th><th className="right">F1</th></tr></thead>
              <tbody>
                <PRF title="Entities (strict)" m={data[k].entities?.strict?.micro} />
                <PRF title="Entities (relaxed)" m={data[k].entities?.relaxed?.micro} />
                <PRF title="Behaviours (criterion + turn)" m={data[k].behaviours?.micro} />
                <PRF title="Criterion presence" m={data[k].criteria_presence?.micro} />
              </tbody>
            </table>
          </div>
        ))}
      </Section>

      <Section title="Semantic matching (Step 7) & validated evidence (Step 8)" subtitle="Criterion → evidence links vs. human annotations.">
        {matching.length === 0 && <p className="muted">Not computed yet (python evaluate_matching.py).</p>}
        {matching.map((k) => (
          <div key={k} className="subsection">
            <p className="small muted">Split: {data[k].split}</p>
            <table className="table compact">
              <thead><tr><th>Layer</th><th className="right">Precision</th><th className="right">Recall</th><th className="right">F1</th></tr></thead>
              <tbody>
                <PRF title="Retrieved candidates" m={data[k].retrieved?.micro} />
                <PRF title="Validated by grader" m={data[k].validated?.micro} />
              </tbody>
            </table>
            {data[k].retrieved?.recall_at_k && (
              <p className="small">Recall@k: {Object.entries(data[k].retrieved.recall_at_k).map(([kk, v]) => `@${kk} ${num(v)}`).join(" · ")}</p>
            )}
          </div>
        ))}
      </Section>
    </div>
  );
}
