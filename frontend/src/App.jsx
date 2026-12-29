import { Component, useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { api } from "./api.js";
import Recordings from "./pages/Recordings.jsx";
import Review from "./pages/Review.jsx";
import Evaluation from "./pages/Evaluation.jsx";
import Sessions from "./pages/Sessions.jsx";

function HealthDot() {
  const [h, setH] = useState(null);
  useEffect(() => {
    const load = () =>
      api
        .health()
        .then(setH)
        .catch(() => setH({ api: "down", ollama: false }));
    load();
    const t = setInterval(load, 15000);
    return () => clearInterval(t);
  }, []);
  if (!h) return null;
  const apiOk = h.api === "ok";
  return (
    <div className="health">
      <span className={`dot ${apiOk ? "ok" : "bad"}`} /> API
      <span className={`dot ${h.ollama ? "ok" : "bad"}`} /> Ollama
    </div>
  );
}

// If a page crashes while drawing, show what went wrong instead of a blank screen.
class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }
  static getDerivedStateFromError(error) {
    return { error };
  }
  componentDidCatch(error, info) {
    console.error(error, info);
  }
  render() {
    if (this.state.error) {
      return (
        <div className="page">
          <div className="notice bad">
            <strong>This page could not be displayed.</strong>
            <div className="mono small" style={{ marginTop: 6 }}>
              {String(this.state.error)}
            </div>
            <div className="small" style={{ marginTop: 6 }}>
              Go back to <a href="/">Recordings</a>. If it keeps happening, the
              data file for this recording may be in an unexpected format;
              re-running its last stage usually fixes it.
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export default function App() {
  const location = useLocation();
  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <span className="logo">Rx</span>
          <div>
            <div className="brand-title">OSCE Review</div>
            <div className="brand-sub">AI-assisted counseling assessment</div>
          </div>
        </div>
        <nav>
          <NavLink to="/" end>
            Recordings
          </NavLink>
          <NavLink to="/sessions">Saved sessions</NavLink>
          <NavLink to="/evaluation">Evaluation</NavLink>
        </nav>
        <HealthDot />
      </header>
      <main>
        <ErrorBoundary key={location.pathname}>
          <Routes>
            <Route path="/" element={<Recordings />} />
            <Route path="/recordings/:id" element={<Review />} />
            <Route path="/sessions" element={<Sessions />} />
            <Route path="/evaluation" element={<Evaluation />} />
            <Route
              path="*"
              element={<p className="muted">Page not found.</p>}
            />
          </Routes>
        </ErrorBoundary>
      </main>
      <footer className="footer">
        AI suggestions are decision support only. The instructor makes the final
        grade.
      </footer>
    </div>
  );
}
