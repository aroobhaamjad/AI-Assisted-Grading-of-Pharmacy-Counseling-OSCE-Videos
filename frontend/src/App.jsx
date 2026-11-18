import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { api } from "./api.js";
import Recordings from "./pages/Recordings.jsx";
import Review from "./pages/Review.jsx";
import Evaluation from "./pages/Evaluation.jsx";

function HealthDot() {
  const [h, setH] = useState(null);
  useEffect(() => {
    const load = () => api.health().then(setH).catch(() => setH({ api: "down", ollama: false }));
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

export default function App() {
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
          <NavLink to="/" end>Recordings</NavLink>
          <NavLink to="/evaluation">Evaluation</NavLink>
        </nav>
        <HealthDot />
      </header>
      <main>
        <Routes>
          <Route path="/" element={<Recordings />} />
          <Route path="/recordings/:id" element={<Review />} />
          <Route path="/evaluation" element={<Evaluation />} />
          <Route path="*" element={<p className="muted">Page not found.</p>} />
        </Routes>
      </main>
      <footer className="footer">
        AI suggestions are decision support only. The instructor makes the final grade.
      </footer>
    </div>
  );
}
