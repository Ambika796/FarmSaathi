"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";

function getBackendBaseUrl() {
  const configured = process.env.NEXT_PUBLIC_BACKEND_URL?.trim();
  if (configured) return configured.replace(/\/+$/, "");
  if (typeof window !== "undefined" && window.location) {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  return "http://127.0.0.1:8000";
}

type AnalyticsData = {
  total_sessions: number;
  total_conversations: number;
  total_messages: number;
  total_user_queries: number;
  languages: Record<string, number>;
  feedback_counts: Record<string, number>;
  satisfaction_rate_percent: number;
};

type UnansweredQuery = {
  message_id: number;
  conversation_id: string;
  query: string;
  language: string;
  intent: string;
  created_at: string;
};

type FeedbackItem = {
  feedback_id: string;
  session_id: string;
  conversation_id: string;
  message_id: string;
  rating: string;
  comment?: string;
  created_at: string;
};

type KnowledgeEntry = {
  topic: string;
  language: string;
  text: string;
  source: string;
  source_url?: string;
  crop?: string;
};

export default function AdminPage() {
  const [adminKey, setAdminKey] = useState("");
  const [inputKey, setInputKey] = useState("");
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [loading, setLoading] = useState(false);

  const [analytics, setAnalytics] = useState<AnalyticsData | null>(null);
  const [satisfactionRate, setSatisfactionRate] = useState<number>(0);
  const [unanswered, setUnanswered] = useState<UnansweredQuery[]>([]);
  const [feedbackItems, setFeedbackItems] = useState<FeedbackItem[]>([]);
  const [knowledgeList, setKnowledgeList] = useState<KnowledgeEntry[]>([]);

  // Add knowledge entry state
  const [newTopic, setNewTopic] = useState("irrigation");
  const [newLang, setNewLang] = useState("English");
  const [newText, setNewText] = useState("");
  const [newSource, setNewSource] = useState("Agricultural Extension Service");
  const [newCrop, setNewCrop] = useState("");
  const [kbStatus, setKbStatus] = useState("");

  const loadDashboardData = useCallback(async (key: string) => {
    setLoading(true);
    setErrorMsg("");
    const backendUrl = getBackendBaseUrl();
    const headers = { "X-Admin-Key": key };

    try {
      const [analyticsRes, unansweredRes, satisfactionRes, knowledgeRes] = await Promise.all([
        fetch(`${backendUrl}/api/admin/analytics`, { headers }),
        fetch(`${backendUrl}/api/admin/unanswered`, { headers }),
        fetch(`${backendUrl}/api/admin/satisfaction`, { headers }),
        fetch(`${backendUrl}/api/admin/knowledge`, { headers }),
      ]);

      if (!analyticsRes.ok) {
        if (analyticsRes.status === 401) {
          throw new Error("Invalid admin key. Access denied.");
        }
        throw new Error(`Admin service error (status ${analyticsRes.status})`);
      }

      const analyticsData = await analyticsRes.json();
      const unansweredData = await unansweredRes.json();
      const satisfactionData = await satisfactionRes.json();
      const knowledgeData = await knowledgeRes.json();

      setAnalytics(analyticsData);
      setSatisfactionRate(satisfactionData.satisfaction_percent ?? 0);
      setUnanswered(unansweredData.queries || []);
      setFeedbackItems(satisfactionData.items || []);
      setKnowledgeList(knowledgeData.entries || []);
      setAdminKey(key);
      setIsAuthenticated(true);
      try {
        sessionStorage.setItem("farmsaathi-admin-key", key);
      } catch {
        // Ignore
      }
    } catch (err: unknown) {
      setIsAuthenticated(false);
      setErrorMsg(err instanceof Error ? err.message : "Failed to load dashboard data.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    try {
      const saved = sessionStorage.getItem("farmsaathi-admin-key");
      if (saved) {
        queueMicrotask(() => {
          if (active) {
            loadDashboardData(saved);
          }
        });
      }
    } catch {
      // Ignore session storage error
    }
    return () => {
      active = false;
    };
  }, [loadDashboardData]);

  const handleLogin = (e: React.FormEvent) => {
    e.preventDefault();
    if (!inputKey.trim()) return;
    setAdminKey(inputKey.trim());
    loadDashboardData(inputKey.trim());
  };

  const handleLogout = () => {
    setIsAuthenticated(false);
    setAdminKey("");
    setInputKey("");
    try {
      sessionStorage.removeItem("farmsaathi-admin-key");
    } catch {
      // Ignore
    }
  };

  const handleAddKnowledge = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newText.trim()) return;
    setKbStatus("Saving knowledge record...");

    try {
      const backendUrl = getBackendBaseUrl();
      const res = await fetch(`${backendUrl}/api/admin/knowledge`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Admin-Key": adminKey,
        },
        body: JSON.stringify({
          topic: newTopic,
          language: newLang,
          text: newText,
          source: newSource,
          crop: newCrop || null,
        }),
      });

      if (res.ok) {
        setKbStatus("✓ New knowledge guidance added successfully!");
        setNewText("");
        setNewCrop("");
        // Reload knowledge list
        const refreshed = await fetch(`${backendUrl}/api/admin/knowledge`, {
          headers: { "X-Admin-Key": adminKey },
        });
        if (refreshed.ok) {
          const kData = await refreshed.json();
          setKnowledgeList(kData.entries || []);
        }
      } else {
        setKbStatus("Failed to add knowledge record.");
      }
    } catch (err) {
      console.error("Add knowledge error:", err);
      setKbStatus("Network error adding knowledge entry.");
    }
  };

  if (!isAuthenticated) {
    return (
      <main className="admin-container">
        <div className="admin-auth-card">
          <div className="admin-brand">
            🌾 <strong>FarmSaathi</strong> <span className="admin-tag">Admin Panel</span>
          </div>
          <h2>Administrator Sign In</h2>
          <p className="admin-subtitle">Enter your secret administrator key to access the dashboard.</p>

          <form onSubmit={handleLogin} className="admin-login-form">
            <input
              type="password"
              value={inputKey}
              onChange={(e) => setInputKey(e.target.value)}
              placeholder="Admin Secret Key"
              required
              aria-label="Admin Key"
            />
            {errorMsg && <p className="admin-error" role="alert">{errorMsg}</p>}
            <button type="submit" disabled={loading} className="admin-submit-btn">
              {loading ? "Authenticating..." : "Unlock Dashboard"}
            </button>
          </form>

          <div className="admin-auth-footer">
            <Link href="/" className="back-link">
              ← Return to FarmSaathi Assistant
            </Link>
          </div>
        </div>
      </main>
    );
  }

  return (
    <main className="admin-container">
      <header className="admin-header">
        <div className="admin-brand">
          🌾 <strong>FarmSaathi</strong> <span className="admin-tag">Operations Console</span>
        </div>
        <div className="admin-actions">
          <Link href="/" className="back-link-top">
            ← Chat Interface
          </Link>
          <button type="button" onClick={handleLogout} className="logout-btn">
            Sign Out
          </button>
        </div>
      </header>

      {analytics && (
        <section className="admin-grid-top">
          <div className="stat-card">
            <span className="stat-label">Total Farmer Queries</span>
            <strong className="stat-val">{analytics.total_user_queries}</strong>
            <small>Across all conversations</small>
          </div>

          <div className="stat-card">
            <span className="stat-label">Active Sessions</span>
            <strong className="stat-val">{analytics.total_sessions}</strong>
            <small>Isolated farmer sessions</small>
          </div>

          <div className="stat-card">
            <span className="stat-label">Satisfaction Rate</span>
<strong className="stat-val stat-green">{satisfactionRate}%</strong>            <small>Based on farmer thumbs-up/down</small>
          </div>

          <div className="stat-card">
            <span className="stat-label">Unanswered / General</span>
            <strong className="stat-val stat-amber">{unanswered.length}</strong>
            <small>Pending agricultural review</small>
          </div>
        </section>
      )}

      <div className="admin-two-col">
        {/* Languages & Satisfaction */}
        <section className="admin-card">
          <h3>🌐 Language Usage Breakdown</h3>
          <div className="lang-list">
            {analytics && Object.entries(analytics.languages).map(([lang, count]) => (
              <div key={lang} className="lang-row">
                <span>{lang}</span>
                <strong>{count} queries</strong>
              </div>
            ))}
          </div>

          <h3 className="section-subheading">⭐ Recent Farmer Feedback</h3>
          <div className="feedback-scroll-list">
            {feedbackItems.length === 0 ? (
              <p className="empty-text">No feedback received yet.</p>
            ) : (
              feedbackItems.slice(0, 10).map((fb) => (
                <div key={fb.feedback_id} className="admin-fb-item">
                  <div className="fb-meta">
                    <span className={`fb-badge ${fb.rating === "helpful" ? "up" : "down"}`}>
                      {fb.rating === "helpful" ? "👍 Helpful" : "👎 Not Helpful"}
                    </span>
                    <small>{fb.created_at?.slice(0, 16).replace("T", " ")}</small>
                  </div>
                  {fb.comment && <p className="fb-comment">&ldquo;{fb.comment}&rdquo;</p>}
                </div>
              ))
            )}
          </div>
        </section>

        {/* Unanswered Queries */}
        <section className="admin-card">
          <h3>❓ Unanswered & Review Queries ({unanswered.length})</h3>
          <div className="queries-scroll-list">
            {unanswered.length === 0 ? (
              <p className="empty-text">All queries classified successfully!</p>
            ) : (
              unanswered.slice(0, 15).map((q) => (
                <div key={q.message_id} className="admin-query-item">
                  <p className="query-text">&ldquo;{q.query}&rdquo;</p>
                  <div className="query-meta">
                    <span>Language: {q.language}</span>
                    <span>Intent: {q.intent}</span>
                    <span>ID #{q.message_id}</span>
                  </div>
                </div>
              ))
            )}
          </div>
        </section>
      </div>

      {/* Knowledge Base Management */}
      <section className="admin-card kb-section">
        <h3>📚 Knowledge Base Management ({knowledgeList.length} Entries)</h3>
        <p className="card-sub">Add or review curated agricultural advisory rules.</p>

        <form onSubmit={handleAddKnowledge} className="add-kb-form">
          <div className="form-row">
            <label>
              Topic:
              <select value={newTopic} onChange={(e) => setNewTopic(e.target.value)}>
                <option value="irrigation">Irrigation</option>
                <option value="crop_health">Crop Health</option>
                <option value="soil_health">Soil Health</option>
                <option value="fertilizer">Fertilizer</option>
                <option value="pest_management">Pest Management</option>
              </select>
            </label>

            <label>
              Language:
              <select value={newLang} onChange={(e) => setNewLang(e.target.value)}>
                <option value="English">English</option>
                <option value="Hindi">Hindi</option>
                <option value="Kannada">Kannada</option>
                <option value="Marathi">Marathi</option>
              </select>
            </label>

            <label>
              Crop (optional):
              <input
                type="text"
                placeholder="e.g. tomato, cotton"
                value={newCrop}
                onChange={(e) => setNewCrop(e.target.value)}
              />
            </label>
          </div>

          <label>
            Guidance Text:
            <textarea
              rows={3}
              placeholder="Recommended agricultural practice or guidance..."
              value={newText}
              onChange={(e) => setNewText(e.target.value)}
              required
            />
          </label>

          <div className="form-submit-row">
            <input
              type="text"
              placeholder="Source name"
              value={newSource}
              onChange={(e) => setNewSource(e.target.value)}
            />
            <button type="submit" className="add-kb-btn">
              + Add Guidance Rule
            </button>
          </div>
          {kbStatus && <p className="kb-status">{kbStatus}</p>}
        </form>

        <div className="kb-table-wrapper">
          <table className="kb-table">
            <thead>
              <tr>
                <th>Topic</th>
                <th>Lang</th>
                <th>Crop</th>
                <th>Guidance</th>
                <th>Source</th>
              </tr>
            </thead>
            <tbody>
              {knowledgeList.slice(0, 15).map((entry, idx) => (
                <tr key={idx}>
                  <td><span className="topic-pill">{entry.topic}</span></td>
                  <td>{entry.language}</td>
                  <td>{entry.crop || "—"}</td>
                  <td className="text-cell">{entry.text}</td>
                  <td><small>{entry.source}</small></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </main>
  );
}
