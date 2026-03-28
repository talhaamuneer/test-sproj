import { useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import "../styling/Home.css";

export default function Home() {
  const navigate = useNavigate();
  const [bookmarkedReports, setBookmarkedReports] = useState<any[]>([]);
  const [isAdmin, setIsAdmin] = useState<boolean>(false);

  const apiBase = import.meta.env.VITE_API_BASE || "http://localhost:8000";

  // --- Logout ---
  const handleLogout = () => {
    localStorage.removeItem("token");
    alert("You have been logged out.");
    navigate("/");
  };

  // --- Fetch Bookmarked Reports ---
  const fetchBookmarkedReports = async () => {
    try {
      const token = localStorage.getItem("token");
      if (!token) {
        return;
      }

      const response = await fetch(`${apiBase}/api/v1/reports/bookmarked?limit=10`, {
        headers: {
          "Authorization": `Bearer ${token}`,
        },
      });

      if (response.ok) {
        const data = await response.json();
        setBookmarkedReports(data);
      }
    } catch (err) {
      console.error("Error fetching bookmarked reports:", err);
    }
  };

  // Check if user is admin
  const checkAdminStatus = () => {
    const token = localStorage.getItem("token");
    if (!token) {
      setIsAdmin(false);
      return;
    }

    try {
      const payload = JSON.parse(atob(token.split('.')[1]));
      setIsAdmin(payload.role === 'admin');
    } catch (error) {
      console.error("Error decoding token:", error);
      setIsAdmin(false);
    }
  };

  // Fetch bookmarked reports on component mount
  useEffect(() => {
    fetchBookmarkedReports();
    checkAdminStatus();
  }, []);

  return (
    <div className="home-container">
      <div className="home-content">
        {/* Account Settings and Logout Buttons - Top Right */}
        <div className="account-actions">
          <button onClick={() => navigate("/my-reports")}>My Reports</button>
          {isAdmin && (
            <>
              <button onClick={() => navigate("/system-logs")}>System Logs</button>
              <button onClick={() => navigate("/user-management")}>User Management</button>
            </>
          )}
          <button onClick={() => navigate("/account-settings")}>Account Settings</button>
          <button onClick={handleLogout} className="logout-button">Log Out</button>
        </div>

        <header>
          <h1>Dashboard</h1>
          <p>Welcome to your RAG Evaluator workspace</p>
        </header>

        {/* Bookmarked Reports Section */}
        {bookmarkedReports.length > 0 && (
          <section className="bookmarked-reports-section">
            <h2>📌 Pinned Reports</h2>
            <div className="bookmarked-reports-grid">
              {bookmarkedReports.map((report) => (
                <button
                  key={report.report_id}
                  className="bookmarked-report-card"
                  onClick={() => navigate("/my-reports")}
                  type="button"
                  aria-label={`View report: ${report.report_name}`}
                >
                  <div className="report-card-title">{report.report_name}</div>
                  <div className="report-card-metrics-compact">
                    <span className="metric-badge faithful">
                      ✓ {(report.faithfulness_rate * 100).toFixed(0)}%
                    </span>
                    <span className="metric-badge hallucinated">
                      ✗ {(report.hallucination_rate * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="report-card-date">
                    {new Date(report.created_at).toLocaleDateString()}
                  </div>
                </button>
              ))}
            </div>
          </section>
        )}

        {/* Evaluation Type Selection */}
        <section className="evaluation-selection">
          <h2>Choose Evaluation Type</h2>
          <p className="evaluation-description">
            Select the type of RAG evaluation you want to perform
          </p>

          <div className="evaluation-buttons-grid">
            <div className="evaluation-card">
              <h3>Retrieval Evaluation</h3>
              <p>
                Evaluate the quality and accuracy of your RAG system's retrieval component.
                Uses query expansion and pseudo-ground truth to calculate Recall@K and Precision@K metrics.
              </p>
              <button 
                className="evaluation-card-button retrieval"
                onClick={() => navigate("/retrieval-evaluation")}
              >
                Start Retrieval Evaluation
              </button>
            </div>

            <div className="evaluation-card">
              <h3>Generation Evaluation</h3>
              <p>
                Evaluate the quality of generated responses. Analyzes faithfulness, hallucinations, 
                and measures precision, recall, and F1 scores of LLM outputs.
              </p>
              <button 
                className="evaluation-card-button generation"
                onClick={() => navigate("/generation-evaluation")}
              >
                Start Generation Evaluation
              </button>
            </div>

            <div className="evaluation-card">
              <h3>Test Evaluation</h3>
              <p>
                Run an automated test evaluation against the BioRAGent browser-deployed RAG (Test stub).
                This will navigate to the Test Evaluation workspace where automated runs will be configured.
              </p>
              <button
                className="evaluation-card-button test"
                onClick={() => navigate("/test-evaluation")}
              >
                Start Test Evaluation
              </button>
            </div>
          </div>
        </section>

        {/* <footer>
          <p>&copy; 2025 RAG Pipeline Evaluator</p>
        </footer> */}
      </div>
    </div>
  );
}
