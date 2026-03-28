import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import "../styling/Home.css";

interface RetrievalMetrics {
  recall_at_k: number;
  precision_at_k: number;
  k: number;
  relevant_chunks_found: number;
  total_ground_truth_chunks: number;
  total_retrieved_chunks: number;
}

interface QueryVariation {
  original_query: string;
  variations: string[];
}

interface GroundTruthChunk {
  chunk_text: string;
  relevance_score: number;
  source_queries: string[];
  llm_verification: boolean;
  verification_justification?: string;
}

interface RetrievalEvaluationResult {
  status: string;
  metrics?: RetrievalMetrics;
  query_variations?: QueryVariation;
  ground_truth_collection?: GroundTruthChunk[];
  retrieved_chunks_analysis?: Array<{
    chunk_number: number;
    chunk_text: string;
    is_relevant: boolean;
    in_ground_truth: boolean;
    status: string;
  }>;
  processing_details?: {
    num_variations_generated: number;
    ground_truth_size: number;
    chunks_evaluated: number;
  };
  error?: string;
}

export default function RetrievalEvaluation() {
  const navigate = useNavigate();
  const [evaluationResult, setEvaluationResult] = useState<RetrievalEvaluationResult | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [k, setK] = useState<number>(10);

  const apiBase = import.meta.env.VITE_API_BASE || "http://localhost:8000";

  // --- Handle Retrieval Evaluation ---
  const handleEvaluation = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setIsLoading(true);
    setEvaluationResult(null);

    const formData = new FormData(event.currentTarget);
    const query = formData.get("query") as string;
    const context = formData.get("context") as string;

    try {
      if (!query.trim()) {
        alert("Please provide a query.");
        setIsLoading(false);
        return;
      }

      if (!context.trim()) {
        alert("Please provide retrieved context.");
        setIsLoading(false);
        return;
      }

      // Call retrieval evaluation API
      const token = localStorage.getItem("token");
      const response = await fetch(`${apiBase}/api/v1/retrieval/evaluate-retrieval`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": token ? `Bearer ${token}` : "",
        },
        body: JSON.stringify({
          query: query.trim(),
          context: context.trim(),
          k: k,
        }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || `HTTP error! status: ${response.status}`);
      }

      const result: RetrievalEvaluationResult = await response.json();
      setEvaluationResult(result);

    } catch (err) {
      console.error("Error during retrieval evaluation:", err);
      const errorMsg = err instanceof Error ? err.message : 'Unknown error occurred';
      alert(errorMsg);
      setEvaluationResult(null);
    } finally {
      setIsLoading(false);
    }
  };

  // --- Logout ---
  const handleLogout = () => {
    localStorage.removeItem("token");
    alert("You have been logged out.");
    navigate("/");
  };

  return (
    <div className="home-container">
      <div className="home-content">
        {/* Account Settings and Logout Buttons - Top Right */}
        <div className="account-actions">
          <button onClick={() => navigate("/my-reports")}>My Reports</button>
          <button onClick={() => navigate("/account-settings")}>Account Settings</button>
          <button onClick={handleLogout} className="logout-button">Log Out</button>
        </div>

        <header>
          <h1>Retrieval Evaluation</h1>
          <p>Evaluate the quality of your RAG system's retrieval component</p>
          <button onClick={() => navigate("/home")} className="back-button">← Back to Dashboard</button>
        </header>

        {/* Retrieval Evaluation Explanation */}
        <section className="evaluation-info">
          <h3>How It Works</h3>
          <ol>
            <li><strong>Query Expansion:</strong> Your query is expanded into 10-15 variations</li>
            <li><strong>Ground Truth Building:</strong> Retrieved chunks are verified for relevance using LLM-as-a-judge</li>
            <li><strong>Metrics Calculation:</strong> Recall@K and Precision@K are calculated</li>
          </ol>
          <div className="metrics-explanation">
            <p><strong>Recall@K:</strong> How much of the relevant information was retrieved (coverage)</p>
            <p><strong>Precision@K:</strong> How clean the results are (accuracy)</p>
          </div>
        </section>

        {/* Retrieval Evaluation Form */}
        <section>
          <h2>Enter Evaluation Details</h2>
          <form onSubmit={handleEvaluation}>
            <label>
              Original Query:
              {' '}
              <textarea
                placeholder="Enter your original query here..."
                name="query"
                rows={2}
                required
                disabled={isLoading}
              />
            </label>

            <label>
              Retrieved Context:
              {' '}
              <textarea
                placeholder="Enter the retrieved chunks here, one per line..."
                name="context"
                rows={10}
                required
                disabled={isLoading}
              />
              <small className="context-hint">
                <strong>Enter each retrieved chunk on a separate line.</strong> The system will automatically split them for evaluation.
              </small>
            </label>

            <label>
              Top-K Value:
              {' '}
              <input
                type="number"
                value={k}
                onChange={(e) => setK(parseInt(e.target.value))}
                min="1"
                max="100"
                disabled={isLoading}
                className="k-input"
              />
              <small className="context-hint">
                Number of top chunks to evaluate (typically 5-10)
              </small>
            </label>

            <button type="submit" disabled={isLoading}>
              {isLoading ? "Evaluating..." : "Evaluate Retrieval Quality"}
            </button>
          </form>

          {/* --- Evaluation Results --- */}
          {evaluationResult?.status === "success" && evaluationResult.metrics && (
            <div className="evaluation-results">
              <h3>Retrieval Evaluation Results</h3>
              
              {/* Main Metrics */}
              <div className="retrieval-metrics">
                <h4>Retrieval Metrics</h4>
                <div className="metrics-grid">
                  <div className="metric large">
                    <span className="metric-label">Recall@{evaluationResult.metrics.k}:</span>
                    <span className="metric-value recall">
                      {(evaluationResult.metrics.recall_at_k * 100).toFixed(1)}%
                    </span>
                    <small>{evaluationResult.metrics.relevant_chunks_found} / {evaluationResult.metrics.total_ground_truth_chunks} relevant chunks found</small>
                  </div>
                  <div className="metric large">
                    <span className="metric-label">Precision@{evaluationResult.metrics.k}:</span>
                    <span className="metric-value precision">
                      {(evaluationResult.metrics.precision_at_k * 100).toFixed(1)}%
                    </span>
                    <small>{evaluationResult.metrics.relevant_chunks_found} / {evaluationResult.metrics.total_retrieved_chunks} retrieved are relevant</small>
                  </div>
                </div>
              </div>

              {/* Query Variations */}
              {evaluationResult.query_variations && (
                <details className="detailed-results">
                  <summary>Query Variations ({evaluationResult.query_variations.variations.length} generated)</summary>
                  <div className="query-variations">
                    <p><strong>Original:</strong> {evaluationResult.query_variations.original_query}</p>
                    <h5>Variations:</h5>
                    <ol>
                      {evaluationResult.query_variations.variations.map((variation, idx) => (
                        <li key={idx}>{variation}</li>
                      ))}
                    </ol>
                  </div>
                </details>
              )}

              {/* Ground Truth Collection */}
              {evaluationResult.ground_truth_collection && (
                <details className="detailed-results">
                  <summary>Ground Truth Collection ({evaluationResult.ground_truth_collection.length} verified chunks)</summary>
                  <div className="ground-truth-chunks">
                    {evaluationResult.ground_truth_collection.map((chunk, idx) => (
                      <div key={idx} className="ground-truth-chunk">
                        <div className="chunk-header">
                          <span className="chunk-number">Chunk {idx + 1}</span>
                          <span className={`verification-badge ${chunk.llm_verification ? 'verified' : 'unverified'}`}>
                            {chunk.llm_verification ? '✓ Verified' : '✗ Not Verified'}
                          </span>
                        </div>
                        <div className="chunk-text">"{chunk.chunk_text}"</div>
                        {chunk.verification_justification && (
                          <div className="justification">
                            <strong>Justification:</strong> {chunk.verification_justification}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </details>
              )}

              {/* Retrieved Chunks Analysis */}
              {evaluationResult.retrieved_chunks_analysis && (
                <details className="detailed-results">
                  <summary>Retrieved Chunks Analysis ({evaluationResult.retrieved_chunks_analysis.length} chunks)</summary>
                  <div className="retrieved-chunks-analysis">
                    {evaluationResult.retrieved_chunks_analysis.map((analysis) => (
                      <div 
                        key={analysis.chunk_number} 
                        className={`chunk-analysis ${analysis.is_relevant ? 'relevant' : 'not-relevant'}`}
                      >
                        <div className="chunk-header">
                          <span className="chunk-number">Chunk {analysis.chunk_number}</span>
                          <span className={`status-badge ${analysis.is_relevant ? 'relevant' : 'not-relevant'}`}>
                            {analysis.status}
                          </span>
                        </div>
                        <div className="chunk-text">"{analysis.chunk_text}"</div>
                      </div>
                    ))}
                  </div>
                </details>
              )}

              {/* Processing Details */}
              {evaluationResult.processing_details && (
                <details className="raw-json">
                  <summary>Processing Details</summary>
                  <pre>{JSON.stringify(evaluationResult.processing_details, null, 2)}</pre>
                </details>
              )}

              {/* Raw JSON */}
              <details className="raw-json">
                <summary>Raw JSON Response</summary>
                <pre>{JSON.stringify(evaluationResult, null, 2)}</pre>
              </details>
            </div>
          )}
        </section>

        <footer>
          <p>&copy; {new Date().getFullYear()} RAG Pipeline Evaluator</p>
        </footer>
      </div>
    </div>
  );
}
