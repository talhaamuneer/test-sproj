import React, { useState, useRef, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import "../styling/Home.css";

export default function TestEvaluation() {
  const navigate = useNavigate();
  const [query, setQuery] = useState("");
  const [variations, setVariations] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  const [logs, setLogs] = useState<any[]>([]);
  const [metrics, setMetrics] = useState<any | null>(null);
  const [perVariation, setPerVariation] = useState<any[]>([]);
  const [expandedRows, setExpandedRows] = useState<number[]>([]);
  const [retrievedTopK, setRetrievedTopK] = useState<string[]>([]);
  const [expandedContext, setExpandedContext] = useState(false);

  // Generation evaluation state
  const [generationLoading, setGenerationLoading] = useState(false);
  const [generationError, setGenerationError] = useState<string | null>(null);
  const [generationResult, setGenerationResult] = useState<any | null>(null);
  const [retrievedContext, setRetrievedContext] = useState<string>("");
  const [bioragentAnswer, setBioragentAnswer] = useState<string>("");

  // RAG source selector
  const [ragSource, setRagSource] = useState<string>("hybrid"); // Can be "bioragent", "hybrid", or local RAG ID
  const [hybridTopK, setHybridTopK] = useState<number>(5);
  const [hybridAlpha, setHybridAlpha] = useState<number>(0.6);
  // Scored chunks from hybrid RAG pre-fetch (enables NDCG / MRR / Hit Rate / Context Sensitivity)
  const [chunksWithScores, setChunksWithScores] = useState<any[]>([]);
  
  // Local RAG management state
  const [localRags, setLocalRags] = useState<any[]>([]);
  const [showAddLocalRagModal, setShowAddLocalRagModal] = useState(false);
  const [newLocalRagName, setNewLocalRagName] = useState("");
  const [newLocalRagPort, setNewLocalRagPort] = useState<number | "">(8001);
  const [newLocalRagDescription, setNewLocalRagDescription] = useState("");
  const [addingLocalRag, setAddingLocalRag] = useState(false);
  const [addLocalRagError, setAddLocalRagError] = useState<string | null>(null);

  const apiBase = import.meta.env.VITE_API_BASE || "http://localhost:8000";

  // Load local RAGs on component mount
  useEffect(() => {
    loadLocalRags();
  }, []);

  const loadLocalRags = async () => {
    try {
      const response = await fetch(`${apiBase}/api/v1/local-rag/list`);
      if (response.ok) {
        const data = await response.json();
        setLocalRags(data.rags || []);
      }
    } catch (e) {
      console.warn("Failed to load local RAGs:", e);
    }
  };

  const handleAddLocalRag = async () => {
    setAddLocalRagError(null);
    
    if (!newLocalRagName.trim()) {
      setAddLocalRagError("RAG name is required");
      return;
    }
    
    if (!newLocalRagPort || newLocalRagPort < 1 || newLocalRagPort > 65535) {
      setAddLocalRagError("Port must be between 1 and 65535");
      return;
    }

    setAddingLocalRag(true);
    try {
      const response = await fetch(`${apiBase}/api/v1/local-rag/add`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: newLocalRagName.trim(),
          port: parseInt(newLocalRagPort.toString()),
          description: newLocalRagDescription.trim()
        })
      });

      const data = await response.json();
      
      if (!response.ok || !data.success) {
        setAddLocalRagError(data.error || "Failed to add local RAG");
        return;
      }

      // Clear form and reload
      setNewLocalRagName("");
      setNewLocalRagPort(8001);
      setNewLocalRagDescription("");
      setShowAddLocalRagModal(false);
      
      // Reload RAGs list
      await loadLocalRags();
    } catch (e: any) {
      setAddLocalRagError(e.message || "Failed to add local RAG");
    } finally {
      setAddingLocalRag(false);
    }
  };

  const handleDeleteLocalRag = async (ragId: string) => {
    if (!window.confirm(`Are you sure you want to delete the local RAG '${ragId}'?`)) {
      return;
    }

    try {
      const response = await fetch(`${apiBase}/api/v1/local-rag/${ragId}`, {
        method: "DELETE"
      });

      if (response.ok) {
        // Reload RAGs list
        await loadLocalRags();
        // If current RAG source is the deleted one, switch to hybrid
        if (ragSource === ragId) {
          setRagSource("hybrid");
        }
      }
    } catch (e) {
      console.error("Failed to delete local RAG:", e);
    }
  };


  // (Query expansion is now part of the full benchmark flow on the backend)

  // Run full benchmark (SSE via fetch stream)
  const runBenchmark = async () => {
    setError(null);
    setVariations([]);
    setLogs([]);
    setMetrics(null as any);
    setRetrievedTopK([]);
    setChunksWithScores([]);
    setGenerationResult(null);
    setGenerationLoading(false);
    setBioragentAnswer("");
    setRetrievedContext("");

    const trimmed = query.trim();
    if (!trimmed) {
      setError("Please enter a query.");
      return;
    }

    // If no context is provided, the backend will attempt to scrape BioRAGent automatically.

    setLoading(true);
    const controller = new AbortController();
    abortRef.current = controller;

    // For hybrid RAG and local RAGs, pre-fetch context so the benchmark pipeline uses it
    // instead of falling back to BioRAGent scraping.
    let prefetchedContext = "";
    let prefetchedChunks: any[] = [];
    if (ragSource === "hybrid") {
      try {
        const chunkResp = await fetch(`${apiBase}/api/v1/retrieval/get-hybrid-rag-chunks`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: trimmed, top_k: hybridTopK, alpha: hybridAlpha }),
        });
        if (chunkResp.ok) {
          const chunkData = await chunkResp.json();
          prefetchedContext = chunkData.context || "";
          prefetchedChunks = chunkData.chunks || [];
          setChunksWithScores(prefetchedChunks);
        }
      } catch (e) {
        console.warn("Hybrid RAG pre-fetch failed:", e);
      }
    } else if (ragSource !== "bioragent") {
      // Local RAG pre-fetch
      try {
        const chunkResp = await fetch(`${apiBase}/api/v1/retrieval/get-local-rag-chunks`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: trimmed, rag_id: ragSource, top_k: hybridTopK, alpha: hybridAlpha }),
        });
        if (chunkResp.ok) {
          const chunkData = await chunkResp.json();
          prefetchedContext = chunkData.context || "";
          prefetchedChunks = chunkData.chunks || [];
          setChunksWithScores(prefetchedChunks);
        }
      } catch (e) {
        console.warn("Local RAG pre-fetch failed:", e);
      }
    }

    try {
      const resp = await fetch(`${apiBase}/api/v1/retrieval/run-benchmark`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: trimmed, k: hybridTopK, context: prefetchedContext, chunks_with_scores: prefetchedChunks.length > 0 ? prefetchedChunks : undefined, rag_source: ragSource }),
        signal: controller.signal,
      });

      if (!resp.ok || !resp.body) {
        const txt = await resp.text();
        throw new Error(txt || resp.statusText);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        // SSE events are separated by double newline
        let parts = buffer.split("\n\n");
        buffer = parts.pop() || ""; // remainder

        for (const part of parts) {
          const line = part.trim();
          if (!line) continue;
          // Expect lines like: data: {json}\n
          const dataLine = line.split(/\n/).find(l => l.startsWith("data:"));
          if (!dataLine) continue;
          const jsonText = dataLine.replace(/^data:\s*/, "");
          try {
            const evt = JSON.parse(jsonText);
            setLogs((s) => [...s, evt]);
            if (evt.step === 'done' && evt.result) {
              setMetrics(evt.result.metrics);
              if (evt.result.query_variations) setVariations(evt.result.query_variations);

              // Prefer the retrieved chunks for the ORIGINAL query from per_variation_metrics
              if (evt.result.per_variation_metrics && evt.result.per_variation_metrics.length > 0) {
                setPerVariation(evt.result.per_variation_metrics);
                try {
                  const originalQuery = (evt.result.query_variations && evt.result.query_variations.length > 0)
                    ? evt.result.query_variations[0]
                    : query.trim();

                  // Try exact match first
                  let pv = evt.result.per_variation_metrics.find((p: any) => p.query === originalQuery);
                  
                  // If no exact match, try case-insensitive match
                  if (!pv) {
                    pv = evt.result.per_variation_metrics.find((p: any) => 
                      p.query?.toLowerCase?.() === originalQuery?.toLowerCase?.()
                    );
                  }
                  
                  // If still no match, use the first variation's results (assumption: order matches backend order)
                  if (!pv && evt.result.per_variation_metrics[0]) {
                    pv = evt.result.per_variation_metrics[0];
                  }

                  if (pv && Array.isArray(pv.retrieved) && pv.retrieved.length > 0) {
                    console.log("Extracted chunks from per_variation_metrics:", pv.retrieved);
                    setRetrievedTopK(pv.retrieved);
                  } else if (evt.result.retrieved_top_k && Array.isArray(evt.result.retrieved_top_k)) {
                    console.log("Falling back to retrieved_top_k from result:", evt.result.retrieved_top_k);
                    setRetrievedTopK(evt.result.retrieved_top_k);
                  } else {
                    console.warn("No retrieved chunks found in result:", evt.result);
                  }
                } catch (inner) {
                  console.error("Error extracting retrieved chunks:", inner);
                  // fallback to retrieved_top_k on any error
                  if (evt.result.retrieved_top_k && Array.isArray(evt.result.retrieved_top_k)) {
                    console.log("Error fallback to retrieved_top_k:", evt.result.retrieved_top_k);
                    setRetrievedTopK(evt.result.retrieved_top_k);
                  }
                }
              } else if (evt.result.retrieved_top_k && Array.isArray(evt.result.retrieved_top_k)) {
                console.log("No per_variation_metrics, using retrieved_top_k:", evt.result.retrieved_top_k);
                setRetrievedTopK(evt.result.retrieved_top_k);
              }
            }
          } catch (e) {
            // Not JSON, append raw
            setLogs((s) => [...s, { step: 'raw', message: jsonText }] as any);
          }
        }
      }

    } catch (err: any) {
      if (err.name === 'AbortError') {
        setLogs((s) => [...s, { step: 'aborted', message: 'Benchmark aborted' }]);
      } else {
        console.error('Benchmark error', err);
        setError(err?.message || String(err));
        setLogs((s) => [...s, { step: 'error', message: err?.message || String(err) }]);
      }
    } finally {
      setLoading(false);
      abortRef.current = null;
    }
  };

  // Abort ref to cancel running fetch on unmount
  const abortRef = useRef<AbortController | null>(null);
  useEffect(() => {
    return () => {
      if (abortRef.current) abortRef.current.abort();
    };
  }, []);

  // Auto-run generation evaluation when retrieval metrics are complete
  useEffect(() => {
    if (metrics && retrievedTopK && retrievedTopK.length > 0 && !generationResult && !generationLoading) {
      runGenerationEvaluation();
    }
  }, [metrics, retrievedTopK]);

  // Get answer from whichever RAG source is selected
  const getRAGAnswer = async (_context: string): Promise<string> => {
    if (ragSource === "hybrid") {
      const response = await fetch(`${apiBase}/api/v1/retrieval/get-hybrid-rag-answer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k: hybridTopK, alpha: hybridAlpha }),
      });
      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || "Failed to get Hybrid RAG answer");
      }
      const data = await response.json();
      return data.llm_output;
    } else if (ragSource === "bioragent") {
      const response = await fetch(`${apiBase}/api/v1/retrieval/get-bioragent-answer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });
      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || "Failed to get BioRAGent answer");
      }
      const data = await response.json();
      return data.answer;
    } else {
      // Local RAG
      const response = await fetch(`${apiBase}/api/v1/retrieval/get-local-rag-answer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, rag_id: ragSource, top_k: hybridTopK, alpha: hybridAlpha }),
      });
      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || `Failed to get answer from local RAG '${ragSource}'`);
      }
      const data = await response.json();
      return data.llm_output;
    }
  };

  // Run generation evaluation
  const runGenerationEvaluation = async () => {
    if (!retrievedTopK || retrievedTopK.length === 0) {
      setGenerationError("No retrieved context available. Please run retrieval evaluation first.");
      return;
    }

    setGenerationLoading(true);
    setGenerationError(null);
    setGenerationResult(null);

    try {
      // Get the context from retrieved chunks
      const context = retrievedTopK.join("\n");
      setRetrievedContext(context);

      // Get the answer from the selected RAG source
      const answer = await getRAGAnswer(context);
      setBioragentAnswer(answer);

      // Run generation evaluation
      const token = localStorage.getItem("token");
      const response = await fetch(`${apiBase}/api/v1/rag/evaluate`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": token ? `Bearer ${token}` : "",
        },
        body: JSON.stringify({
          query: query.trim(),
          context: context,
          llm_output: answer,
        }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || `HTTP error! status: ${response.status}`);
      }

      const result = await response.json();
      setGenerationResult(result);
    } catch (err: any) {
      console.error("Error during generation evaluation:", err);
      const errorMsg = err instanceof Error ? err.message : "Unknown error occurred";
      setGenerationError(errorMsg);
    } finally {
      setGenerationLoading(false);
    }
  };

  return (
    <div className="home-container">
      <div className="home-content">
        <header>
          <h1>Test Evaluation</h1>
          <p>Evaluate retrieval accuracy and generation quality</p>
        </header>

        <section style={{ marginTop: 20 }}>
          {/* RAG Source Selector */}
          <div style={{ marginBottom: 20, padding: 16, background: '#f0f4ff', borderRadius: 8, border: '1px solid #d0d9ff' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
              <span style={{ fontWeight: 600, fontSize: 14 }}>RAG Sources:</span>
            </div>
            
            {/* Built-in RAG options */}
            <div style={{ display: 'flex', alignItems: 'center', gap: 16, marginBottom: 12, flexWrap: 'wrap' }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                <input type="radio" name="ragSource" value="hybrid" checked={ragSource === "hybrid"} onChange={() => setRagSource("hybrid")} />
                <span>Hybrid RAG (Local)</span>
              </label>
              <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                <input type="radio" name="ragSource" value="bioragent" checked={ragSource === "bioragent"} onChange={() => setRagSource("bioragent")} />
                <span>BioRAGent</span>
              </label>
            </div>

            {/* Local RAG Sources */}
            {localRags.length > 0 && (
              <div style={{ marginBottom: 12, padding: 12, background: '#fff', borderRadius: 6, border: '1px solid #e0e0e0' }}>
                <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 8, color: '#666' }}>Local RAGs:</div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {localRags.map(rag => (
                    <div key={rag.name} style={{ display: 'flex', alignItems: 'center', gap: 8, justifyContent: 'space-between', padding: 8, background: '#fafafa', borderRadius: 4 }}>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer', flex: 1 }}>
                        <input type="radio" name="ragSource" value={rag.name} checked={ragSource === rag.name} onChange={() => setRagSource(rag.name)} />
                        <span style={{ fontSize: 13 }}>
                          {rag.name}
                          {rag.description && <span style={{ fontSize: 11, color: '#888', marginLeft: 8 }}>({rag.description})</span>}
                        </span>
                      </label>
                      <button 
                        onClick={() => handleDeleteLocalRag(rag.name)}
                        style={{ 
                          background: '#ffebee', 
                          border: '1px solid #ffcdd2', 
                          color: '#c62828', 
                          padding: '4px 8px', 
                          borderRadius: 4, 
                          cursor: 'pointer', 
                          fontSize: 11,
                          marginLeft: 8
                        }}
                      >
                        Delete
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Add Local RAG Button */}
            <button 
              onClick={() => setShowAddLocalRagModal(true)}
              style={{ 
                background: '#e3f2fd', 
                border: '1px solid #bbdefb', 
                color: '#1565c0', 
                padding: '8px 12px', 
                borderRadius: 6, 
                cursor: 'pointer',
                fontWeight: 500,
                fontSize: 13,
                marginBottom: 8
              }}
            >
              + Add Local RAG
            </button>

            {/* Parameters for selected RAG */}
            {(ragSource === "hybrid" || (ragSource !== "bioragent" && ragSource !== "hybrid")) && (
              <div style={{ display: 'flex', gap: 16, marginTop: 12, flexWrap: 'wrap' }}>
                <label style={{ fontSize: 13, display: 'flex', alignItems: 'center', gap: 6 }}>
                  Top-K:
                  <input type="number" min={1} max={20} value={hybridTopK} onChange={e => setHybridTopK(Number(e.target.value))}
                    style={{ width: 56, padding: '2px 6px', borderRadius: 4, border: '1px solid #ccc' }} />
                </label>
                <label style={{ fontSize: 13, display: 'flex', alignItems: 'center', gap: 6 }}>
                  Alpha (BM25 weight):
                  <input type="number" min={0} max={1} step={0.1} value={hybridAlpha} onChange={e => setHybridAlpha(Number(e.target.value))}
                    style={{ width: 64, padding: '2px 6px', borderRadius: 4, border: '1px solid #ccc' }} />
                </label>
              </div>
            )}
          </div>
          <label style={{ display: "block", marginBottom: 8 }}>Enter a query</label>
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            style={{ width: "100%", padding: 8, marginBottom: 8 }}
          />
          {/* sample queries removed from UI as requested */}

          <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
            <button onClick={runBenchmark} disabled={loading} className="evaluation-card-button test">
              {loading ? "Running..." : `Run Test Evaluation (${ragSource === "hybrid" ? "Hybrid RAG" : ragSource === "bioragent" ? "BioRAGent" : ragSource})`}
            </button>
            <button onClick={() => { if (abortRef.current) abortRef.current.abort(); }} disabled={!loading}>Cancel</button>
            <button onClick={() => navigate(-1)}>Go Back</button>
          </div>

          {/* Removed context paste input — backend will scrape when no context provided */}

          {error && <div style={{ color: "#b00020", marginTop: 12 }}>{error}</div>}

          {variations.length > 0 && (
            <div style={{ marginTop: 16 }}>
              <h3>Generated Variations</h3>
              <ol style={{ textAlign: 'left', paddingLeft: 18 }}>
                {variations.map((v, i) => (
                  <li key={i} style={{ marginBottom: 6 }}>{v}</li>
                ))}
              </ol>
            </div>
          )}

          {/* Progress log and metrics */}
          <div style={{ marginTop: 16 }}>
            <h3>Progress Log</h3>
            <div style={{ background: '#f7f7f7', padding: 12, borderRadius: 6, maxHeight: 240, overflow: 'auto', textAlign: 'left' }}>
              {logs.length === 0 && <div style={{ color: '#666' }}>No events yet.</div>}
              {logs.map((evt: any, idx) => (
                <div key={idx} style={{ marginBottom: 8 }}>
                  <strong>{evt.step || 'info'}:</strong> {evt.message || JSON.stringify(evt)}
                </div>
              ))}
            </div>

            {metrics && (
              <div style={{ marginTop: 12 }}>
                <h4>Final Metrics</h4>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                  <div style={{ padding: 12, borderRadius: 8, background: '#fff', boxShadow: '0 1px 2px rgba(0,0,0,0.06)' }}>
                    <div style={{ fontSize: 12, color: '#666' }}>Recall@{metrics.k}</div>
                    <div style={{ fontSize: 20, fontWeight: 700 }}>{Math.round((metrics.recall_at_k || 0) * 100)}%</div>
                    <div style={{ height: 10, background: '#eee', borderRadius: 6, marginTop: 8 }}>
                      <div style={{ width: `${Math.round((metrics.recall_at_k || 0) * 100)}%`, height: '100%', background: '#6aa84f', borderRadius: 6 }} />
                    </div>
                  </div>

                  <div style={{ padding: 12, borderRadius: 8, background: '#fff', boxShadow: '0 1px 2px rgba(0,0,0,0.06)' }}>
                    <div style={{ fontSize: 12, color: '#666' }}>Precision@{metrics.k}</div>
                    <div style={{ fontSize: 20, fontWeight: 700 }}>{Math.round((metrics.precision_at_k || 0) * 100)}%</div>
                    <div style={{ height: 10, background: '#eee', borderRadius: 6, marginTop: 8 }}>
                      <div style={{ width: `${Math.round((metrics.precision_at_k || 0) * 100)}%`, height: '100%', background: '#3d85c6', borderRadius: 6 }} />
                    </div>
                  </div>
                </div>

                <div style={{ marginTop: 12, display: 'flex', gap: 12, flexWrap: 'wrap' }}>
                  <div style={{ padding: 12, borderRadius: 8, background: '#fff' }}>
                    <div style={{ fontSize: 12, color: '#666' }}>Relevant Found</div>
                    <div style={{ fontSize: 18, fontWeight: 700 }}>{metrics.relevant_chunks_found}</div>
                  </div>
                  <div style={{ padding: 12, borderRadius: 8, background: '#fff' }}>
                    <div style={{ fontSize: 12, color: '#666' }}>Ground Truth Size</div>
                    <div style={{ fontSize: 18, fontWeight: 700 }}>{metrics.total_ground_truth_chunks}</div>
                  </div>
                  <div style={{ padding: 12, borderRadius: 8, background: '#fff' }}>
                    <div style={{ fontSize: 12, color: '#666' }}>Retrieved (Top K)</div>
                    <div style={{ fontSize: 18, fontWeight: 700 }}>{metrics.total_retrieved_chunks}</div>
                  </div>
                </div>

                {/* Score-based metrics (only shown when chunks_with_scores were available) */}
                {(metrics.ndcg_at_k != null || metrics.mrr != null || metrics.hit_rate != null) && (
                  <div style={{ marginTop: 12 }}>
                    <h4 style={{ marginBottom: 8 }}>Score-Based Retrieval Metrics</h4>
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 12 }}>
                      {metrics.ndcg_at_k != null && (
                        <div style={{ padding: 12, borderRadius: 8, background: '#fff', boxShadow: '0 1px 2px rgba(0,0,0,0.06)' }}>
                          <div style={{ fontSize: 12, color: '#666' }}>NDCG@{metrics.k}</div>
                          <div style={{ fontSize: 20, fontWeight: 700 }}>{(metrics.ndcg_at_k * 100).toFixed(1)}%</div>
                          <div style={{ height: 10, background: '#eee', borderRadius: 6, marginTop: 8 }}>
                            <div style={{ width: `${(metrics.ndcg_at_k * 100).toFixed(1)}%`, height: '100%', background: '#e67e22', borderRadius: 6 }} />
                          </div>
                        </div>
                      )}
                      {metrics.mrr != null && (
                        <div style={{ padding: 12, borderRadius: 8, background: '#fff', boxShadow: '0 1px 2px rgba(0,0,0,0.06)' }}>
                          <div style={{ fontSize: 12, color: '#666' }}>MRR</div>
                          <div style={{ fontSize: 20, fontWeight: 700 }}>{(metrics.mrr * 100).toFixed(1)}%</div>
                          <div style={{ height: 10, background: '#eee', borderRadius: 6, marginTop: 8 }}>
                            <div style={{ width: `${(metrics.mrr * 100).toFixed(1)}%`, height: '100%', background: '#8e44ad', borderRadius: 6 }} />
                          </div>
                        </div>
                      )}
                      {metrics.hit_rate != null && (
                        <div style={{ padding: 12, borderRadius: 8, background: '#fff', boxShadow: '0 1px 2px rgba(0,0,0,0.06)' }}>
                          <div style={{ fontSize: 12, color: '#666' }}>Hit Rate</div>
                          <div style={{ fontSize: 20, fontWeight: 700, color: metrics.hit_rate === 1 ? '#27ae60' : '#e74c3c' }}>{metrics.hit_rate === 1 ? 'Yes' : 'No'}</div>
                          <div style={{ fontSize: 11, color: '#888', marginTop: 4 }}>At least one relevant chunk retrieved</div>
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* LLM Context Sensitivity */}
                {metrics.context_sensitivity_score != null && (
                  <div style={{ marginTop: 12, padding: 14, borderRadius: 8, background: '#fff', boxShadow: '0 1px 2px rgba(0,0,0,0.06)', border: '1px solid #e8e8f0' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 6 }}>
                      <div>
                        <div style={{ fontSize: 12, color: '#666' }}>Context Sensitivity — Gemini (Primary Judge)</div>
                        <div style={{ fontSize: 24, fontWeight: 700, color: metrics.context_sensitivity_score >= 0.7 ? '#27ae60' : metrics.context_sensitivity_score >= 0.4 ? '#e67e22' : '#e74c3c' }}>
                          {(metrics.context_sensitivity_score * 100).toFixed(1)}%
                        </div>
                      </div>
                      <div style={{ flex: 1 }}>
                        <div style={{ height: 12, background: '#eee', borderRadius: 6 }}>
                          <div style={{ width: `${(metrics.context_sensitivity_score * 100).toFixed(1)}%`, height: '100%', background: metrics.context_sensitivity_score >= 0.7 ? '#27ae60' : metrics.context_sensitivity_score >= 0.4 ? '#e67e22' : '#e74c3c', borderRadius: 6, transition: 'width 0.4s' }} />
                        </div>
                      </div>
                    </div>
                    {metrics.context_sensitivity_justification && (
                      <div style={{ fontSize: 13, color: '#555', fontStyle: 'italic' }}>{metrics.context_sensitivity_justification}</div>
                    )}

                    {/* Secondary Judge (Groq) */}
                    {metrics.groq_context_sensitivity_score != null && (
                      <div style={{ marginTop: 14, paddingTop: 14, borderTop: '1px solid #eee' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 6 }}>
                          <div>
                            <div style={{ fontSize: 12, color: '#666' }}>Context Sensitivity — Groq/Llama (Secondary Judge)</div>
                            <div style={{ fontSize: 24, fontWeight: 700, color: metrics.groq_context_sensitivity_score >= 0.7 ? '#27ae60' : metrics.groq_context_sensitivity_score >= 0.4 ? '#e67e22' : '#e74c3c' }}>
                              {(metrics.groq_context_sensitivity_score * 100).toFixed(1)}%
                            </div>
                          </div>
                          <div style={{ flex: 1 }}>
                            <div style={{ height: 12, background: '#eee', borderRadius: 6 }}>
                              <div style={{ width: `${(metrics.groq_context_sensitivity_score * 100).toFixed(1)}%`, height: '100%', background: metrics.groq_context_sensitivity_score >= 0.7 ? '#27ae60' : metrics.groq_context_sensitivity_score >= 0.4 ? '#e67e22' : '#e74c3c', borderRadius: 6, transition: 'width 0.4s' }} />
                            </div>
                          </div>
                        </div>
                        {metrics.groq_context_sensitivity_justification && (
                          <div style={{ fontSize: 13, color: '#555', fontStyle: 'italic' }}>{metrics.groq_context_sensitivity_justification}</div>
                        )}
                      </div>
                    )}

                    {/* Multi-Judge Consensus */}
                    {metrics.consensus_context_sensitivity_score != null && metrics.context_sensitivity_judges_used && metrics.context_sensitivity_judges_used.length > 1 && (
                      <div style={{ marginTop: 14, paddingTop: 14, borderTop: '1px solid #eee' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 16, flexWrap: 'wrap' }}>
                          <div>
                            <div style={{ fontSize: 12, color: '#666' }}>Consensus Score (avg of {metrics.context_sensitivity_judges_used.length} judges)</div>
                            <div style={{ fontSize: 24, fontWeight: 700, color: '#2c3e50' }}>
                              {(metrics.consensus_context_sensitivity_score * 100).toFixed(1)}%
                            </div>
                          </div>
                          {metrics.context_sensitivity_agreement != null && (
                            <div style={{ padding: '8px 14px', borderRadius: 8, background: metrics.context_sensitivity_agreement >= 0.8 ? '#e8f5e9' : metrics.context_sensitivity_agreement >= 0.5 ? '#fff3e0' : '#ffebee' }}>
                              <div style={{ fontSize: 11, color: '#666' }}>Judge Agreement</div>
                              <div style={{ fontSize: 18, fontWeight: 700, color: metrics.context_sensitivity_agreement >= 0.8 ? '#2e7d32' : metrics.context_sensitivity_agreement >= 0.5 ? '#e65100' : '#c62828' }}>
                                {(metrics.context_sensitivity_agreement * 100).toFixed(0)}%
                              </div>
                            </div>
                          )}
                          <div style={{ fontSize: 11, color: '#888' }}>
                            Judges: {metrics.context_sensitivity_judges_used.join(', ')}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}
                {/* Per-variation breakdown */}
                {perVariation.length > 0 && (
                  <div style={{ marginTop: 12 }}>
                    <h4>Per-Variation Results</h4>
                    <table style={{ width: '100%', borderCollapse: 'collapse', background: '#fff' }}>
                      <thead>
                        <tr style={{ textAlign: 'left', borderBottom: '1px solid #eee' }}>
                          <th style={{ padding: 8, width: 36 }}></th>
                          <th style={{ padding: 8 }}>Query</th>
                          <th style={{ padding: 8 }}>Retrieved</th>
                          <th style={{ padding: 8 }}>Relevant</th>
                          <th style={{ padding: 8 }}>Precision</th>
                        </tr>
                      </thead>
                      <tbody>
                        {perVariation.map((pv: any, i: number) => {
                          const isExpanded = expandedRows.includes(i);
                          const toggle = () => {
                            setExpandedRows((prev) => prev.includes(i) ? prev.filter(x => x!==i) : [...prev, i]);
                          };
                          const chunks: string[] = pv.retrieved || pv.retrieved_chunks || pv.retrieved_top_k || pv.retrieved_items || [];

                          return (
                            <React.Fragment key={i}>
                              <tr style={{ borderBottom: '1px solid #fafafa' }}>
                                <td style={{ padding: 8 }}>
                                  <button onClick={toggle} aria-label={isExpanded ? 'collapse' : 'expand'} style={{
                                    background: '#fff',
                                    border: '1px solid #e6e6ef',
                                    color: '#4b6cff',
                                    cursor: 'pointer',
                                    width: 30,
                                    height: 30,
                                    borderRadius: 6,
                                    display: 'inline-flex',
                                    alignItems: 'center',
                                    justifyContent: 'center',
                                    boxShadow: isExpanded ? '0 2px 6px rgba(75,108,255,0.12)' : 'none',
                                    fontSize: 14,
                                  }}>
                                    <span style={{ transform: isExpanded ? 'rotate(90deg)' : 'rotate(0deg)', lineHeight: 1 }}>{isExpanded ? '▾' : '▸'}</span>
                                  </button>
                                </td>
                                <td style={{ padding: 8 }}>{pv.query}</td>
                                <td style={{ padding: 8 }}>{pv.retrieved_count}</td>
                                <td style={{ padding: 8 }}>{pv.relevant_in_retrieved}</td>
                                <td style={{ padding: 8 }}>{Math.round((pv.precision || 0) * 100)}%</td>
                              </tr>
                              {isExpanded && (
                                <tr>
                                  <td colSpan={5} style={{ padding: 12, background: '#fafafa' }}>
                                    <div style={{ textAlign: 'left' }}>
                                      <strong>Retrieved chunks:</strong>
                                      {chunks.length === 0 && <div style={{ color: '#666', marginTop: 6 }}>No retrieved chunks available.</div>}
                                      {chunks.length > 0 && (
                                        <ul style={{ marginTop: 8, paddingLeft: 18 }}>
                                          {chunks.map((c: string, idx: number) => (
                                            <li key={idx} style={{ marginBottom: 6, lineHeight: 1.4 }}>{c}</li>
                                          ))}
                                        </ul>
                                      )}
                                    </div>
                                  </td>
                                </tr>
                              )}
                            </React.Fragment>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Generation Evaluation Section */}
          {metrics && retrievedTopK && retrievedTopK.length > 0 && (
            <div style={{ marginTop: 24, padding: 16, background: '#f9f9f9', borderRadius: 8, border: '1px solid #e0e0e0' }}>
              <h3>Generation Accuracy Evaluation</h3>
              <p style={{ color: '#666', fontSize: 14, marginBottom: 12 }}>
                Evaluating how well {ragSource === "hybrid" ? "Hybrid RAG" : "BioRAGent"} generated an answer based on the retrieved context...
              </p>

              {generationError && (
                <div style={{ color: "#b00020", marginTop: 12, padding: 12, background: '#fff', borderRadius: 6 }}>
                  {generationError}
                </div>
              )}

              {generationResult && generationResult.status === "success" && (
                <div style={{ marginTop: 16 }}>
                  {/* Retrieved Context Preview */}
                  <div style={{ marginBottom: 16, padding: 12, background: '#fff', borderRadius: 6 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                      <button
                        onClick={() => setExpandedContext(!expandedContext)}
                        style={{
                          background: 'none',
                          border: 'none',
                          color: '#4b6cff',
                          cursor: 'pointer',
                          fontSize: 16,
                          padding: 0,
                          lineHeight: 1,
                        }}
                      >
                        {expandedContext ? '▼' : '▶'}
                      </button>
                      <h4 style={{ margin: 0 }}>Retrieved Context</h4>
                    </div>
                    {expandedContext && (
                      <div style={{ fontSize: 12, color: '#666', maxHeight: 300, overflow: 'auto', background: '#fafafa', padding: 8, borderRadius: 4, fontFamily: 'monospace', whiteSpace: 'pre-wrap', wordBreak: 'break-word', textAlign: 'left' }}>
                        {retrievedContext}
                      </div>
                    )}
                  </div>

                  {/* BioRAGent Answer Preview */}
                  <div style={{ marginBottom: 16, padding: 12, background: '#fff', borderRadius: 6 }}>
                    <h4 style={{ marginTop: 0, marginBottom: 8 }}>{ragSource === "hybrid" ? "Hybrid RAG" : "BioRAGent"} Answer</h4>
                    <div style={{ fontSize: 12, color: '#333', maxHeight: 120, overflow: 'auto', background: '#fafafa', padding: 8, borderRadius: 4, lineHeight: 1.5, textAlign: 'left' }}>
                      {bioragentAnswer}
                    </div>
                  </div>

                  <>
                    {/* Generation Metrics — side-by-side judge columns */}
                    {generationResult.aggregate_metrics && (() => {
                    const p = generationResult.aggregate_metrics;
                    const s = generationResult.secondary_judge?.aggregate_metrics ?? null;
                    const mj = generationResult.multi_judge ?? null;
                    const showGroq = !!s && !!mj;

                    const pct = (v: number | undefined) => `${Math.round((v ?? 0) * 100)}%`;

                    const colorFor = (metric: string, val: number) => {
                      if (metric === 'faithful' || metric === 'f1' || metric === 'precision') {
                        return val >= 0.7 ? '#2e7d32' : val >= 0.4 ? '#e65100' : '#c62828';
                      }
                      if (metric === 'hallucinated') {
                        return val <= 0.1 ? '#2e7d32' : val <= 0.3 ? '#e65100' : '#c62828';
                      }
                      return '#333';
                    };

                    type Row = { label: string; metric: string; primary: number; secondary?: number; consensus?: number; };
                    const rows: Row[] = [
                      { label: 'Faithfulness Rate',  metric: 'faithful',    primary: p.faithfulness_rate,  secondary: s?.faithfulness_rate,  consensus: mj?.consensus_faithfulness_rate },
                      { label: 'Hallucination Rate', metric: 'hallucinated', primary: p.hallucination_rate, secondary: s?.hallucination_rate, consensus: mj?.consensus_hallucination_rate },
                      { label: 'Inferred Rate',       metric: 'inferred',    primary: p.inferred_rate,       secondary: s?.inferred_rate },
                      { label: 'Extrapolated Rate',   metric: 'extra',       primary: p.extrapolated_rate,   secondary: s?.extrapolated_rate },
                      { label: 'Precision',           metric: 'precision',   primary: p.precision,           secondary: s?.precision },
                      { label: 'F1 Score',            metric: 'f1',          primary: p.f1_score,            secondary: s?.f1_score,           consensus: mj?.consensus_f1_score },
                    ];

                    return (
                      <div style={{ marginBottom: 16 }}>
                        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
                          <h4 style={{ margin: 0 }}>Generation Metrics</h4>
                          {showGroq && (
                            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                              <span style={{ fontSize: 12, color: '#666' }}>Judge Agreement:</span>
                              <span style={{
                                fontWeight: 700, fontSize: 13, padding: '3px 10px', borderRadius: 12,
                                background: (mj!.agreement_rate ?? 0) >= 0.8 ? '#e8f5e9' : (mj!.agreement_rate ?? 0) >= 0.5 ? '#fff3e0' : '#ffebee',
                                color: (mj!.agreement_rate ?? 0) >= 0.8 ? '#2e7d32' : (mj!.agreement_rate ?? 0) >= 0.5 ? '#e65100' : '#c62828',
                              }}>
                                {Math.round((mj!.agreement_rate ?? 0) * 100)}%
                              </span>
                            </div>
                          )}
                        </div>

                        <table style={{ width: '100%', borderCollapse: 'collapse', background: '#fff', borderRadius: 8, overflow: 'hidden', boxShadow: '0 1px 3px rgba(0,0,0,0.07)' }}>
                          <thead>
                            <tr style={{ background: '#fafafa', borderBottom: '2px solid #e8e8e8' }}>
                              <th style={{ padding: '9px 12px', textAlign: 'left', fontSize: 12, fontWeight: 700, color: '#555' }}>Metric</th>
                              <th style={{ padding: '9px 12px', textAlign: 'center', fontSize: 12, fontWeight: 700, color: '#555' }}>Gemini<div style={{ fontWeight: 400, fontSize: 10, color: '#aaa' }}>primary</div></th>
                              {showGroq && <th style={{ padding: '9px 12px', textAlign: 'center', fontSize: 12, fontWeight: 700, color: '#555' }}>Groq / Llama<div style={{ fontWeight: 400, fontSize: 10, color: '#aaa' }}>secondary</div></th>}
                              {showGroq && <th style={{ padding: '9px 12px', textAlign: 'center', fontSize: 12, fontWeight: 700, color: '#555' }}>Consensus<div style={{ fontWeight: 400, fontSize: 10, color: '#aaa' }}>average</div></th>}
                            </tr>
                          </thead>
                          <tbody>
                            {rows.map((row, i) => (
                              <tr key={row.label} style={{ background: i % 2 === 0 ? '#fff' : '#fafafa', borderBottom: '1px solid #f0f0f0' }}>
                                <td style={{ padding: '9px 12px', fontSize: 12, color: '#555', fontWeight: 500 }}>{row.label}</td>
                                <td style={{ padding: '9px 12px', textAlign: 'center', fontSize: 15, fontWeight: 700, color: colorFor(row.metric, row.primary) }}>{pct(row.primary)}</td>
                                {showGroq && (
                                  <td style={{ padding: '9px 12px', textAlign: 'center', fontSize: 15, fontWeight: 700, color: colorFor(row.metric, row.secondary ?? 0) }}>
                                    {row.secondary != null ? pct(row.secondary) : <span style={{ color: '#ccc' }}>—</span>}
                                  </td>
                                )}
                                {showGroq && (
                                  <td style={{ padding: '9px 12px', textAlign: 'center', fontSize: 15, fontWeight: 700, color: colorFor(row.metric, row.consensus ?? row.primary) }}>
                                    {row.consensus != null ? pct(row.consensus) : pct(row.primary)}
                                  </td>
                                )}
                              </tr>
                            ))}
                          </tbody>
                        </table>

                        <div style={{ marginTop: 8, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                          {[
                            { label: 'Total Claims', val: p.total_sentences, color: '#555' },
                            { label: 'Faithful', val: p.faithful_count, color: '#2e7d32' },
                            { label: 'Hallucinated', val: p.hallucination_count, color: '#c62828' },
                            { label: 'Inferred', val: p.inferred_count, color: '#1565c0' },
                            { label: 'Extrapolated', val: p.extrapolated_count, color: '#f57f17' },
                          ].map(({ label, val, color }) => (
                            <div key={label} style={{ padding: '5px 10px', borderRadius: 6, background: '#f5f5f5', fontSize: 12 }}>
                              <span style={{ color: '#888' }}>{label}: </span>
                              <span style={{ fontWeight: 700, color }}>{val}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    );
                  })()}

                  {/* Sentence Evaluations */}
                  {generationResult.sentence_evaluations && generationResult.sentence_evaluations.length > 0 && (
                    <div style={{ marginTop: 16 }}>
                      <h4>Sentence-by-Sentence Analysis</h4>
                      <table style={{ width: '100%', borderCollapse: 'collapse', background: '#fff' }}>
                        <thead>
                          <tr style={{ textAlign: 'left', borderBottom: '2px solid #eee' }}>
                            <th style={{ padding: 10 }}>Sentence</th>
                            <th style={{ padding: 10, width: 100 }}>Classification</th>
                            <th style={{ padding: 10, width: 200 }}>Justification</th>
                          </tr>
                        </thead>
                        <tbody>
                          {generationResult.sentence_evaluations.map((sent: any, idx: number) => (
                            <tr key={idx} style={{ borderBottom: '1px solid #eee' }}>
                              <td style={{ padding: 10, fontSize: 12 }}>{sent.sentence_text}</td>
                              <td style={{ padding: 10, fontSize: 12, fontWeight: 600 }}>
                                <span style={{
                                  padding: '4px 8px',
                                  borderRadius: 4,
                                  background: sent.classification === 'faithful' ? '#c8e6c9' : sent.classification === 'hallucination' ? '#ffcdd2' : sent.classification === 'inferred' ? '#bbdefb' : '#fff9c4',
                                  color: sent.classification === 'faithful' ? '#2e7d32' : sent.classification === 'hallucination' ? '#c62828' : sent.classification === 'inferred' ? '#1565c0' : '#f57f17',
                                }}>
                                  {sent.classification}
                                </span>
                              </td>
                              <td style={{ padding: 10, fontSize: 11, color: '#666' }}>{sent.justification}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                  </>
                </div>
              )}
            </div>
          )}
          
        </section>

        {/* Add Local RAG Modal */}
        {showAddLocalRagModal && (
          <div style={{
            position: 'fixed',
            top: 0,
            left: 0,
            right: 0,
            bottom: 0,
            background: 'rgba(0,0,0,0.5)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 1000
          }}>
            <div style={{
              background: '#fff',
              borderRadius: 12,
              padding: 24,
              maxWidth: 500,
              width: '90%',
              boxShadow: '0 10px 40px rgba(0,0,0,0.2)',
              maxHeight: '90vh',
              overflow: 'auto'
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 }}>
                <h2 style={{ margin: 0, fontSize: 18, fontWeight: 600 }}>Add Local RAG</h2>
                <button
                  onClick={() => setShowAddLocalRagModal(false)}
                  style={{
                    background: 'none',
                    border: 'none',
                    fontSize: 24,
                    cursor: 'pointer',
                    color: '#999'
                  }}
                >
                  ×
                </button>
              </div>

              {/* API Format Documentation */}
              <div style={{
                background: '#f5f5f5',
                padding: 12,
                borderRadius: 8,
                marginBottom: 16,
                borderLeft: '4px solid #2196F3'
              }}>
                <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 8, color: '#333' }}>Required API Format</div>
                <div style={{ fontSize: 11, color: '#666', lineHeight: 1.5 }}>
                  Your RAG API must expose these endpoints:
                  <div style={{ marginTop: 8, fontFamily: 'monospace', background: '#fff', padding: 8, borderRadius: 4 }}>
                    <div>GET  /health</div>
                    <div>POST /retrieve</div>
                    <div>POST /query</div>
                  </div>
                  See documentation for payload format.
                </div>
              </div>

              {/* Form */}
              <div style={{ marginBottom: 16 }}>
                <label style={{ display: 'block', marginBottom: 6, fontSize: 14, fontWeight: 500 }}>
                  RAG Name
                </label>
                <input
                  type="text"
                  value={newLocalRagName}
                  onChange={(e) => setNewLocalRagName(e.target.value)}
                  placeholder="e.g., My Local RAG"
                  style={{
                    width: '100%',
                    padding: '10px 12px',
                    border: '1px solid #ddd',
                    borderRadius: 6,
                    fontSize: 14,
                    boxSizing: 'border-box'
                  }}
                />
              </div>

              <div style={{ marginBottom: 16 }}>
                <label style={{ display: 'block', marginBottom: 6, fontSize: 14, fontWeight: 500 }}>
                  Port Number
                </label>
                <input
                  type="number"
                  value={newLocalRagPort}
                  onChange={(e) => setNewLocalRagPort(e.target.value === '' ? '' : Number(e.target.value))}
                  placeholder="8001"
                  min={1}
                  max={65535}
                  style={{
                    width: '100%',
                    padding: '10px 12px',
                    border: '1px solid #ddd',
                    borderRadius: 6,
                    fontSize: 14,
                    boxSizing: 'border-box'
                  }}
                />
                <div style={{ fontSize: 11, color: '#888', marginTop: 4 }}>The API will be accessed at http://localhost:{newLocalRagPort}</div>
              </div>

              <div style={{ marginBottom: 16 }}>
                <label style={{ display: 'block', marginBottom: 6, fontSize: 14, fontWeight: 500 }}>
                  Description (Optional)
                </label>
                <input
                  type="text"
                  value={newLocalRagDescription}
                  onChange={(e) => setNewLocalRagDescription(e.target.value)}
                  placeholder="e.g., Document QA system using FAISS"
                  style={{
                    width: '100%',
                    padding: '10px 12px',
                    border: '1px solid #ddd',
                    borderRadius: 6,
                    fontSize: 14,
                    boxSizing: 'border-box'
                  }}
                />
              </div>

              {/* Error message */}
              {addLocalRagError && (
                <div style={{
                  background: '#ffebee',
                  color: '#c62828',
                  padding: 12,
                  borderRadius: 6,
                  marginBottom: 16,
                  fontSize: 13
                }}>
                  {addLocalRagError}
                </div>
              )}

              {/* Buttons */}
              <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
                <button
                  onClick={() => setShowAddLocalRagModal(false)}
                  disabled={addingLocalRag}
                  style={{
                    padding: '10px 16px',
                    border: '1px solid #ddd',
                    borderRadius: 6,
                    background: '#fff',
                    color: '#333',
                    cursor: 'pointer',
                    fontSize: 14,
                    fontWeight: 500
                  }}
                >
                  Cancel
                </button>
                <button
                  onClick={handleAddLocalRag}
                  disabled={addingLocalRag}
                  style={{
                    padding: '10px 16px',
                    border: 'none',
                    borderRadius: 6,
                    background: addingLocalRag ? '#ccc' : '#1976D2',
                    color: '#fff',
                    cursor: addingLocalRag ? 'not-allowed' : 'pointer',
                    fontSize: 14,
                    fontWeight: 500
                  }}
                >
                  {addingLocalRag ? 'Adding...' : 'Add RAG'}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
