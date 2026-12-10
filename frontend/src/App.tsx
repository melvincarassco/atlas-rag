import { FormEvent, useEffect, useState } from "react";
import {
  Activity,
  Database,
  MessageSquare,
  Send,
  ShieldCheck,
  Trash2,
  Upload,
} from "lucide-react";
import { deleteDocument, ingestFile, listDocuments, streamQuery } from "./api";
import type { DocumentSummary, QueryResponse } from "./types";

type Tab = "ask" | "inspector" | "corpus";

export default function App() {
  const [tab, setTab] = useState<Tab>("ask");
  const [tenantId, setTenantId] = useState("acme-corp");
  const [userGroups, setUserGroups] = useState("public,engineering");

  // Query state
  const [query, setQuery] = useState("");
  const [streamingAnswer, setStreamingAnswer] = useState("");
  const [lastResponse, setLastResponse] = useState<QueryResponse | null>(null);
  const [queryLoading, setQueryLoading] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);

  // Corpus state
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [uploadAcl, setUploadAcl] = useState("public,engineering");
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);

  async function refreshDocs() {
    try {
      const items = await listDocuments(tenantId, userGroups);
      setDocs(items);
    } catch {
      // Backend might not be running yet
    }
  }

  useEffect(() => {
    void refreshDocs();
  }, [tenantId]);

  async function handleAsk(e: FormEvent) {
    e.preventDefault();
    if (!query.trim() || queryLoading) return;

    setQueryLoading(true);
    setQueryError(null);
    setStreamingAnswer("");
    setLastResponse(null);

    try {
      await streamQuery(
        query,
        tenantId,
        userGroups,
        (token) => setStreamingAnswer((prev) => prev + token),
        (meta) => setLastResponse(meta)
      );
    } catch (err) {
      setQueryError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setQueryLoading(false);
    }
  }

  async function handleUpload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const fileInput = e.currentTarget.elements.namedItem("file") as HTMLInputElement | null;
    const file = fileInput?.files?.[0];
    if (!file) return;

    setUploadStatus("Uploading & indexing...");
    try {
      const res = await ingestFile(file, uploadAcl, tenantId, userGroups);
      setUploadStatus(
        res.skipped_duplicate
          ? `Skipped duplicate (${res.doc_hash.slice(0, 8)}...)`
          : `Indexed ${res.chunks_created} chunks for "${res.title}"`
      );
      await refreshDocs();
      e.currentTarget.reset();
    } catch (err) {
      setUploadStatus(err instanceof Error ? err.message : "Upload failed");
    }
  }

  async function handleDelete(docId: string) {
    await deleteDocument(docId, tenantId, userGroups);
    await refreshDocs();
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <ShieldCheck size={22} color="#3b82f6" />
          <span>AtlasRAG</span>
          <span className="badge">Local Hybrid + Rerank + ACLs</span>
        </div>

        <div className="controls">
          <label className="muted">
            Tenant:
            <input
              className="input"
              style={{ marginLeft: 6, width: 130 }}
              value={tenantId}
              onChange={(e) => setTenantId(e.target.value)}
            />
          </label>
          <label className="muted">
            ACL Groups:
            <select
              className="select"
              style={{ marginLeft: 6 }}
              value={userGroups}
              onChange={(e) => setUserGroups(e.target.value)}
            >
              <option value="public,engineering">public,engineering</option>
              <option value="public,hr">public,hr</option>
              <option value="public">public only</option>
            </select>
          </label>
        </div>
      </header>

      <nav className="tabs">
        <button
          className={`tab-btn ${tab === "ask" ? "active" : ""}`}
          onClick={() => setTab("ask")}
        >
          <MessageSquare size={16} /> Ask & Verify
        </button>
        <button
          className={`tab-btn ${tab === "inspector" ? "active" : ""}`}
          onClick={() => setTab("inspector")}
        >
          <Activity size={16} /> Retrieval Inspector
        </button>
        <button
          className={`tab-btn ${tab === "corpus" ? "active" : ""}`}
          onClick={() => setTab("corpus")}
        >
          <Database size={16} /> Corpus ({docs.length})
        </button>
      </nav>

      {tab === "ask" && (
        <section className="card">
          <form className="query-form" onSubmit={handleAsk}>
            <input
              className="input query-input"
              placeholder="Ask a question about your authorized enterprise docs..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <button className="btn" type="submit" disabled={queryLoading}>
              <Send size={16} />
              {queryLoading ? "Thinking..." : "Ask"}
            </button>
          </form>

          {queryError && <div className="abstention-banner">{queryError}</div>}

          {lastResponse?.abstained && (
            <div className="abstention-banner">
              <strong>Safe Abstention Triggered:</strong> {lastResponse.abstention_reason}
            </div>
          )}

          {(streamingAnswer || lastResponse) && (
            <div className="answer-box">
              {lastResponse?.answer ?? streamingAnswer}
            </div>
          )}

          {lastResponse && (
            <>
              <div className="timings-bar">
                <span>Embed: {lastResponse.timings.embed_ms}ms</span>
                <span>Hybrid RRF: {lastResponse.timings.retrieve_ms}ms</span>
                <span>Rerank: {lastResponse.timings.rerank_ms}ms</span>
                <span>Generate: {lastResponse.timings.generate_ms}ms</span>
                <span>Total: {lastResponse.timings.total_ms}ms</span>
                <span>
                  Citation Coverage: {Math.round(lastResponse.citation_coverage * 100)}%
                </span>
              </div>

              {lastResponse.citations.length > 0 && (
                <div className="citations-grid">
                  {lastResponse.citations.map((cite) => (
                    <div className="citation-card" key={cite.chunk_id}>
                      <div>
                        <strong>[{cite.index}] {cite.title}</strong>{" "}
                        <span className="muted">(score {cite.score})</span>
                      </div>
                      <div className="muted" style={{ margin: "4px 0" }}>
                        {cite.source_uri}
                        {cite.section_header ? ` • ${cite.section_header}` : ""}
                        {cite.page_number ? ` • p.${cite.page_number}` : ""}
                      </div>
                      <div>{cite.excerpt}</div>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </section>
      )}

      {tab === "inspector" && (
        <section className="card">
          <h3 style={{ marginTop: 0 }}>Retrieval & Reranker Score Breakdown</h3>
          {!lastResponse ? (
            <p className="muted">Run a query in "Ask & Verify" to inspect chunk scores.</p>
          ) : (
            <table className="table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Source</th>
                  <th>RRF</th>
                  <th>Dense</th>
                  <th>Sparse</th>
                  <th>Rerank</th>
                  <th>Excerpt</th>
                </tr>
              </thead>
              <tbody>
                {lastResponse.retrieved_chunks.map((item, idx) => (
                  <tr key={item.chunk.chunk_id}>
                    <td>{idx + 1}</td>
                    <td>{item.chunk.source_uri}</td>
                    <td>{item.rrf_score?.toFixed(4) ?? "-"}</td>
                    <td>{item.dense_score?.toFixed(4) ?? "-"}</td>
                    <td>{item.sparse_score?.toFixed(4) ?? "-"}</td>
                    <td>{item.rerank_score?.toFixed(4) ?? "-"}</td>
                    <td className="muted">{item.chunk.text.slice(0, 140)}...</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      )}

      {tab === "corpus" && (
        <section className="card">
          <h3 style={{ marginTop: 0 }}>Ingest Document (Idempotent SHA-256)</h3>
          <form
            onSubmit={handleUpload}
            style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "center" }}
          >
            <input type="file" name="file" accept=".pdf,.md,.txt,.markdown" className="input" />
            <input
              className="input"
              value={uploadAcl}
              onChange={(e) => setUploadAcl(e.target.value)}
              placeholder="ACL groups (comma-separated)"
            />
            <button className="btn" type="submit">
              <Upload size={16} /> Upload & Index
            </button>
          </form>
          {uploadStatus && <p className="muted">{uploadStatus}</p>}

          <table className="table" style={{ marginTop: 16 }}>
            <thead>
              <tr>
                <th>Title</th>
                <th>Source</th>
                <th>ACL Groups</th>
                <th>Chunks</th>
                <th>SHA-256</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {docs.map((d) => (
                <tr key={d.doc_id}>
                  <td>{d.title}</td>
                  <td className="muted">{d.source_uri}</td>
                  <td>{d.acl_groups.join(", ")}</td>
                  <td>{d.chunk_count}</td>
                  <td className="muted">{d.doc_hash.slice(0, 10)}...</td>
                  <td>
                    <button className="btn-danger" onClick={() => void handleDelete(d.doc_id)}>
                      <Trash2 size={14} />
                    </button>
                  </td>
                </tr>
              ))}
              {docs.length === 0 && (
                <tr>
                  <td colSpan={6} className="muted">
                    No documents indexed for tenant "{tenantId}".
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
}
