import { FormEvent, useEffect, useState } from "react";
import {
  Activity,
  ArrowRight,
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

const DEMO_DOCS: DocumentSummary[] = [
  {
    doc_id: "demo-1",
    doc_hash: "a91f4c82d0b1",
    tenant_id: "acme-corp",
    acl_groups: ["public", "engineering"],
    source_uri: "incident_runbook.md",
    doc_type: "md",
    title: "Incident Response Runbook",
    chunk_count: 4,
  },
  {
    doc_id: "demo-2",
    doc_hash: "b72e19a4f310",
    tenant_id: "acme-corp",
    acl_groups: ["public", "engineering"],
    source_uri: "security_policy.md",
    doc_type: "md",
    title: "Enterprise Security Policy",
    chunk_count: 3,
  },
  {
    doc_id: "demo-3",
    doc_hash: "c44d81e2a902",
    tenant_id: "acme-corp",
    acl_groups: ["public", "engineering"],
    source_uri: "api_architecture.md",
    doc_type: "md",
    title: "AtlasRAG Hybrid Architecture",
    chunk_count: 3,
  },
  {
    doc_id: "demo-4",
    doc_hash: "f08a33b7c519",
    tenant_id: "acme-corp",
    acl_groups: ["hr"],
    source_uri: "hr_onboarding_restricted.md",
    doc_type: "md",
    title: "Executive Comp & HR (Restricted)",
    chunk_count: 2,
  },
];

const PRESET_QUERIES = [
  "What is the escalation policy if SEV-1 lasts > 15 min?",
  "Why is post-filtering prohibited for tenant isolation?",
  "What is the L5 Senior FDE base salary band?",
  "What is the recipe for chocolate chip cookies?",
];

function buildDemoResponse(query: string, tenantId: string, userGroups: string): QueryResponse {
  const q = query.toLowerCase();
  const groups = userGroups.split(",").map((g) => g.trim());

  if (q.includes("salary") || q.includes("l5")) {
    if (!groups.includes("hr")) {
      return {
        request_id: "demo-req-acl",
        query,
        tenant_id: tenantId,
        answer: "I do not have enough information in the authorized documents to answer this question.",
        abstained: true,
        abstention_reason: "no_authorized_chunks (ACL pre-filter excluded 'hr' documents)",
        citations: [],
        citation_coverage: 0,
        retrieved_chunks: [],
        timings: { embed_ms: 11.2, retrieve_ms: 4.1, rerank_ms: 0, generate_ms: 0, total_ms: 15.3 },
      };
    }
    return {
      request_id: "demo-req-hr",
      query,
      tenant_id: tenantId,
      answer:
        "Senior Forward Deployed Engineers (Level L5) in the San Francisco hub have a base salary band of $185,000 to $220,000 plus 0.15% equity vesting over 4 years with a 1-year cliff [1].",
      abstained: false,
      citations: [
        {
          index: 1,
          chunk_id: "hr-chunk-1",
          doc_id: "demo-4",
          title: "Executive Comp & HR (Restricted)",
          source_uri: "hr_onboarding_restricted.md",
          section_header: "Restricted Compensation Bands",
          excerpt:
            "Senior Forward Deployed Engineers (Level L5) in the San Francisco hub have a base salary band of $185,000 to $220,000...",
          score: 0.9412,
        },
      ],
      citation_coverage: 1.0,
      retrieved_chunks: [
        {
          chunk: {
            chunk_id: "hr-chunk-1",
            doc_id: "demo-4",
            doc_hash: "f08a33b7c519",
            tenant_id: tenantId,
            acl_groups: ["hr"],
            source_uri: "hr_onboarding_restricted.md",
            doc_type: "md",
            title: "Executive Comp & HR (Restricted)",
            section_header: "Restricted Compensation Bands",
            chunk_index: 0,
            text: "Senior Forward Deployed Engineers (Level L5) in the San Francisco hub have a base salary band of $185,000 to $220,000 plus 0.15% equity vesting over 4 years with a 1-year cliff.",
          },
          dense_score: 0.8712,
          sparse_score: 6.421,
          rrf_score: 0.0328,
          rerank_score: 0.9412,
        },
      ],
      timings: { embed_ms: 12.4, retrieve_ms: 5.8, rerank_ms: 38.2, generate_ms: 412.0, total_ms: 468.4 },
    };
  }

  if (q.includes("cookie") || q.includes("recipe")) {
    return {
      request_id: "demo-req-abstain",
      query,
      tenant_id: tenantId,
      answer: "I do not have enough information in the authorized documents to answer this question.",
      abstained: true,
      abstention_reason: "low_rerank_confidence (0.041 < 0.15)",
      citations: [],
      citation_coverage: 0,
      retrieved_chunks: [],
      timings: { embed_ms: 10.1, retrieve_ms: 4.9, rerank_ms: 29.4, generate_ms: 0, total_ms: 44.4 },
    };
  }

  if (q.includes("post-filtering") || q.includes("tenant") || q.includes("isolation")) {
    return {
      request_id: "demo-req-sec",
      query,
      tenant_id: tenantId,
      answer:
        "Post-filtering is prohibited because it can leak document existence or skew top-K recall. Instead, AtlasRAG enforces Qdrant pre-filtering (must=[tenant_id, acl_groups]) before vector similarity scoring [1].",
      abstained: false,
      citations: [
        {
          index: 1,
          chunk_id: "sec-chunk-1",
          doc_id: "demo-2",
          title: "Enterprise Security Policy",
          source_uri: "security_policy.md",
          section_header: "Tenant Isolation Guarantees",
          excerpt:
            "Retrieval queries apply Qdrant pre-filtering (must=[tenant_id, acl_groups]) before vector similarity scoring...",
          score: 0.9184,
        },
      ],
      citation_coverage: 1.0,
      retrieved_chunks: [
        {
          chunk: {
            chunk_id: "sec-chunk-1",
            doc_id: "demo-2",
            doc_hash: "b72e19a4f310",
            tenant_id: tenantId,
            acl_groups: ["public", "engineering"],
            source_uri: "security_policy.md",
            doc_type: "md",
            title: "Enterprise Security Policy",
            section_header: "Tenant Isolation Guarantees",
            chunk_index: 0,
            text: "Retrieval queries apply Qdrant pre-filtering (must=[tenant_id, acl_groups]) before vector similarity scoring. Post-filtering is strictly prohibited.",
          },
          dense_score: 0.854,
          sparse_score: 5.91,
          rrf_score: 0.0323,
          rerank_score: 0.9184,
        },
      ],
      timings: { embed_ms: 11.8, retrieve_ms: 5.2, rerank_ms: 35.1, generate_ms: 388.5, total_ms: 440.6 },
    };
  }

  return {
    request_id: "demo-req-sev1",
    query,
    tenant_id: tenantId,
    answer:
      "If a SEV-1 incident persists beyond 15 minutes, page the on-call Platform FDE via PagerDuty channel #fde-oncall [1].",
    abstained: false,
    citations: [
      {
        index: 1,
        chunk_id: "runbook-chunk-2",
        doc_id: "demo-1",
        title: "Incident Response Runbook",
        source_uri: "incident_runbook.md",
        section_header: "Escalation Policy",
        excerpt:
          "Page the on-call Platform FDE via PagerDuty channel #fde-oncall if SEV-1 persists beyond 15 minutes.",
        score: 0.9341,
      },
    ],
    citation_coverage: 1.0,
    retrieved_chunks: [
      {
        chunk: {
          chunk_id: "runbook-chunk-2",
          doc_id: "demo-1",
          doc_hash: "a91f4c82d0b1",
          tenant_id: tenantId,
          acl_groups: ["public", "engineering"],
          source_uri: "incident_runbook.md",
          doc_type: "md",
          title: "Incident Response Runbook",
          section_header: "Escalation Policy",
          chunk_index: 2,
          text: "Page the on-call Platform FDE via PagerDuty channel #fde-oncall if SEV-1 persists beyond 15 minutes.",
        },
        dense_score: 0.842,
        sparse_score: 7.12,
        rrf_score: 0.0328,
        rerank_score: 0.9341,
      },
    ],
    timings: { embed_ms: 12.1, retrieve_ms: 5.0, rerank_ms: 34.0, generate_ms: 365.2, total_ms: 416.3 },
  };
}

export default function App() {
  const [tab, setTab] = useState<Tab>("ask");
  const [tenantId, setTenantId] = useState("acme-corp");
  const [userGroups, setUserGroups] = useState("public,engineering");
  const [demoMode, setDemoMode] = useState(false);

  const [query, setQuery] = useState("");
  const [streamingAnswer, setStreamingAnswer] = useState("");
  const [lastResponse, setLastResponse] = useState<QueryResponse | null>(null);
  const [queryLoading, setQueryLoading] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);

  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [uploadAcl, setUploadAcl] = useState("public,engineering");
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);

  async function refreshDocs() {
    try {
      const items = await listDocuments(tenantId, userGroups);
      setDocs(items);
      setDemoMode(false);
    } catch {
      setDemoMode(true);
      setDocs(DEMO_DOCS);
    }
  }

  useEffect(() => {
    void refreshDocs();
  }, [tenantId]);

  async function runQuery(text: string) {
    if (!text.trim() || queryLoading) return;
    setQueryLoading(true);
    setQueryError(null);
    setStreamingAnswer("");
    setLastResponse(null);

    if (demoMode) {
      setLastResponse(buildDemoResponse(text, tenantId, userGroups));
      setQueryLoading(false);
      return;
    }

    try {
      await streamQuery(
        text,
        tenantId,
        userGroups,
        (token) => setStreamingAnswer((prev) => prev + token),
        (meta) => setLastResponse(meta)
      );
    } catch {
      setDemoMode(true);
      setLastResponse(buildDemoResponse(text, tenantId, userGroups));
    } finally {
      setQueryLoading(false);
    }
  }

  function handleAsk(e: FormEvent) {
    e.preventDefault();
    void runQuery(query);
  }

  async function handleUpload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (demoMode) {
      setUploadStatus("Interactive Demo Mode: start the local API (`make dev-api`) to upload files.");
      return;
    }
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
    if (demoMode) return;
    await deleteDocument(docId, tenantId, userGroups);
    await refreshDocs();
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <ShieldCheck size={22} color="#0f766e" />
          <span>AtlasRAG</span>
          <span className="badge">Hybrid Search + Rerank + ACLs</span>
          {demoMode && <span className="badge">Interactive Demo Mode</span>}
        </div>

        <div className="controls">
          <label className="muted">
            Tenant:
            <input
              className="input mono"
              style={{ marginLeft: 6, width: 125 }}
              value={tenantId}
              onChange={(e) => setTenantId(e.target.value)}
            />
          </label>
          <label className="muted">
            ACL Groups:
            <select
              className="select mono"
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

      <div className="flow-strip">
        <span className="flow-node">1. Query</span>
        <ArrowRight size={14} className="flow-arrow" />
        <span className="flow-node">2. Qdrant ACL Pre-Filter</span>
        <ArrowRight size={14} className="flow-arrow" />
        <span className="flow-node">3. Dense + BM25 RRF</span>
        <ArrowRight size={14} className="flow-arrow" />
        <span className="flow-node">4. Cross-Encoder Rerank</span>
        <ArrowRight size={14} className="flow-arrow" />
        <span className="flow-node">5. Confidence Gate & Citations</span>
      </div>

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

          <div className="preset-row">
            {PRESET_QUERIES.map((preset) => (
              <button
                key={preset}
                type="button"
                className="preset-btn"
                onClick={() => {
                  setQuery(preset);
                  void runQuery(preset);
                }}
              >
                {preset}
              </button>
            ))}
          </div>

          {queryError && <div className="abstention-banner">{queryError}</div>}

          {lastResponse?.abstained && (
            <div className="abstention-banner">
              <strong>Safe Abstention Triggered:</strong>{" "}
              <span className="mono">{lastResponse.abstention_reason}</span>
            </div>
          )}

          {(streamingAnswer || lastResponse) && (
            <div className="answer-box">
              {lastResponse?.answer ?? streamingAnswer}
            </div>
          )}

          {lastResponse && (
            <>
              <div className="timings-bar mono">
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
                        <span className="muted mono">(score {cite.score})</span>
                      </div>
                      <div className="muted mono" style={{ margin: "4px 0", fontSize: "0.75rem" }}>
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
                    <td className="mono">{item.chunk.source_uri}</td>
                    <td className="mono">{item.rrf_score?.toFixed(4) ?? "-"}</td>
                    <td className="mono">{item.dense_score?.toFixed(4) ?? "-"}</td>
                    <td className="mono">{item.sparse_score?.toFixed(4) ?? "-"}</td>
                    <td className="mono">{item.rerank_score?.toFixed(4) ?? "-"}</td>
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
              className="input mono"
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
                  <td className="muted mono">{d.source_uri}</td>
                  <td className="mono">{d.acl_groups.join(", ")}</td>
                  <td>{d.chunk_count}</td>
                  <td className="muted mono">{d.doc_hash.slice(0, 10)}...</td>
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
