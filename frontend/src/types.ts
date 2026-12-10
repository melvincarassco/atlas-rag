export interface DocumentChunk {
  chunk_id: string;
  doc_id: string;
  doc_hash: string;
  tenant_id: string;
  acl_groups: string[];
  source_uri: string;
  doc_type: string;
  title: string;
  section_header?: string | null;
  page_number?: number | null;
  chunk_index: number;
  text: string;
}

export interface SearchResult {
  chunk: DocumentChunk;
  dense_score?: number | null;
  sparse_score?: number | null;
  rrf_score?: number | null;
  rerank_score?: number | null;
}

export interface Citation {
  index: number;
  chunk_id: string;
  doc_id: string;
  title: string;
  source_uri: string;
  section_header?: string | null;
  page_number?: number | null;
  excerpt: string;
  score: number;
}

export interface StageTimings {
  embed_ms: number;
  retrieve_ms: number;
  rerank_ms: number;
  generate_ms: number;
  total_ms: number;
}

export interface QueryResponse {
  request_id: string;
  query: string;
  tenant_id: string;
  answer: string;
  abstained: boolean;
  abstention_reason?: string | null;
  citations: Citation[];
  citation_coverage: number;
  retrieved_chunks: SearchResult[];
  timings: StageTimings;
}

export interface DocumentSummary {
  doc_id: string;
  doc_hash: string;
  tenant_id: string;
  acl_groups: string[];
  source_uri: string;
  doc_type: string;
  title: string;
  chunk_count: number;
}

export interface IngestResult {
  doc_id: string;
  doc_hash: string;
  title: string;
  source_uri: string;
  tenant_id: string;
  acl_groups: string[];
  chunks_created: number;
  skipped_duplicate: boolean;
}
