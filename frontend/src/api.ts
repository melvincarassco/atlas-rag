import type { DocumentSummary, IngestResult, QueryResponse } from "./types";

const API_BASE = "";

function authHeaders(tenantId: string, userGroups: string): Record<string, string> {
  return {
    "X-Tenant-ID": tenantId,
    "X-User-Groups": userGroups,
  };
}

export async function listDocuments(
  tenantId: string,
  userGroups: string
): Promise<DocumentSummary[]> {
  const res = await fetch(`${API_BASE}/api/v1/documents`, {
    headers: authHeaders(tenantId, userGroups),
  });
  if (!res.ok) throw new Error(`Failed to load documents: ${res.status}`);
  return res.json() as Promise<DocumentSummary[]>;
}

export async function ingestFile(
  file: File,
  aclGroups: string,
  tenantId: string,
  userGroups: string
): Promise<IngestResult> {
  const form = new FormData();
  form.append("file", file);
  form.append("acl_groups", aclGroups);

  const res = await fetch(`${API_BASE}/api/v1/ingest`, {
    method: "POST",
    headers: authHeaders(tenantId, userGroups),
    body: form,
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || `Upload failed: ${res.status}`);
  }
  return res.json() as Promise<IngestResult>;
}

export async function deleteDocument(
  docId: string,
  tenantId: string,
  userGroups: string
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/v1/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
    headers: authHeaders(tenantId, userGroups),
  });
  if (!res.ok) throw new Error(`Delete failed: ${res.status}`);
}

export async function streamQuery(
  query: string,
  tenantId: string,
  userGroups: string,
  onToken: (token: string) => void,
  onMetadata: (meta: QueryResponse) => void
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/v1/query/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...authHeaders(tenantId, userGroups),
    },
    body: JSON.stringify({ query }),
  });

  if (!res.ok || !res.body) {
    throw new Error(`Query failed: ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let currentEvent = "message";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const rawLine of lines) {
      const line = rawLine.trimEnd();
      if (line.startsWith("event:")) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        const payloadStr = line.slice(5).trim();
        if (!payloadStr) continue;
        const parsed = JSON.parse(payloadStr) as Record<string, unknown>;
        if (currentEvent === "token" && typeof parsed.token === "string") {
          onToken(parsed.token);
        } else if (currentEvent === "metadata") {
          onMetadata(parsed as unknown as QueryResponse);
        } else if (currentEvent === "error") {
          throw new Error(String(parsed.detail ?? "Stream error"));
        }
      }
    }
  }
}
