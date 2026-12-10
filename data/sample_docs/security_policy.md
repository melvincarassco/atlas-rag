# Enterprise Security & Multi-Tenant Isolation Policy

## Tenant Isolation Guarantees
Every document chunk indexed into AtlasRAG MUST carry `tenant_id` and `acl_groups` metadata fields.
Retrieval queries apply Qdrant pre-filtering (`must=[tenant_id, acl_groups]`) before vector similarity scoring. Post-filtering is strictly prohibited because it can leak existence or skew top-K recall.

## Secret & PII Handling
- Never log raw document payloads in production JSON logs.
- All external LLM calls are disabled in air-gapped deployments; inference runs exclusively against local Ollama endpoints (`127.0.0.1:11434`).
- Prompt-injection guardrails reject queries attempting to override system instructions or exfiltrate system prompts.
