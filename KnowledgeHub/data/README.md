# KnowledgeHub Synthetic Data Pack

This pack supplies the source material and structured records needed for the nine-day KnowledgeHub RAG + Agents project.

## Contents

- `raw/policies/`: 6 policy PDFs and matching TXT mirrors.
- `raw/sops/`: 5 SOP PDFs and matching TXT mirrors.
- `raw/historical_claims/`: 8 historical case PDFs and matching TXT mirrors.
- `synthetic_db/claims.json`: 10 synthetic claim records.
- `synthetic_db/policies.json`: matching synthetic policy schedule records.
- `synthetic_db/rate_card.json`: deterministic repair estimate rates.
- `synthetic_db/coverage_rules.json`: sample deterministic coverage decision rules.
- `evaluation/rag_golden_questions.json`: 20 RAG evaluation questions with expected sources/facts.
- `evaluation/tool_test_cases.json`: tool test cases.
- `agent_scenarios/claim_workflow_scenarios.json`: 8 end-to-end agent routing scenarios.
- `metadata/dataset_manifest.json`: source group metadata.
- `metadata/document_metadata.json`: per-document PDF paths, IDs, and retrieval metadata.

## How to use it

1. Run `python scripts/ingest_all.py` from the project directory to index PDFs only. The catalog's `rag_documents/` prefix maps to this project's `data/raw/` directory. TXT mirrors are for inspection and extraction debugging.
2. The loader copies catalog metadata and the 1-based PDF page number onto each chunk. Null dates are left unset. Retrieval does not restrict documents by user role.
3. Use `evaluation/` and `agent_scenarios/` for regression checks. The structured JSON in `synthetic_db/` is read by the deterministic claim tools, not indexed as RAG documents.

## Important scenario notes

- `CLM-1004` is the main demo claim: active comprehensive schedule, front-bumper damage, some evidence present, review still required.
- `CLM-1005` has an incident outside the policy period.
- `CLM-1003` is missing close-up photographs.
- `CLM-1002` has own-vehicle damage under a third-party-only policy.
- `CLM-1007` has a cancellation date before the incident.
- `CLM-1008` is a theft case missing key documents.
- `CLM-1009` describes standalone engine failure without an accidental event.
- `CLM-1010` is a fire case with incomplete supporting evidence.

The policy tool should return `needs_review` when evidence is incomplete or a case is ambiguous. Never automatically approve, reject or settle a claim. The human-review stage is mandatory.

## Synthetic data notice

All names, identifiers, policies, rules, events and amounts are fictional. This is an educational prototype dataset, not legal advice, insurance wording for sale, an insurer's operating procedure or a real claims dataset.
