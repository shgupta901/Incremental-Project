# KnowledgeHub: project overview

KnowledgeHub is a FastAPI backend for searching synthetic motor-insurance documents, answering questions with cited passages, and supporting preliminary claim assessment and human review. Claim recommendations are not settlement or payment decisions.

## Backend structure

```text
KnowledgeHub/
├── PROJECT_OVERVIEW.md
├── README.md
├── requirements.txt
├── streamlit_app.py
├── frontend/
│   ├── __init__.py
│   ├── api_client.py
│   └── components.py
├── scripts/
│   └── ingest_all.py
├── src/knowledgehub/
│   ├── agents/
│   │   ├── assessment_coordinator.py
│   │   ├── evidence_specialist.py
│   │   ├── llm.py
│   │   ├── policy_specialist.py
│   │   └── supervisor.py
│   ├── api/
│   │   ├── main.py
│   │   └── routes/
│   │       ├── claims.py
│   │       ├── knowledge.py
│   │       └── reviews.py
│   ├── config/
│   ├── ingestion/
│   ├── observability/
│   ├── retrieval/
│   ├── services/
│   │   ├── evaluation.py
│   │   ├── rag_service.py
│   │   ├── retry.py
│   │   └── review_service.py
│   ├── tools/
│   └── workflows/
├── data/
│   ├── evaluation/
│   ├── metadata/
│   ├── raw/
│   └── synthetic_db/
├── storage/
└── notebooks/
```

## Capabilities

| Capability | Implementation |
| --- | --- |
| Document RAG | PDF ingestion and configurable chunking; BM25, dense, or hybrid retrieval; optional metadata filters; conversational answers with citations. |
| Claim lookup and evidence | API endpoints expose claim records and associated evidence files. |
| Preliminary assessment | A 4-agent supervisor LangGraph workflow (Supervisor, Policy Specialist, Evidence Specialist, Assessment Coordinator) orchestrates deterministic claim-lookup and repair-estimate services to save preliminary reports and checkpoints. |
| Human review | Routes submit saved reports, list review cases, and record reviewer decisions with remarks and audit events. |
| Retrieval evaluation | Notebooks and the evaluation service compare retrieval quality and generated answers against the golden question set. |

## Frontend and API usage

Run FastAPI using the command in [README.md](README.md) and explore the endpoints at `/docs`, or launch the Streamlit workbench with `python -m streamlit run streamlit_app.py`. `POST /knowledge/query` (also available at `POST /conversation`) is the conversational RAG endpoint. Use BM25 passage-only search for an initial run without a Gemini key or vector index. Dense and hybrid retrieval require an index; generated answers require Gemini. Claim assessment and review remain available through both the Streamlit UI and API routes.
