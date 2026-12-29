# Enterprise RAG Evaluation and Observability

A local, dependency-free demo of the parts enterprise knowledge assistants
need beyond a chat box: document ingestion, retrieval, cited answers,
unsupported-answer guardrails, evaluation, tracing and latency/cost
observability.

> **Honesty note:** the default answer mode is local and extractive. It
> selects sentences from retrieved chunks and cites them. No hosted LLM is
> called, no API key is required, and this is not a claim of production LLM
> deployment. Sample documents are self-written; no private or company data
> is included.

![Architecture](docs/architecture.svg)

```mermaid
flowchart LR
  A[Enterprise documents<br/>policies · workflows · guidance] --> B[Chunking]
  B --> C[Local TF-IDF vectors]
  C --> D[Top-k retrieval]
  D --> E{Evidence strong enough?}
  E -- yes --> F[Cited extractive answer]
  E -- no --> G[Refuse instead of guessing]
  F --> H[Trace: latency · tokens · cost]
  G --> H
  D --> I[Evaluation: recall · MRR · citation precision]
```

## Scenario

Large organisations and public-sector teams hold operational knowledge in
policies, procedures and guidance documents. A useful assistant must do more
than produce fluent text: it must show its sources, refuse when evidence is
missing, and let engineers measure whether retrieval and answers are getting
better or worse.

The sample corpus covers maintenance approval, knowledge-assistant
governance, public-service document workflow, warehouse KPIs and vendor
access. These are illustrative self-written documents, not material from any
employer or public body.

## What is implemented

- Markdown document loading and sentence-aware chunking with overlap.
- Local sparse TF-IDF vectors and cosine-similarity search.
  These are lexical vectors, not neural embeddings.
- Extractive answers composed only from retrieved sentences, with chunk
  citations such as `[maintenance-approval-policy:1]`.
- Guardrail: weak retrieval or no sentence overlap returns an explicit
  insufficient-evidence refusal.
- Provider abstraction, so a dense-embedding or hosted-LLM provider can be
  added behind the same interface later.
- Evaluation set with answerable and unanswerable questions.
- Metrics: Recall@k, MRR, expected-keyword coverage, citation precision and
  refusal accuracy.
- Observability trace per query: trace ID, timestamp, retrieved chunks,
  scores, citations, refusal flag, latency, token estimates and estimated
  cost. Local mode costs USD 0.
- CLI, HTTP API, static HTML dashboard, Docker image and unit tests.

## Measured sample results

Command: `PYTHONPATH=src python3 -m rag_eval report`

| Metric | Result |
| --- | ---: |
| Documents | 5 |
| Chunks | 5 |
| Evaluation questions | 6 |
| Recall@3 | 1.0000 |
| MRR | 1.0000 |
| Keyword coverage | 1.0000 |
| Citation precision | 1.0000 |
| Refusal accuracy | 1.0000 |
| Mean latency in that run | 0.1413 ms |
| Estimated hosted-model cost | USD 0.00 |

These perfect scores only show that the tiny, self-written sample set behaves
as designed. They are not evidence of performance on a real enterprise
corpus. A credible production evaluation needs many more questions, hard
negatives, document updates, access-control cases and human relevance labels.

## Quick start

Requires Python 3.11+. No third-party runtime dependencies or API keys.

```bash
git clone <repository-url>
cd rag-evaluation-observability

PYTHONPATH=src python3 -m rag_eval query \
  "When does maintenance work require human approval?"

PYTHONPATH=src python3 -m rag_eval eval
PYTHONPATH=src python3 -m rag_eval report
python3 -m unittest discover -s tests -v
```

The report command writes:

- `reports/metrics.json`
- `reports/dashboard.html`
- `reports/traces.jsonl` (audit traces; ignored by Git by default)

Optional editable install:

```bash
python3 -m pip install -e .
rag-eval eval
```

## HTTP API

```bash
PYTHONPATH=src python3 -m rag_eval serve --port 8001
curl http://127.0.0.1:8001/health
curl -X POST http://127.0.0.1:8001/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What should a knowledge assistant do when evidence is weak?"}'
curl http://127.0.0.1:8001/eval
```

## Docker

```bash
docker build -t rag-evaluation-observability .
docker run --rm -p 8001:8001 rag-evaluation-observability
curl http://127.0.0.1:8001/health
```

## Folder structure

```text
rag-evaluation-observability/
├── data/
│   ├── eval_questions.json
│   └── sample_docs/              # self-written sample corpus
├── docs/
│   ├── architecture.svg
│   └── medium-article.md         # draft, not published
├── reports/
│   ├── dashboard.html            # generated
│   ├── metrics.json              # generated/sample result
│   └── traces.jsonl              # generated audit log
├── src/rag_eval/
│   ├── api.py
│   ├── cli.py
│   ├── documents.py              # loading and chunking
│   ├── embeddings.py             # local TF-IDF vectors/search
│   ├── evaluation.py             # retrieval/answer/refusal metrics
│   ├── providers.py              # extractive provider abstraction
│   ├── report.py                 # HTML dashboard
│   ├── service.py                # query orchestration
│   └── tracing.py                # latency/token/cost traces
├── tests/
│   └── test_rag_eval.py
├── Dockerfile
├── LICENSE
├── pyproject.toml
└── README.md
```

## Domain relevance

This project is designed to demonstrate transferable skills for:

- **Enterprise LLM platforms:** retrieval, citations, guardrails, provider
  abstraction and cost/latency observability.
- **Applied AI consulting:** turning a document-workflow problem into a
  measurable pilot with evaluation and auditability.
- **Government/enterprise analytics:** governed knowledge access over
  operational documents, with refusal and traceability.

It does not imply affiliation with any company.

## Limitations

- TF-IDF is lexical; it will miss paraphrases that dense embeddings handle.
- Extractive answers are safe and cited, but less fluent than LLM synthesis.
- Keyword coverage is a simple proxy, not a semantic answer-quality judge.
- No access control, document versioning, PII redaction, feedback loop or
  multi-tenant isolation is implemented.
- Token counts are estimates; hosted-provider billing must use provider usage
  data in production.

## Production scaling path (roadmap, not implemented)

1. Replace TF-IDF with dense embeddings and a vector database; keep hybrid
   lexical + semantic retrieval for exact policy terms.
2. Add document connectors, incremental indexing, versioning and deletion.
3. Enforce per-user/per-group access control before retrieval.
4. Add an LLM provider behind the existing abstraction, with citation
   verification and unsupported-claim checks.
5. Expand evaluation with human-labelled relevance, adversarial questions,
   freshness tests and regression gates in CI.
6. Export traces to OpenTelemetry/logging infrastructure and dashboard
   latency, cost, refusal rate and citation quality by document collection.

## Suggested GitHub metadata

- **Repository:** `rag-evaluation-observability`
- **Description:** Enterprise RAG demo with cited extractive answers,
  guardrails, evaluation metrics and latency/cost tracing — runs locally.
- **Topics:** `rag`, `llm`, `evaluation`, `observability`, `enterprise-ai`,
  `python`, `guardrails`

## Licence

MIT. Sample documents were written for this project.
