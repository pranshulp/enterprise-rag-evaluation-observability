# Enterprise RAG Evaluation and Observability

A local, dependency-free demo of the parts enterprise knowledge assistants
need beyond a chat box: hybrid retrieval, reranking, cited answers,
guardrails, evaluation with a regression gate, tracing, metrics and
deployment manifests.

> **Honesty note:** the default answer mode is local and extractive. It
> selects sentences from retrieved chunks and cites them. No hosted LLM is
> called, no API key is required, and this is not a claim of production LLM
> deployment. The "dense" vectors are signed feature-hashing vectors built
> locally, not a trained neural embedding model. Sample documents are
> self-written; no private or company data is included.

![Architecture](docs/architecture.svg)

```mermaid
flowchart LR
  A[Enterprise documents] --> B[Chunking]
  B --> G{Injection guardrail}
  G -- flagged --> X[Exclude chunk]
  G -- clean --> C[BM25 + TF-IDF + hashing embeddings]
  Q[Query] --> P[PII redaction] --> E[Query expansion]
  E --> C
  C --> F[Weighted fusion] --> R[Reranking]
  R --> D{Evidence strong enough?}
  D -- yes --> V[Cited answer + citation verification]
  D -- no --> S[Refuse instead of guessing]
  V --> H[Trace · metrics · cache]
  S --> H
  R --> I[Eval: recall · MRR · grounding · gate]
```

## Scenario

Large organisations hold operational knowledge in policies, procedures and
guidance documents. A useful assistant must show its sources, refuse when
evidence is missing, resist injected instructions in documents and
queries, and let engineers measure whether retrieval and answers are
getting better or worse — in CI, not by eyeballing a demo.

The sample corpus (11 self-written documents) covers maintenance approval,
knowledge-assistant governance, public-service document workflow, warehouse
KPIs, vendor access, incident response, data retention, procurement, HR
onboarding, IT security and finance approvals. Several documents are
deliberate hard negatives for each other: finance, procurement and
maintenance all have different approval thresholds, and supplier
onboarding is not system access.

## What is implemented

Retrieval and answers:

- Markdown loading, sentence-aware chunking with overlap, light stemming.
- Hybrid retrieval: BM25 (0.40) + TF-IDF cosine (0.35) + dense-style
  signed hashing embeddings over tokens/bigrams/char-trigrams (0.25),
  fused into one score; weights are configurable.
- Query rewriting/expansion: abbreviation and synonym expansion
  (MFA, KPI, PO, HR, SLA, vendor/supplier, …) before retrieval.
- Reranking stage over the candidate pool: fused score + best-sentence
  coverage of the original question + title overlap + exact-phrase bonus.
- Extractive cited answers behind a provider abstraction, so a dense
  embedding or hosted-LLM provider can be added behind the same interface.
- Citation verification: every answer sentence must be supported by a
  cited chunk, otherwise the answer degrades to a refusal.
- Refusal guardrail with a calibrated score threshold (see results).

Guardrails and operational controls:

- PII redaction (email, phone, Luhn-valid card-like numbers, IBAN) applied
  to queries, answers, retrieved text, traces and logs.
- Prompt-injection / document-instruction guardrail: injection-style
  queries are refused and flagged; flagged document chunks are excluded
  from the index at load time and counted.
- Response cache with TTL + LRU bound, hit/miss counters and hit rate.
- Per-client token-bucket rate limiting (HTTP 429 with `Retry-After`).
- Cost and latency budgets: exceeding either returns an explicit
  budget-exceeded refusal instead of silently spending.
- Optional API-key auth via `RAG_API_KEY` (off by default; `/health` and
  `/ready` stay open for probes).
- Structured JSON logging with trace/request IDs, JSONL audit traces,
  Prometheus-style `/metrics`, graceful JSON errors.

Evaluation:

- 32-question eval set: 26 answerable (including hard negatives and
  abbreviation queries) and 6 unanswerable.
- Metrics: Recall@k, MRR, keyword coverage, citation precision, grounding
  score, refusal accuracy, latency and estimated cost.
- Regression gate (`config/eval_gate.json`): `rag_eval gate` exits
  non-zero when any metric drops below its threshold; CI runs it.

Deployment:

- `Dockerfile` (non-root, healthcheck), `docker-compose.yml`,
  `k8s/` manifests (Deployment, Service, ConfigMap, example Secret with
  no real secret, liveness/readiness probes, resource requests/limits,
  HPA), GitHub Actions CI (tests + eval gate + YAML validation), and a
  stdlib load/smoke script.

## Measured sample results

Command: `PYTHONPATH=src python3 -m rag_eval report`

| Metric | Result |
| --- | ---: |
| Documents / chunks | 11 / 17 |
| Evaluation questions | 32 (26 answerable, 6 unanswerable) |
| Recall@3 | 1.0000 |
| MRR | 0.9808 |
| Keyword coverage | 0.9808 |
| Citation precision | 0.9615 |
| Grounding score | 1.0000 |
| Refusal accuracy | 1.0000 |
| Mean latency | ≈4 ms per query on the dev machine (varies by run) |
| Estimated hosted-model cost | USD 0.00 (local mode) |

Not perfect, on purpose: MRR is below 1 because the supplier-onboarding
question ranks the vendor-access document first (procurement is second);
citation precision is below 1 because two answers also cite a
similar-but-wrong approval/incident document; keyword coverage misses
"cite" in one governance answer. The refusal threshold (0.30) was
calibrated on this set: answerable top scores were ≥0.41 and
unanswerable ≤0.27. These numbers only show the self-written sample
behaves as designed — they are not evidence of performance on a real
enterprise corpus, which needs human relevance labels, access-control
cases, document updates and adversarial questions at much larger scale.

## Quick start

Requires Python 3.11+. No third-party runtime dependencies or API keys.

```bash
git clone <repository-url>
cd rag-evaluation-observability

PYTHONPATH=src python3 -m rag_eval query \
  "When does maintenance work require human approval?"

PYTHONPATH=src python3 -m rag_eval eval
PYTHONPATH=src python3 -m rag_eval report
PYTHONPATH=src python3 -m rag_eval gate   # exit 1 on regression
python3 -m unittest discover -s tests -v
```

Configuration lives in `config/settings.json` (weights, threshold, cache,
rate limit, budgets) with environment overrides such as `RAG_MIN_SCORE`,
`RAG_CACHE_TTL_SECONDS`, `RAG_RATE_LIMIT_CAPACITY`,
`RAG_LATENCY_BUDGET_MS`, `RAG_COST_BUDGET_USD_PER_QUERY` and the optional
`RAG_API_KEY`. Gate thresholds live in `config/eval_gate.json`.

## HTTP API

```bash
PYTHONPATH=src python3 -m rag_eval serve --port 8001
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/ready
curl http://127.0.0.1:8001/metrics
curl -X POST http://127.0.0.1:8001/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What MFA rules apply to administrators?"}'
curl http://127.0.0.1:8001/eval
python3 scripts/load_smoke.py --requests 60 --concurrency 6
```

With `RAG_API_KEY` set, `/query`, `/eval` and `/metrics` require
`X-API-Key: <key>` or `Authorization: Bearer <key>`.

## Docker and Kubernetes

```bash
docker build -t rag-evaluation-observability .
docker run --rm -p 8001:8001 rag-evaluation-observability
# or
docker compose up --build

kubectl apply -k k8s/
kubectl create secret generic rag-eval-secret \
  --from-literal=RAG_API_KEY='<value>'   # only to enable auth
```

## Folder structure

```text
rag-evaluation-observability/
├── .github/workflows/ci.yml      # tests + eval gate + YAML checks
├── config/
│   ├── eval_gate.json            # regression thresholds
│   └── settings.json             # weights, budgets, cache, limits
├── data/
│   ├── eval_questions.json       # 32 questions incl. hard negatives
│   └── sample_docs/              # 11 self-written sample documents
├── docs/
│   ├── architecture.svg
│   ├── medium-article.md         # v1 draft, not published
│   └── medium-article-v2-update.md
├── k8s/                          # deployment, service, configmap,
│                                 # secret example, HPA, kustomization
├── reports/                      # generated metrics/dashboard/traces
├── scripts/load_smoke.py
├── src/rag_eval/
│   ├── api.py                    # /health /ready /metrics /query /eval
│   ├── cli.py                    # query/eval/report/gate/serve
│   ├── config.py                 # settings + gate thresholds
│   ├── documents.py              # loading and chunking
│   ├── embeddings.py             # TF-IDF vectors, tokenize/stem
│   ├── evaluation.py             # metrics + regression gate
│   ├── guardrails.py             # PII redaction, injection checks
│   ├── ops.py                    # cache, rate limit, metrics, JSON logs
│   ├── providers.py              # extractive provider abstraction
│   ├── report.py                 # HTML dashboard
│   ├── retrieval.py              # BM25, hashing embeddings, hybrid, rerank
│   ├── service.py                # query orchestration
│   ├── tracing.py                # latency/token/cost traces
│   └── verification.py           # citation verification
├── tests/                        # test_rag_eval.py, test_v2.py
├── docker-compose.yml
├── Dockerfile
├── LICENSE
├── pyproject.toml
└── README.md
```

## Limitations

- Hashing embeddings are lexical, not semantic; a trained dense model
  will handle paraphrases this misses. They sit behind the same interface.
- Extractive answers are safe and cited, but less fluent than LLM
  synthesis. Keyword coverage is a proxy, not a semantic quality judge.
- Guardrails are transparent pattern checks, not complete PII/injection
  coverage. No per-user access control, document versioning, feedback
  loop or multi-tenant isolation is implemented.
- Cache, rate limiting and metrics are in-process; a multi-replica
  deployment needs shared state (e.g. Redis) and real metrics scraping.
- Token counts are estimates; hosted-provider billing must use provider
  usage data in production.

## Production scaling path (roadmap, not implemented)

1. Swap hashing vectors for dense embeddings + a vector database; keep
   hybrid lexical + semantic retrieval for exact policy terms.
2. Document connectors, incremental indexing, versioning and deletion.
3. Per-user/per-group access control enforced before retrieval.
4. LLM provider behind the existing abstraction, with the citation
   verification already in place as the unsupported-claim gate.
5. Human-labelled relevance, adversarial and freshness evals; keep the
   regression gate in CI as thresholds tighten.
6. OpenTelemetry traces and dashboards for latency, cost, refusal rate
   and citation quality by document collection.

## Suggested GitHub metadata

- **Repository:** `enterprise-rag-evaluation-observability`
- **Description:** Enterprise RAG demo with hybrid retrieval, reranking,
  guardrails, evaluation gate and observability — runs locally, no keys.
- **Topics:** `rag`, `llm`, `evaluation`, `observability`, `enterprise-ai`,
  `python`, `guardrails`, `kubernetes`

## Licence

MIT. Sample documents were written for this project.
