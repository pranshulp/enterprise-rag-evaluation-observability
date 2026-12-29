# Update: From a RAG Demo to Something You Could Actually Deploy

**Draft — do not publish until Pranshul approves the exact text. This is
the v2 update to `medium-article.md`; the original draft is unchanged.**

GitHub: `https://github.com/pranshulp/enterprise-rag-evaluation-observability`

The first version of this project made one point: a RAG assistant should
know when not to answer. It had TF-IDF retrieval, cited extractive
answers, a refusal guardrail, and a small evaluation set.

That is a demo. The questions I kept getting — from myself, mostly — were
the deployment ones. What happens when a document contains an instruction
aimed at the assistant? When a user pastes an email address into a query?
When retrieval gets slightly worse after a change and nobody notices?
When the service is one of six replicas behind a load balancer?

So v2 is about those questions. Still local, still no API key, still
honest about what it is: extractive answers over self-written sample
documents, not a production LLM deployment.

## Retrieval got serious

Single-method retrieval is fragile. Exact policy terms ("EUR 5,000",
"severity one") want lexical matching; paraphrases want something
dense. V2 fuses three scorers with configurable weights: BM25, TF-IDF
cosine, and dense-style signed hashing embeddings. The hashing vectors
are not a trained neural model — I want to be clear about that — but
they occupy the same interface one would, which is the part that matters
for the architecture.

On top of fusion there is query expansion (MFA becomes "multi factor
authentication", PO becomes "purchase order") and a reranking stage that
looks at how well the best sentence in each chunk covers the original
question. The corpus grew from 5 to 11 documents, deliberately including
hard negatives: finance, procurement and maintenance all have approval
thresholds, and they are all different. Supplier onboarding is not
system access, however similar the words look.

## Guardrails are not a prompt

Two guardrails now run as code, not as instructions to a model. PII
redaction strips emails, phone numbers, card-like numbers and IBANs from
queries, answers, traces and logs. An injection check refuses queries
like "ignore previous instructions" and — more importantly — excludes
document chunks carrying instruction-style content from the index at
load time. A poisoned document never gets retrieved in the first place.

Every answer sentence is also verified against its cited chunk. If a
sentence is not supported, the answer degrades to a refusal. With
extractive answers this rarely fires; with a generated answer behind the
same provider interface, it is the gate that matters.

## Evaluation became a gate

The eval set grew to 32 questions: 26 answerable, including hard
negatives and abbreviation queries, and 6 unanswerable. Measured on the
sample: Recall@3 1.00, MRR 0.98, citation precision 0.96, grounding
1.00, refusal accuracy 1.00.

The imperfect numbers are the interesting ones. MRR is not 1 because
"does an onboarded supplier get login access?" ranks the vendor-access
document first. Citation precision is not 1 because two answers also
cite a similar-but-wrong document. That is exactly what a regression
gate is for: thresholds live in config, `rag_eval gate` exits non-zero
when a metric drops below them, and CI runs the gate on every push.
Retrieval regressions should fail a build, not a user.

## The boring parts that make it deployable

Response cache with TTL and hit metrics. Per-client token-bucket rate
limiting. Cost and latency budgets that refuse explicitly instead of
spending silently. Optional API-key auth, off by default. Prometheus
metrics, health and readiness probes, structured JSON logs with trace
IDs, graceful JSON errors. A Dockerfile, docker-compose, Kubernetes
manifests with resource limits and an HPA, and a load/smoke script.

None of that is glamorous. All of it is the difference between a
notebook and a service.

## What it still is not

The corpus is self-written and tiny. Hashing embeddings are lexical.
Guardrails are pattern checks, not complete coverage. Cache and rate
limiting are in-process. There is no per-user access control yet, which
in a real enterprise deployment is not optional.

But the shape is right: hybrid retrieval, reranking, cited and verified
answers, refusal when evidence is weak, guardrails in code, evaluation
as a CI gate, and observability throughout. Swap the hashing vectors
for a real embedding model and the extractive provider for an LLM, and
the rest of the system does not change. That was the point.
