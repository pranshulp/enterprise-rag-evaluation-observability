# A RAG Assistant Should Know When Not to Answer

**Draft — do not publish until the GitHub link is added and Pranshul approves the exact text.**

GitHub: `https://github.com/pranshulp/enterprise-rag-evaluation-observability`

Most RAG demos I see focus on the happy path: upload a document, ask a
question, get a fluent answer.

That is not the part that worries me in an enterprise setting.

I worry about what happens when the document does not contain the answer.
When the retrieved passage is only loosely related. When nobody can tell
which source supported a claim. When latency and cost quietly grow, and
there is no evaluation set to show whether a change helped or hurt.

So I built a small enterprise RAG evaluation and observability project that
focuses on those less glamorous, but more important, parts.

## The scenario

Large organisations and public-sector teams hold operational knowledge in
policies, procedures and guidance documents. Staff need answers they can
verify. Managers need an audit trail. Engineers need metrics.

My sample corpus is self-written and covers maintenance approval,
knowledge-assistant governance, public-service document workflow, warehouse
KPIs and vendor access. No private or company data is included.

## What I built

The system:

1. loads Markdown documents;
2. splits them into sentence-aware chunks;
3. builds local TF-IDF vectors;
4. retrieves the top matching chunks;
5. composes an extractive answer only from retrieved sentences;
6. attaches chunk citations;
7. refuses when evidence is weak or missing;
8. records a trace with latency, token estimates and estimated cost.

I deliberately made the default mode local and extractive. No hosted LLM is
called and no API key is required. The answer is less fluent than LLM
synthesis, but every sentence comes from a retrieved source.

That trade-off is useful for a demo because it makes grounding visible. The
provider is abstracted, so a dense-embedding model or hosted LLM can be
added behind the same interface later.

## Evaluation, not vibes

I added a small evaluation set with answerable and unanswerable questions.
It measures:

- Recall@3;
- mean reciprocal rank;
- expected-keyword coverage;
- citation precision;
- refusal accuracy;
- latency and estimated cost.

On the sample set, the results were Recall@3 1.0, MRR 1.0, keyword coverage
1.0, citation precision 1.0 and refusal accuracy 1.0 across six questions.

Those perfect scores need context. The corpus has five short documents and
the questions were written for the demo. The result shows the harness works;
it does not prove performance on a real enterprise corpus.

A serious evaluation would need many more questions, hard negatives,
document updates, access-control cases and human relevance labels.

## The guardrail I care about

If retrieval is weak, the assistant says it does not have enough evidence.

That sounds simple, but it changes the product behaviour. Instead of
rewarding fluent guessing, the system makes uncertainty visible. In a policy
or public-service workflow, a clear refusal is often safer than a confident
answer built from the wrong paragraph.

Citations matter for the same reason. A user should be able to open the
source chunk and check the claim before acting on it.

## Observability

Every query records:

- trace ID and timestamp;
- retrieved chunk IDs and scores;
- citations used;
- whether the system refused;
- provider and answer mode;
- latency;
- input and output token estimates;
- estimated cost.

In local mode the estimated hosted-model cost is zero. In production, that
same trace shape can carry real provider usage and cost data.

## What production would require

The next steps would be:

1. dense embeddings with hybrid lexical and semantic retrieval;
2. document connectors, incremental indexing and versioning;
3. access control before retrieval, not after generation;
4. PII handling and audit policies;
5. LLM synthesis with citation verification;
6. larger human-labelled evaluation sets and CI regression gates;
7. OpenTelemetry traces and dashboards for latency, cost, refusal rate and
   citation quality.

## What I learned

Building the retrieval part was straightforward. Designing the trust layer
was the interesting work: citations, refusal behaviour, evaluation and
traces.

That is where enterprise LLM systems succeed or fail. Not only in whether
they can answer, but in whether an organisation can measure, audit and
improve those answers over time.

Code: `https://github.com/pranshulp/enterprise-rag-evaluation-observability`
