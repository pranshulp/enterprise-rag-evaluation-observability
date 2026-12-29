# Knowledge Assistant Governance

Enterprise knowledge assistants must cite the document chunks used for an answer. If retrieved evidence is weak or missing, the assistant should refuse to answer instead of guessing. Queries, retrieved chunk identifiers, citations, latency, token estimates and estimated cost should be recorded in an audit trace. Personal data and confidential documents must not be added to a shared index without an access-control review.
