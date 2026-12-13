# ADR-0001: Memory Retrieval Policy Selection

## Status

Accepted — 2026-12-13

## Context

GAIOS implements lexical, semantic and hybrid persistent memory retrieval.

The original hybrid retrieval implementation uses Reciprocal Rank Fusion (RRF) with equal lexical and semantic weights.

Milestone 7.5.3b introduced retrieval benchmarking, candidate caching, experimental ranking, parameter calibration and held-out validation to evaluate alternative ranking configurations.

A weighted RRF candidate with a lexical weight of 0.25 and semantic weight of 1.0 was selected for held-out validation.

## Experimental Evidence

Dataset version: 1.0.0

Dataset fingerprint:
`3c2e63936499a36c9bd52c4ea953335c1a059ccec1722314e0ffe058c3eda7e2`

Embedding model: nomic-embed-text

Embedding dimensions: 768

Calibration queries: 40

Validation queries: 20

Validation protocol revision:
`4ce44ebff4af640c09a43fe2b037c255209b9131`

Validation report:
`validation_experiment_20261213_024521_863619.json`

### Held-out Validation Results

| Metric | Baseline | Candidate |
|---|---:|---:|
| Top-1 accuracy | 87.50% | 87.50% |
| Hit@3 | 87.50% | 87.50% |
| Recall@5 | 72.92% | 72.92% |
| MRR@5 | 0.8750 | 0.8750 |
| Returned precision | 56.25% | 56.25% |
| False-positive rate | 0.00% | 0.00% |
| Mean irrelevant results | 0.7000 | 0.7000 |

All non-regression requirements passed. However, the candidate demonstrated no strict ranking improvement.

The frozen validation protocol returned RETAIN_BASELINE.

## Decision

Retain standard Reciprocal Rank Fusion with equal lexical and semantic weights.

The selected retrieval configuration is:

- Lexical maximum candidates: 10
- Lexical minimum score: 1
- Semantic maximum candidates: 10
- Semantic minimum similarity: 0.63
- Hybrid maximum results: 5
- RRF rank constant: 10
- Lexical weight: 1.0
- Semantic weight: 1.0

The experimental ranking implementations remain available for future research but will not be integrated into production retrieval at this stage.

## Rationale

The weighted candidate did not demonstrate improved retrieval quality on the held-out validation dataset.

Retaining the baseline avoids an unsupported configuration change and follows the acceptance criteria established before validation.

The results also indicate that future retrieval improvements should investigate candidate discovery, paraphrase recognition and multi-memory retrieval.

## Consequences

- The existing hybrid retrieval algorithm remains unchanged.
- Production integration will use the selected baseline configuration.
- Experimental ranking remains isolated from ordinary conversation processing.
- Future policy changes require additional empirical evidence.
- The existing validation dataset must not be treated as an unseen evaluation dataset for subsequent tuning.

## Limitations

The benchmark uses a small synthetic memory corpus with limited negative-query coverage.

The validation queries were held out from calibration but were not blind.

The experiment evaluates retrieval quality rather than downstream language-model response quality.

The selected policy is an empirically supported engineering decision, not a guarantee of optimal retrieval performance.

## Future Work

- Expand the benchmark corpus.
- Introduce difficult negative queries.
- Establish a new held-out evaluation dataset.
- Investigate candidate-discovery failures.
- Evaluate alternative memory document representations.
- Measure downstream conversational response quality.
- Reconsider retrieval policies when sufficient new evidence becomes available.