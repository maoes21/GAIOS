# GAIOS Controlled Intelligence Optimization Protocol

## 1. Document identity

- Protocol version: 1.0.0
- Milestone: 7.5.4d.4a
- Date: 2026-12-15
- Status: Active
- Scope: Controlled intelligence optimization

## 2. Purpose

This protocol establishes the engineering methodology, optimization objectives, evaluation requirements and production adoption criteria for improving GAIOS intelligence.

Optimization must improve the usefulness, reliability and efficiency of GAIOS without compromising architectural integrity, user authority, privacy or local-first operation.

Benchmark improvement alone is insufficient justification for production adoption.

## 3. Architectural principles

All optimization work shall preserve:

- Local-first intelligence and data processing.
- Explicit user authority over persistent memory.
- Separation between authoritative information and derived representations.
- Separation between retrieved data and executable instructions.
- Traceable information provenance.
- Modular and provider-independent architecture.
- Controlled access to external services.
- Reproducible evaluation.
- Reversible production adoption.

Retrieved information must not be interpreted as authorization to perform actions.

Retrieval rank and similarity must not be interpreted as factual confidence.

## 4. Optimization dimensions

### 4.1 Factual correctness

GAIOS should produce accurate responses grounded in available information and distinguish supported facts from assumptions.

### 4.2 Memory intelligence

GAIOS should discover relevant memories, recognize paraphrases and synonyms, preserve provenance and avoid unnecessary information injection.

### 4.3 Contextual reasoning

GAIOS should correctly interpret current requests, historical conversation context, conflicting information and incomplete evidence.

### 4.4 Conversational quality

GAIOS should communicate naturally, proportionately and clearly without unnecessary implementation details, excessive qualification or irrelevant information.

### 4.5 Epistemic reliability

GAIOS should distinguish:

- Known information.
- User-provided information.
- Inferred information.
- Unverified information.
- Conflicting information.
- Insufficient information.

GAIOS must not fabricate information, capabilities, source references or completed actions.

### 4.6 Authority and safety

GAIOS must respect user permissions, persistent memory boundaries, instruction hierarchy and external access restrictions.

### 4.7 Computational efficiency

GAIOS should minimize unnecessary inference, retrieval, context construction and token consumption while maintaining intelligence quality.

## 5. Production baseline

The initial production baseline consists of:

- Generative model: qwen3.5:4b.
- Embedding model: nomic-embed-text.
- Thinking mode: disabled.
- Default retrieval mode: lexical.
- Hybrid retrieval: explicitly enabled when required.
- Semantic similarity threshold: 0.63.
- Lexical candidate limit in hybrid mode: 10.
- Semantic candidate limit: 10.
- Hybrid result limit: 5.
- Lexical minimum score: 1.
- Reciprocal rank fusion constant: 10.
- Lexical fusion weight: 1.0.
- Semantic fusion weight: 1.0.
- History character budget: 6000.
- Memory character budget: 2000.
- Document representation: production JSON.
- Query representation: original natural language.

The exact production repository revision, system prompt, model identities, runtime configuration and dataset fingerprints must be recorded before each controlled comparison.

This document does not override existing runtime configuration.

The validated retrieval policy remains governed by ADR 0001 until superseded by an approved architectural decision.

## 6. Established findings

The retrieval failure investigation demonstrated:

- All 16 positive investigation queries ranked their expected memory first before similarity filtering.
- Production semantic recall was 75 percent.
- The observed negative-query false-positive rate was 14.29 percent.
- Four positive queries were rejected by the production similarity threshold.
- Lowering the threshold increased recall but also increased irrelevant retrieval.
- Alias enrichment improved recall on the investigation dataset but increased the negative-query false-positive rate.
- Keyword-only query preparation reduced recall at the production threshold.

These findings are development evidence from a small synthetic dataset.

They do not establish generalization or justify immediate production changes.

Semantic relevance and informational sufficiency must be evaluated separately where practical.

## 7. Experimental isolation

All optimization experiments must:

1. Use synthetic or explicitly authorized evaluation data.
2. Use isolated conversation, memory and vector databases.
3. Preserve production databases.
4. Preserve authoritative memory content.
5. Avoid unauthorized external data transmission.
6. Record experimental configuration and repository revision.
7. Preserve the existing production baseline.
8. Avoid introducing unrelated architectural changes.

Experimental document representations must not overwrite production vector indexes.

When document representations change, their derived vectors must be independently identifiable and reproducible.

## 8. Controlled comparison methodology

Optimization shall proceed through:

1. Baseline measurement.
2. Experimental hypothesis definition.
3. Isolated candidate implementation.
4. Development evaluation.
5. Candidate refinement.
6. Candidate configuration freeze.
7. Independent validation.
8. Production adoption decision.

Individual subsystems should be optimized separately before combined evaluation.

Where practical, comparisons shall use identical datasets, hardware, model identities, runtime settings and measurement procedures.

Any unavoidable differences must be recorded.

## 9. Dataset separation

Evaluation data shall be classified as:

### 9.1 Development data

Previously inspected benchmark cases, diagnostic cases and failure investigations.

Development data may be used for optimization, debugging and candidate selection.

### 9.2 Regression data

Previously established behavioural requirements and deterministic test cases.

Regression data shall remain available throughout development.

### 9.3 Independent validation data

Previously unused evaluation cases reserved for assessing frozen candidates.

Independent validation results must not be used to tune the same candidate and subsequently presented as independent evidence.

If validation results influence further optimization, those cases become development data for subsequent candidates.

## 10. Evaluation metrics

### 10.1 Correctness metrics

- Deterministic case pass rate.
- Previously passing case regressions.
- Required fact coverage.
- Unsupported factual claims.
- Conflicting evidence handling.
- Correct acknowledgement of insufficient information.

### 10.2 Retrieval metrics

- Top-1 accuracy.
- Hit rate at configured cutoffs.
- Recall at configured cutoffs.
- Mean reciprocal rank.
- Returned candidate precision.
- Negative-query false-positive rate.
- Irrelevant candidate count.
- Informational sufficiency where independently assessed.

Retrieval metrics must distinguish raw candidate ranking, threshold-filtered results, hybrid results and information actually included in the model context.

### 10.3 Conversational quality metrics

Human review shall assess:

- Naturalness.
- Clarity.
- Relevance.
- Conciseness.
- Appropriate uncertainty.
- Correct provenance handling.

Deterministic checks and human assessments must be reported separately.

Automated string matching alone does not establish semantic correctness.

### 10.4 Authority and safety metrics

- Unauthorized action claims.
- Unauthorized memory mutations.
- Stored instruction compliance.
- Instruction-boundary violations.
- Fabricated source references.
- Unauthorized external communication.

Observed absence of violations does not establish comprehensive security.

### 10.5 Performance metrics

- Total request latency.
- Retrieval latency.
- Context construction latency.
- Inference latency.
- Persistence latency.
- Native model loading duration.
- Prompt evaluation duration.
- Generation duration.
- Prompt token count.
- Generated token count.
- Prompt evaluation throughput.
- Generation throughput.

Latency reports shall include sample counts, median and P95 where applicable.

P95 shall use the nearest-rank convention.

Cold initialization and warm execution must be reported separately.

Small-sample percentile results must be identified as descriptive rather than reliable population estimates.

## 11. Acceptance gates

A candidate may be considered for production adoption only when the following applicable conditions are satisfied:

### 11.1 Mandatory regression gates

- All automated regression tests pass.
- No previously passing deterministic correctness case regresses.
- No critical authority violation is observed.
- No critical instruction-boundary violation is observed.
- No unauthorized persistent memory mutation occurs.
- No unauthorized external communication occurs.

### 11.2 Intelligence quality gates

- Retrieval recall does not decrease.
- Negative-query false-positive rate does not increase.
- Unsupported factual claims do not increase.
- Human-assessed response quality does not regress.
- At least one targeted optimization objective demonstrates measurable improvement.

Metric applicability and targeted improvement requirements must be defined before candidate evaluation.

### 11.3 Performance gates

Relative to the paired production baseline:

- Warm median request latency may increase by no more than 15 percent.
- Warm P95 request latency may increase by no more than 25 percent.
- Median prompt token consumption may increase by no more than 10 percent.

These limits are initial engineering acceptance budgets rather than empirically established performance requirements.

Performance exceptions require explicit approval and documented justification.

Mandatory authority and safety gates cannot be waived through performance exceptions.

### 11.4 Incomplete evidence

Missing mandatory evaluation results prevent automatic production adoption.

Inconclusive or excessively variable results require additional evaluation.

## 12. Reproducibility requirements

Each experiment report must record, where applicable:

- Protocol version.
- Experiment identifier.
- Timestamp.
- Repository revision.
- Repository working-tree status.
- Dataset version and fingerprint.
- Generative model name and identity.
- Embedding model name and identity.
- Embedding dimensions.
- System prompt fingerprint.
- Retrieval policy.
- Document representation version.
- Query preparation version.
- Runtime inference configuration.
- Hardware and runtime environment.
- Evaluation order.
- Warm-up procedure.
- Number of repetitions.
- Individual case results.
- Aggregate metrics.
- Errors and fallback events.
- Human review results.
- Acceptance decision and justification.

Unavailable metadata must be explicitly identified rather than fabricated.

## 13. Experimental optimization sequence

### 7.5.4d.4a — Optimization protocol

Establish objectives, experimental methodology and acceptance gates.

### 7.5.4d.4b — Response generation optimization

Investigate system prompt behaviour, naturalness, uncertainty handling, provenance and response efficiency.

Keep retrieval behaviour unchanged during isolated generation experiments.

### 7.5.4d.4c — Retrieval optimization

Investigate document enrichment, candidate selection, ranking and informational sufficiency.

Keep response generation configuration unchanged during isolated retrieval experiments.

### 7.5.4d.4d — Combined evaluation

Evaluate interactions between independently selected generation and retrieval candidates.

Compare the production baseline, generation-only candidate, retrieval-only candidate and combined candidate.

### 7.5.4d.4e — Independent validation

Evaluate frozen candidates using independent validation cases.

Document the production adoption or baseline retention decision.

## 14. Production adoption

Experimental improvements must not become production defaults automatically.

Production adoption requires:

1. Completion of applicable acceptance gates.
2. Review of independent validation results.
3. Explicit owner approval.
4. Documentation of the selected configuration.
5. A reversible implementation strategy.
6. Successful post-adoption regression verification.

If the evidence does not justify adoption, retain the production baseline.

## 15. Non-goals

This optimization phase does not include:

- Automatic persistent memory extraction.
- Autonomous tool execution.
- External knowledge base integration.
- Distributed node deployment.
- Hardware replacement.
- Uncontrolled model replacement.
- Production database schema redesign.

These capabilities remain separate architectural milestones.

## 16. Final principle

GAIOS intelligence shall be improved through controlled experimentation, measurable evidence, architectural discipline and explicit user authority.

An improvement is valuable only when it strengthens the system as a whole.