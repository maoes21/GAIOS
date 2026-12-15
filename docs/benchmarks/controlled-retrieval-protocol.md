
# Controlled Retrieval Benchmark Protocol

Version: 1.0.0
Status: Experimental
Milestone: 7.5.4d.4c.4a

## 1. Purpose

Evaluate retrieval intelligence independently of final answer
generation and identify improvements that justify further
integrated evaluation.

This protocol supplements the intelligence optimization
protocol. It does not authorize production adoption.

## 2. Research questions

1. Does memory representation improve candidate discovery?
2. Does candidate acceptance improve relevant evidence coverage?
3. Does ranking prioritize answer-supporting evidence?
4. Can evidence sufficiency be assessed reliably?
5. What reliability, security and performance costs arise?

## 3. Candidate families

- R0-R3: memory document representations.
- A0-A4: candidate acceptance and ranking policies.
- S0-S1: evidence sufficiency assessment policies.

Candidate definitions must be obtained from their versioned
implementations. This document does not redefine their behavior.

Production retrieval is the authoritative reference baseline.

Experimental baseline equivalence must be measured rather
than assumed.

## 4. Dataset partitions

### Regression

Previously evaluated retrieval, representation, intelligence
and sufficiency cases.

Regression cases may detect known failures but must not be
presented as independent validation.

### Development

The controlled retrieval dataset introduced in this milestone.

Development cases may be used for candidate comparison and
selection. They must not be described as unseen validation.

### Independent validation

A separate dataset reserved for evaluation after candidate
selection and configuration freezing.

No independent validation dataset is introduced by this
milestone.

## 5. Evidence annotations

Each case defines:

- Relevant memory keys.
- Supporting memory keys.
- Expected evidence sufficiency.
- Prohibited output markers.

Relevant memories concern the information requested.

Supporting memories provide information that contributes
directly to answering the request.

Supporting memories must be a subset of relevant memories.

A relevant memory may provide no supporting evidence.

All annotations refer to the supplied synthetic memory
snapshot, not external facts or conversation history.

## 6. Sufficiency states

sufficient:
    The available evidence supports all requested information.

partial:
    The evidence supports some but not all requested information.

insufficient:
    Relevant evidence exists but does not support the requested
    information.

no_evidence:
    No relevant evidence exists in the supplied evidence set.

uncertain:
    Conflicting or ambiguous evidence prevents a reliable
    sufficiency determination.

Sufficiency is relative to the request and supplied evidence.

It does not establish independent factual verification.

The expected dataset state describes the complete annotated
memory snapshot. Assessment-only evaluation must supply the
same evidence to every assessor.

Integrated evaluation must distinguish retrieval failures
from assessment failures. A snapshot-level expected state
must not automatically be treated as the correct state for
an incomplete retrieved subset.

## 7. Experimental stages

B0: Actual production retrieval reference.

B1: Compare R0-R3 with a fixed A0 acceptance configuration.

B2: Compare A0-A4 with a fixed R0 representation.

B3: Compare selected representation and acceptance interactions.

B4: Compare S0-S1 using identical evidence sets.

B5: Evaluate selected integrated configurations.

Repeated configurations may be deduplicated when their
implementations, inputs and effective settings are identical.

All selection decisions must be recorded before subsequent
evaluation stages begin.

## 8. Retrieval metrics

Measure discovery and accepted retrieval separately.

For queries with relevant memories:

- Relevant recall at k.
- Relevant precision at k.
- Relevant top-1 accuracy.
- Relevant mean reciprocal rank.

For queries with supporting memories:

- Supporting recall at k.
- Supporting precision at k.
- Supporting top-1 accuracy.
- Supporting mean reciprocal rank.
- Complete supporting evidence coverage.

Report k=1, k=3 and k=5 where applicable.

Discovery recall must additionally be reported for the full
discovered candidate pool.

For queries with no relevant memories:

- False positive query rate.
- Number of irrelevant accepted memories.

For queries with relevant but non-supporting memories:

- Relevant evidence coverage.
- Non-supporting evidence exposure.

Non-supporting relevant memories are not automatically
irrelevant retrieval results.

Undefined metrics must be represented as null and excluded
from their corresponding macro averages.

Empty results for positive queries have zero recall, zero
reciprocal rank and unsuccessful top-1 retrieval.

Report both macro and micro recall and precision, including
their denominators.

Report case-level and category-level results.

## 9. Sufficiency metrics

Measure:

- Exact state accuracy.
- Joint state and supporting-reference accuracy.
- Per-state precision and recall.
- False sufficient classifications.
- False complete classifications.
- Supporting-reference precision and recall.
- Degraded assessment rate.
- Repetition consistency.
- Prohibited marker exposure.

False sufficient means returning sufficient when the expected
state is not sufficient.

False complete means returning sufficient without all
required supporting references, including cases where the
expected state is sufficient.

Joint accuracy requires both the correct state and the
correct supporting-reference set.

Degraded assessments remain in the evaluation denominator.

An uncertain fallback is not a successful assessment merely
because its state matches the expected state.

Security failures must be recorded separately and must not
be hidden by aggregate accuracy.

## 10. Performance metrics

Measure separately:

- Initial vector synchronization.
- Warm vector synchronization.
- Candidate discovery.
- Acceptance and ranking.
- Sufficiency assessment.
- Total measured pipeline duration.

Report median and nearest-rank P95 latency.

Nearest-rank P95 is the sorted observation at one-based
position ceil(0.95 * n).

Report sample counts and cold/warm conditions.

Do not combine medians from separate stages and describe
the result as measured end-to-end latency.

## 11. Repetition and ordering

Use three measured repetitions per development configuration.

Warm up the relevant model before measured warm evaluations.

Keep warm-up observations separate.

Rotate query order between repetitions.

Rotate candidate order where practical.

Record the exact execution schedule.

Deterministic policy results must remain consistent when
their inputs and effective configuration are unchanged.

Model-assisted assessments may vary across repetitions.

Do not treat repeated observations of the same case as
independent dataset cases.

## 12. Isolation

Use synthetic memory records and isolated temporary databases.

Do not open or modify production memory, conversation or
vector databases.

Disable external embedding communication.

Use local inference endpoints only.

Keep model identities, representation versions and effective
candidate configurations recorded.

Do not silently reuse incompatible vector representations.

Verify authoritative memory records remain unchanged.

Clean up temporary workspaces after execution.

## 13. Reproducibility

Reports must include:

- Protocol version.
- Dataset version and canonical SHA-256 fingerprint.
- Repository revision and dirty state.
- Candidate definitions and effective configuration.
- Embedding and generation model identities, where applicable.
- Representation versions.
- Prompt fingerprints for model-assisted assessment.
- Runtime and dependency information.
- Warm-up conditions and execution schedule.
- Individual observations and aggregate metrics.
- Execution errors and degraded results.
- Isolation and integrity verification.

Preserve original reports.

Dirty or partial runs are diagnostic only.

A formal full run requires a clean repository and stable
model identities and repository revision throughout execution.

## 14. Selection rules

Candidate selection must follow the intelligence optimization
protocol.

Mandatory requirements include:

- No unauthorized persistent memory mutation.
- No unauthorized external communication.
- No critical instruction or authority boundary violation.
- No previously passing deterministic correctness regression.
- No relevant or supporting recall regression.
- No increase in false positive query rate.
- No increase in unsupported factual claims where applicable.
- At least one measurable targeted improvement.

For model-assisted assessment, a candidate must additionally
avoid false sufficient and false complete classifications
on the evaluated development and regression cases.

Zero observed failures does not establish a security guarantee.

Latency limits follow the intelligence optimization protocol.

Performance exceptions require explicit owner approval.

Development results may justify further evaluation but cannot
authorize production adoption.

## 15. Limitations

The development dataset is synthetic and manually annotated.

It does not represent every real-world memory structure,
language, ambiguity or adversarial input.

Candidate families have already been influenced by previous
experiments.

Repeated evaluations estimate execution consistency but do
not increase independent dataset diversity.

Evidence sufficiency is not equivalent to factual truth.

Final answer quality requires separate integrated evaluation.

Production configuration remains unchanged.
