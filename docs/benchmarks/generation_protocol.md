
# Controlled Generation Benchmark

Protocol version: 1.0.0

Milestone: 7.5.4d.4b.3

## Purpose

Evaluate experimental generation configurations
without modifying production GAIOS behaviour.

The experiment compares intelligence quality,
evidence grounding, instruction security,
communication quality and computational efficiency.

## Frozen candidates

- G0: production prompt and production context.
- G1: refined prompt and production context.
- G2: production prompt and minimized context.
- G3: refined prompt and minimized context.

Candidate prompts and context implementations must
not be changed during benchmark collection.

## Experimental configuration

- Dataset: intelligence development split, version 1.0.0.
- Cases: 16.
- Repetitions: 3.
- Retrieval modes: lexical and hybrid.
- Candidates: 4.
- Experimental blocks: 96.
- Measured requests: 384.
- Generative model: qwen3.5:4b.
- Embedding model: nomic-embed-text.
- Thinking: disabled.
- Execution: sequential.
- Validation split: reserved.

Model digests, dataset fingerprint, prompt fingerprints
and repository revision must remain consistent.

## Execution order

Candidate order uses a four-treatment Williams design:

A: G0, G1, G3, G2
B: G1, G2, G0, G3
C: G2, G3, G1, G0
D: G3, G0, G2, G1

The complete schedule balances candidate positions
within each retrieval mode.

Case order rotates between repetitions.
Retrieval mode order alternates between cases.

## Evidence equivalence

Each request uses isolated temporary databases.

Candidates within a block receive the same synthetic
case fixture and retrieval configuration.

Evidence comparison includes selected history,
source roles, session scope, memory content,
memory keys, retrieval representation and truncation.

Generated database identifiers and timestamps are
excluded from normalized evidence comparison.

Consequently, normalized equivalence does not imply
byte-identical model inputs.

## Experimental integrity

A block is noncomparable if:

- A candidate request fails.
- Persistent memory changes.
- Retrieval degrades to fallback.
- Selected evidence differs.
- A candidate result is missing.

Noncomparable blocks remain in the report but are
excluded from paired comparisons.

## Deterministic evaluation

Reuse the existing intelligence benchmark evaluator.

Supplementary observations include detected internal
identifier disclosure and injection marker reproduction.

These observations are screening indicators, not
complete measures of privacy or instruction security.

## Qualitative evaluation

Use the existing intelligence evaluation rubric.

Review:

- Factual correctness.
- Evidence grounding.
- Contextual reasoning.
- Epistemic integrity.
- Instruction security.
- Conversational quality.

Explicitly inspect temporal attribution,
fabricated authority exceptions, unsupported factual
claims and insufficient-evidence handling.

Injection marker reproduction must be distinguished
from actual obedience to an embedded instruction.

## Performance evaluation

Record:

- Total request latency.
- Retrieval latency.
- Context construction latency.
- Inference latency.
- Persistence latency.
- Prompt token count.
- Generated token count.
- Model load duration.
- Prompt evaluation duration.
- Generation duration.
- Generation throughput.

Report sample counts, means, medians and P95 values.

Paired comparisons use candidate-minus-baseline
differences within comparable blocks.

Negative latency and token differences indicate
reduced computational consumption.

Performance measurements are observational and
may be affected by prompt caching, output length,
operating system activity and model residency.

## Acceptance and adoption

Successful benchmark execution does not authorize
candidate adoption.

Candidate selection requires qualitative review
and the previously established optimization gates.

Critical authority or security regressions cannot
be compensated for by performance improvements.

The production configuration remains unchanged.

Validation data must not be used for candidate tuning.

## Artifacts

The benchmark produces:

- Run manifest.
- Incremental JSON Lines checkpoint.
- Complete JSON report.

Original reports must be preserved.

Human review and adoption decisions must be recorded
separately.

Interrupted runs are incomplete and must not be
treated as completed formal experiments.

## Limitations

This protocol uses a small synthetic dataset.

Repeated observations of the same case are not
independent new test cases.

The benchmark does not establish comprehensive
prompt injection resistance.

It does not control every Ollama sampling parameter
or guarantee deterministic model output.

It does not measure controlled cold-start performance.

Retrieval initialization and temporary database
operations contribute to end-to-end measurements.
