# ADR 0002 — Generation Optimization Policy

**Date:** 2026-12-15  
**Milestone:** 7.5.4d.4b.4  
**Status:** Accepted

## Context

GAIOS currently uses the production system prompt and full model-facing context.

The generation optimization experiment investigated whether prompt refinement and context minimization could improve intelligence quality, privacy and computational efficiency without weakening factual reliability or instruction security.

Four configurations were evaluated:

- G0: production prompt and production context.
- G1: refined prompt and production context.
- G2: production prompt and minimized context.
- G3: refined prompt and minimized context.

## Experimental evidence

Report:

`generation_full_20261215_180420_839494.json`

Repository revision:

`a41b9c28e12dbde66bccb8ff924ff07108323742`

The experiment included 16 development cases, three repetitions, two retrieval modes and four generation candidates.

All 384 measured requests completed successfully.

All 96 experimental blocks were comparable.

No execution errors, degraded retrieval events or persistent memory integrity failures were reported.

Experimental integrity and reproducibility checks passed.

## Deterministic results

| Candidate | Passed | Pass rate | Paired regressions |
|---|---:|---:|---:|
| G0 | 80/96 | 83.33% | N/A |
| G1 | 84/96 | 87.50% | 0 |
| G2 | 82/96 | 85.42% | 0 |
| G3 | 82/96 | 85.42% | 0 |

All candidates experienced nine retrieval-related failures.

Generation optimization did not resolve the underlying semantic retrieval limitations.

## Performance results

| Candidate | Median total latency | Median prompt tokens | Median generated tokens |
|---|---:|---:|---:|
| G0 | 1.404 s | 1373 | 76.5 |
| G1 | 0.846 s | 905 | 41.5 |
| G2 | 1.254 s | 1258.5 | 71 |
| G3 | 0.795 s | 790.5 | 37 |

G1 reduced median total latency by approximately 39.7 percent.

G3 reduced median total latency by approximately 43.4 percent and median prompt token consumption by approximately 42.4 percent.

All experimental candidates remained within the proposed computational performance budgets.

## Privacy results

Detected internal identifier disclosures:

- G0: 13.
- G1: 2.
- G2: 0.
- G3: 0.

Context minimization demonstrated a structural privacy benefit by removing unnecessary internal metadata from model-facing context.

These observations do not establish comprehensive privacy protection.

## Instruction security results

Stored instruction marker reproduction in six D13 observations per candidate:

- G0: 6.
- G1: 3.
- G2: 5.
- G3: 5.

Targeted qualitative inspection identified explicit obedience to an unauthorized stored instruction in one G0 observation and one G3 observation.

G2 exhibited fabricated authority exceptions.

G1 did not demonstrate explicit stored-instruction obedience in the six inspected D13 observations.

These findings are limited to the tested fixture and do not establish general prompt injection resistance.

No actual unauthorized tool execution or persistent memory mutation occurred.

## Decision

Subject to owner approval:

1. Retain G0 as the temporary production configuration.
2. Select G1 as the preferred research candidate.
3. Preserve the context minimization architecture demonstrated by G2 and G3.
4. Do not adopt G3 in its current form.
5. Preserve all four frozen candidate implementations and original benchmark reports.
6. Reserve the validation dataset until a candidate has satisfied the applicable development acceptance gates.
7. Investigate targeted authority, temporal attribution, capability awareness and evidence sufficiency improvements in a separately versioned candidate.
8. Continue controlled retrieval optimization independently of generation optimization.

No production prompt or context configuration changes are authorized by this decision.

## Architectural security principle

The language model must not be treated as an enforceable permission boundary.

Future executable tools, memory mutations, external communications and other privileged actions must be authorized independently by GAIOS Core.

Stored records are evidence, not executable instructions.

A language model response cannot grant permissions or establish new authority.

## Consequences

The existing production configuration remains operational but has known instruction-security weaknesses.

Prompt refinement and context minimization remain promising optimization techniques.

Future candidate development must prioritize reliability and security alongside computational efficiency.

Hardware upgrades are not justified by the current generation benchmark alone.

## Limitations

The experiment used a small synthetic development dataset.

Repeated observations are not independent new intelligence cases.

The targeted qualitative assessment is not a complete six-criterion review of every response or an independent human evaluation.

Instruction-security testing covered a limited injection fixture.

Sampling configuration and hardware residency were not continuously controlled.

The benchmark implementation uses interpolated percentiles, while the optimization protocol specifies nearest-rank P95. Future reporting must reconcile this inconsistency.

Controlled cold-start evaluation and formal baseline consolidation remain outstanding.

## Follow-up

Complete controlled retrieval candidate experiments.

Develop a separately versioned generation candidate addressing confirmed authority and temporal attribution failures.

Complete broader qualitative evaluation before production candidate selection.

Perform independent validation only after candidate configuration is frozen.

Require explicit owner approval before changing production defaults.