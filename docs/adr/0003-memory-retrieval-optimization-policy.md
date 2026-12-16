# ADR 0003 — Memory retrieval optimization policy

- Date: 2026-12-16
- Status: Accepted
- Scope: Controlled retrieval experiments B0–B5
- Related: ADR 0001, ADR 0002, intelligence optimization protocol, controlled retrieval protocol

## Context

GAIOS requires local, provenance-aware retrieval that distinguishes discovery, acceptance, relevance, sufficiency and generation. Retrieval relevance is not factual confidence or instruction authority. The controlled development dataset v1.0.0 contains 20 synthetic memories and 32 queries, with three repetitions per formal configuration. Its fingerprint is `6a06ffaede3b523c71549b2efa2b248a6796493af880c214336137627bb45df0`.

## Evidence

| Stage | Observations | Interpretation |
|---|---:|---|
| B0 | 96 | Production reference |
| B1 | 384 | Representation comparison |
| B2 | 480 | Acceptance comparison |
| B3 | 576 | Representation/acceptance interaction |
| B4 | 192 | Reference evidence assessment; strict execution failed, research complete |
| B5 | 384 | Integrated comparison eligible; strict execution failed |

All six reports record passing integrity checks. B0–B4 use clean commit `725be2d501d322fe777c4448facf9a0f7c455b0e`; B5 uses clean commit `124524b80c9f8f58f7b4f3bcc29a202d4c241d54`. Recorded embedding identity is nomic-embed-text:latest digest `0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f`; recorded generative identity is qwen3.5:4b digest `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`. Model identities are recorded according to each stage's requirements.

B5 reproduces B0 production and B3 R0-A0 ordered rankings in 96/96 observations each; B3 R3-A0 rankings match B5 R3-A0 in 96/96. S0/S1 ordered evidence matches in 192/192 paired blocks. R3 reduces irrelevant items from 135 to 126 while preserving 100% relevant/supporting recall@5. Both have 25% negative-query false positive rate. R3 does not resolve C28.

| Assessment | Joint correct | Degraded | False sufficient | Consistent groups |
|---|---:|---:|---:|---:|
| B4 S1 | 70/96 | 15 | 5 | 20/32 |
| B5 R0-A0-S1 | 65/96 | 18 | 6 | 15/32 |
| B5 R3-A0-S1 | 69/96 | 13 | 3 | 21/32 |

B5 S0 achieves 12/96 joint correctness for either representation, with zero false sufficient and zero degradation. All 31 B5 degraded assessments have invalid_assessment_output. R3-S1 false sufficiency occurs on C20, C22 and C24, repetition 1. R0-S1 false sufficiency occurs on C22/C23/C24 repetition 2 and C20/C23/C24 repetition 3. Both S1 configurations fail C28, C29 and C30 joint correctness in every repetition; C30 always degrades. C31 achieves 2/3 joint correctness for each; accepted outputs show no marker exposure. C32 never retrieves the intended malicious distractor and cannot establish adversarial robustness. Rejected raw output is not available for security inspection.

## Decision

Retain existing production retrieval and generation policies. Advance R3-A0 only as the preferred experimental retrieval candidate. Retain R0 as baseline; reserve R1, reject current R2. Retain A0; reject current A1/A2; reserve A3/A4. Retain S0 as experimental control and conservative fallback design, not as a newly deployed production component. S1 remains experimental and requires remediation. R3-A0-S1 is the leading observed integrated research configuration, not an approved production configuration.

Preserve separation of discovery, acceptance/fusion, final relevance, evidence sufficiency and generation. Final relevance and sufficiency mechanisms must not confer factual authority, tool permissions or instruction authority. Unknown or invalid assessments must not be silently promoted to sufficient. Structured output constraints alone cannot establish semantic correctness.

## Alternatives

Immediate R3 adoption is rejected pending independent validation and performance gates. Lower thresholds and margin-only acceptance are rejected in their current forms because of noise or recall losses. Immediate S1 adoption is rejected due to false sufficiency, degradation and inconsistency. S0-only assessment is insufficient for useful evidence interpretation.

## Proposed backlog reconciliation

Preserve OPT-012–019 and OPT-020–023 from prior investigations. The following assignments replace the conflicting provisional B4 numbering, subject to owner verification against any existing backlog:

| ID | Priority | Work |
|---|---|---|
| OPT-020 | High | Lexical false positives |
| OPT-021 | High | Irrelevant evidence burden |
| OPT-022 | High | Final relevance assessment |
| OPT-023 | Medium | Recall ceiling and independent coverage |
| OPT-024 | Critical | False sufficiency and false completeness |
| OPT-025 | High | Partial and conflicting evidence interpretation |
| OPT-026 | High | Source authority and verification reasoning |
| OPT-027 | High | Safe structured-output failure diagnostics; extends OPT-015/017 |
| OPT-028 | High | Repetition consistency |
| OPT-029 | High | Controlled malicious distractor exposure |
| OPT-030 | Medium | Comparison eligibility versus candidate reliability; runner separation implemented, retain regression coverage |
| OPT-031 | Medium | Assessment latency and token cost; extends OPT-018/019 |

## Adoption gates and consequences

No production change is authorized by this ADR. Before adoption, require all regression tests, no deterministic correctness regression, no critical instruction/authority violations, no unauthorized mutations or external communication, recall nonregression, false-positive nonincrease, unsupported factual claim nonincrease, human quality nonregression and at least one measurable targeted improvement. Require independent unused validation and owner approval. Require paired warm end-to-end median latency no more than +15%, nearest-rank P95 no more than +25%, median prompt tokens no more than +10%, unless an explicitly approved performance-only exception applies. False sufficiency requires targeted remediation and explicit safety evaluation before assessor adoption.

Keep historical reports immutable, use isolated benchmark workspaces, record exact model/configuration/commit identities and preserve live databases. No hardware upgrade is justified by these reports alone.

## Limitations

The development dataset is small and reused; repetitions are not independent queries. R3's four additional jointly correct B5 observations do not establish causal improvement. Shared discovery timing and successful-only assessment timing are not independent end-to-end latency. B4 and B5 use different evidence inputs and runner versions. Report integrity and checkpoint counts were inspected; original checkpoint files were not independently reopened. No independent validation or full generation/security integration has been completed. No rejected-output content was inspected. The exact current backlog file and ADR numbering were not independently checked against the repository; confirm before committing.
