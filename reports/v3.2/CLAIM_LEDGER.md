# VLM-Forge 3.2 claim ledger

Final state: **COMPLETE_ITERATE_NEW_PROTOCOL**.

| Claim | Status | Evidence and boundary |
|---|---|---|
| The V3.2 likelihood-based MC contract avoids the V3.1 free-form parser failure. | Supported | MEASURED on four bounded fixtures; parser calls 0; not an absolute MMLU/ARC capability result |
| Adapter-gradient utility labels met the frozen informativeness rule. | Supported | MEASURED: 231 nontrivial, 159 positive, 72 negative of 256 |
| The G-U3 gate predicted held-out gradient alignment. | Supported with qualification | MEASURED held-out Spearman 0.656; teacher-informed post-query features; no teacher-query-saving implication |
| Gradient-alignment utility was valid for selecting one-step KD updates. | **Not supported** | MEASURED Spearman −0.033, sign agreement 0.469, harmful false-positive rate 0.579 |
| M13 improves M3 or preserves capability. | **Unsupported** | M13 full runs were prohibited after CP04 failed; no protected evaluation occurred |
| V3.2 provides teacher-call savings. | **Unsupported** | G-U3 is post-query and cannot save teacher calls |

No claim is made for SOTA, production readiness, deployment, Apple affiliation/device behavior, multi-GPU scaling, long-horizon efficacy, robustness, general safety, or real-user impact.
