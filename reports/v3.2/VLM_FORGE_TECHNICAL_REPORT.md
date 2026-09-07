# VLM-Forge 3.2 technical report

## Executive result

VLM-Forge 3.2 terminates as **COMPLETE_ITERATE_NEW_PROTOCOL**. The follow-up repaired the V3.1 free-form multiple-choice evaluator defect and established informative adapter-gradient utility labels. A frozen G-U3 teacher-informed random-forest gate predicted held-out gradient alignment, but the primary utility proxy did not predict the observed effect of a matched one-step KD update. V32-CP04 therefore did not pass, full M13 was not authorized, and CP05–CP08 were not entered.

This is a negative-but-valid mechanistic result. It is not evidence about long-horizon M13 efficacy.

## Protocol and historical boundary

The protocol identity is `68b5d9b827d9b20059020ece8b4c00e1079512a9e934fbece7b876f035167ae5`. V3.1 remains archived at commit `9b8f8b4cef07ce07deb9c8aa0a1d530f27bd6971` and local tag `vlm-forge-v3.1.0`. V3.2 used separate checkpoint, evidence, data, run, and protected namespaces. No remote push or publication occurred.

## Checkpoint evidence

V32-CP01 validated deterministic conditional option-label likelihood scoring on Qwen3-VL-2B in FP32. Fixture accuracy was 1.0 in original and reversed option order; repeat drift was 0; maximum batched score drift was `2.861e-05`; the free-form parser was never invoked. This validates the scoring contract, not absolute MMLU or ARC capability.

V32-CP02 built 10,000 synthetic development rows across eight structural task families and six disjoint roles. There were 10,000 unique image hashes, no exact full-row duplicates, and no cross-role image overlap. Protected rows remained ungenerated.

V32-CP03 validated stochastic mechanics with seeds 1729 and 2718. Data-order, RNG, loss trajectories, policy hashes, and final adapter hashes differed; deterministic evaluation and adapter reload equality passed.

## CP04 utility experiment

M1 was a 16-step LoRA bridge-SFT adapter on 128 outcome-blind stratified rows. Its immutable aggregate adapter hash is `d09b7c3895a53983c0c64a6032e76f5c91362826fded5f74379375f995e58ef2`.

The frozen utility target was cosine similarity between current-policy JSD-distillation and machine-verifiable ground-truth gradients on trainable LoRA parameters. The exact 256-row subset comprised 160 gate-training, 64 gate-calibration, and 32 one-step-validation examples. All rows were unique, in frozen order, finite, and bound to one student-state hash.

Utility was informative by the predeclared count rule: 231 examples had absolute utility at least 0.10, including 159 materially positive and 72 materially negative cases. The G-U3 gate cleared its held-out fit thresholds: Spearman 0.6560, sign accuracy 0.7969, harmful-update rejection 0.5385, harmful false acceptance 0.4615, and top-quartile materially-positive precision 1.0. Because G-U3 consumes teacher features after querying, it cannot support teacher-call-saving claims.

The mandatory one-step validation failed. On 32 untouched examples, gradient-alignment Spearman was −0.0326 versus the 0.20 minimum; sign agreement was 0.4688 versus 0.60; and harmful false-positive rate was 0.5789 versus the 0.35 maximum. Mean observed improvement was negative in every predicted-utility quartile. Exploratory rescoring with first-order-scaled cosine, `u_proj`, or KD-gradient norm did not reveal positive rank association; these analyses do not alter the frozen decision.

## Interruption recovery

The first CP04 utility pass was interrupted after seven rows. The wrapper log had a start record but no end record, and recovery found no live process and an idle GPU. Those seven unique frozen-prefix rows and their telemetry are preserved as `UNSUPPORTED`/`INTERRUPTED`. The complete measurement restarted only utility mining from the replay-validated M1 adapter; M1 was not retrained and the protocol, selection, model identities, seed, perturbation, gate, thresholds, and pass criteria were unchanged.

## Decision and claim boundary

Gate-fit performance alone is insufficient because downstream one-step validity was explicitly mandatory. Full M13, long-horizon selection, capability-retention selection, confirmatory replication, and protected evaluation were therefore not run. Their results are `UNSUPPORTED`, not zero and not negative.

The supported conclusion is narrow: under this protocol and perturbation, adapter-gradient cosine was informative as a label and learnable from G-U3 features, but it was not a defensible selector for the observed one-step KD effect. A future protocol may investigate a numerically calibrated perturbation or alternative causal utility target, but must receive a new identity and predeclare changes before viewing outcomes.

## Software and operational quality

Before CP04, eleven V3.2 control-plane tests and Ruff formatting/lint passed. During terminalization, initial strict Mypy and full-pytest collection exposed 31 typing findings and one duplicate-module-name collision. Annotation/stub-boundary fixes and a test-file rename changed no scientific artifact. The final matrix passed Ruff, strict Mypy across 12 V3.2 source/test modules, all 27 repository tests, sdist/wheel build, and clean wheel import. Overall statement coverage is only 19%, so whole-pipeline or GPU unit-coverage claims are prohibited. The CUDA phases themselves used the reviewed single-GPU wrapper and recorded command identity, timestamps, exit status, telemetry, model/config identities, raw evidence, and hashes, with no CPU fallback.
