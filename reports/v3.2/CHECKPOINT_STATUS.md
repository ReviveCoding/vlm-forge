# VLM-Forge 3.2 checkpoint status

Protocol: `68b5d9b827d9b20059020ece8b4c00e1079512a9e934fbece7b876f035167ae5`.

| Checkpoint | Decision | Evidence |
|---|---|---|
| V32-CP00 BASELINE_ARCHIVED | PASS | V3.1 archive commit `9b8f8b4` and local tag `vlm-forge-v3.1.0` |
| V32-CP01 EVAL_CONTRACT_VALID | PASS | Parser-independent conditional option-label likelihood contract |
| V32-CP02 DATA_UTILITY_READY | PASS | 10,000 audited development rows; protected namespace empty |
| V32-CP03 STOCHASTIC_TRAINING_VALID | PASS | Two distinct stochastic pilot seeds and reload-valid adapters |
| V32-CP04 UTILITY_GATE_VALID | **ITERATE / NOT PASSED** | Informative utility and gate fit passed; required one-step predictive validation failed |
| V32-CP05 through V32-CP08 | NOT ENTERED | Prohibited by the predeclared CP04 failure policy |
| V32-CP09 ANALYSIS_RELEASE_DONE | TERMINAL ANALYSIS PATH | Final state `COMPLETE_ITERATE_NEW_PROTOCOL`; no M13 efficacy or protected claims |

The interrupted first CP04 GPU attempt is retained as invalid operational evidence. The complete retry reused the hash-validated M1 adapter and changed no scientific setting. No V3.2 protected examples were generated or accessed.
