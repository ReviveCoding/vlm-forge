# Post-hoc explanatory-model diagnostics

Evidence class: `POSTHOC_EXPLORATORY_MODEL`.

V3.3 remains COMPLETE_ITERATE_NEW_PROTOCOL. The archived CP02 gate failed because the predeclared cross-scale Spearman was approximately 0.48696 versus a frozen 0.50 threshold. This supplement is post-hoc diagnostic analysis and does not revise or re-authorize V3.3.

Source manifest: `artifacts/v3.3-analysis-supplement/SOURCE_EVIDENCE_MANIFEST.json`.

Models use the archived 256/64/64 split. Three bounded families were fit on train, selected once on calibration, and only the selected model was evaluated on test. They are not deployable V3.3 gates and cannot be used for V3.3 training.

- A_u_reference: selected ridge; RMSE 0.0298, R2 -0.0477, rho 0.1598; above-null criterion=False.
- B_material_harmful: selected random_forest; AUROC 0.6448, AUPRC 0.5107, balanced accuracy 0.6042; above-null criterion=True.
- C_sign_flip: selected small_mlp; AUROC 0.6133, AUPRC 0.4842, balanced accuracy 0.5559; above-null criterion=True.
- D_absolute_rank_instability: selected small_mlp; RMSE 84.3541, R2 -0.0594, rho -0.1049; above-null criterion=False.

Permutation importance is emitted only for the pre-specified above-null rule. Feature correlations, shared neighborhoods, fixed-base labels, and layout/split confounding prevent causal or deployment interpretation. No automatically discovered rule survived as an adjusted test association. Automatic rules use depth <=2 (within the maximum 3), no identifiers or answers, and are exploratory.
