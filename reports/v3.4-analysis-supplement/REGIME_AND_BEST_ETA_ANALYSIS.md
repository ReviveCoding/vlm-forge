# Regime and Best-Eta Analysis

VLM-Forge 3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL. V34-CP05 failed its frozen cross-state replication gate. This Advanced Analysis Supplement is post-hoc diagnostic work and does not revise, reopen, or re-authorize V3.4.

## Best eta

| cohort | left_state | right_state | n | curve_shape_agreement | material_sign_path_agreement | best_eta_exact_agreement | best_eta_adjacent_grid_agreement | practical_set_mean_jaccard | evidence_class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | S1 | S2 | 192 | 0.5052083333333334 | 0.4010416666666667 | 0.671875 | 0.828125 | 0.6158854166666666 | POSTHOC_DERIVED |
| development | S1 | S3 | 192 | 0.5052083333333334 | 0.3958333333333333 | 0.6458333333333334 | 0.84375 | 0.5889756944444445 | POSTHOC_DERIVED |
| development | S2 | S3 | 192 | 0.5260416666666666 | 0.4635416666666667 | 0.640625 | 0.796875 | 0.6462673611111112 | POSTHOC_DERIVED |
| sealed_replication | S1 | S2 | 64 | 0.40625 | 0.28125 | 0.609375 | 0.75 | 0.5065104166666667 | POSTHOC_DERIVED |
| sealed_replication | S1 | S3 | 64 | 0.359375 | 0.28125 | 0.515625 | 0.765625 | 0.4739583333333333 | POSTHOC_DERIVED |
| sealed_replication | S2 | S3 | 64 | 0.40625 | 0.40625 | 0.53125 | 0.78125 | 0.5104166666666666 | POSTHOC_DERIVED |

## One-step headroom

| cohort | eta_global_development_selected | mean_utility_at_global_eta | mean_candidate_state_best_utility | candidate_state_best_headroom | mean_state_specific_best_utility | mean_global_eta_regret | most_common_candidate_maximin_eta | mean_candidate_maximin_utility | mean_maximin_headroom_vs_global | claim_boundary | evidence_class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | 0.04 | 0.0462162667965063 | 0.0779173809182899 | 0.0317011141217836 | 0.0462162667965063 | 0.0317011141217836 | 0.04 | 0.0257393256806307 | 0.0532934990559647 | one-step measured counterfactual headroom only; no long-horizon actionability claim | POSTHOC_DERIVED |
| sealed_replication | 0.04 | 0.0279373879990212 | 0.0618392041699761 | 0.0339018161709548 | 0.029055331844039 | 0.0339018161709548 | 0.04 | 0.0154178737876946 | 0.0698945063148993 | one-step measured counterfactual headroom only; no long-horizon actionability claim | POSTHOC_DERIVED |

This is one-step measured counterfactual headroom only; no long-horizon actionability or Oracle benefit is claimed.
