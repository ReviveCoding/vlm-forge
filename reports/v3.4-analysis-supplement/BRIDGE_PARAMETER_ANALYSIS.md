# Bridge Parameter Analysis

VLM-Forge 3.4 remains COMPLETE_ITERATE_NEW_PROTOCOL. V34-CP05 failed its frozen cross-state replication gate. This Advanced Analysis Supplement is post-hoc diagnostic work and does not revise, reopen, or re-authorize V3.4.

Immutable LoRA tensors were read on CPU after hash replay. Only three state pairs exist, so no inferential parameter-distance/utility correlation is attempted.

| left_state | right_state | global_l2 | cosine | relative_l2 | q_proj_l2 | v_proj_l2 | parameter_pair_n | inferential_correlation_prohibited | evidence_class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | S2 | 17.383562774693434 | -0.0002309773999617 | 1.4135905955895631 | 12.295664123482702 | 12.288405043137516 | 3 | True | POSTHOC_DERIVED |
| S1 | S3 | 17.39449334613878 | -8.325349780392186e-05 | 1.4144794440494464 | 12.29518853092747 | 12.304338168215953 | 3 | True | POSTHOC_DERIVED |
| S2 | S3 | 17.37230696883626 | 0.0013565970997798 | 1.4142481601496129 | 12.287771352920338 | 12.280379660166338 | 3 | True | POSTHOC_DERIVED |
