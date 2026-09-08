# Supplement reproducibility

Evidence class: `POSTHOC_DERIVED`.

V3.3 remains COMPLETE_ITERATE_NEW_PROTOCOL. The archived CP02 gate failed because the predeclared cross-scale Spearman was approximately 0.48696 versus a frozen 0.50 threshold. This supplement is post-hoc diagnostic analysis and does not revise or re-authorize V3.3.

Source manifest: `artifacts/v3.3-analysis-supplement/SOURCE_EVIDENCE_MANIFEST.json`.

Run `/home/bjw-0/vlm-forge-heavy/venvs/vlmforge/bin/python -m vlmforge.v33_analysis.cli analyze` only in a fresh supplement namespace after source verification. Seed is 33034001; package versions and license hashes are in the source manifest. Authoritative candidate and pair Parquet/DuckDB live under the supplement heavy namespace; aggregate CSV tables, reports, source, tests, and figure hashes enter the local release. Source V3.3 evidence is read-only. No raw logits are loaded. Token decoding uses archived IDs and tokenizer only, with no model forward pass. Checkpoints AS-CP00--AS-CP05 are supplement-only. Three preserved, unreleased implementation/review attempts are recorded under `artifacts/v3.3-analysis-supplement-attempt-0{1,2,3}-failed/ATTEMPT_FAILURE.json`; they produced no released scientific conclusion and were superseded by fresh protocol identities and full replays.
