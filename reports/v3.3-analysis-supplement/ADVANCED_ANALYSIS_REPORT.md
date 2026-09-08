# V3.3 Advanced Analysis Supplement — advanced analysis report

Evidence class: `POSTHOC_DERIVED`.

V3.3 remains COMPLETE_ITERATE_NEW_PROTOCOL. The archived CP02 gate failed because the predeclared cross-scale Spearman was approximately 0.48696 versus a frozen 0.50 threshold. This supplement is post-hoc diagnostic analysis and does not revise or re-authorize V3.3.

Source manifest: `artifacts/v3.3-analysis-supplement/SOURCE_EVIDENCE_MANIFEST.json`.

## Reconstruction

Raw JSONL, archived Parquet and archived DuckDB are exactly equal for all 384 ordered candidates. The supplement reconstructs 384 candidate rows and 6,144 candidate-neighbor-scale rows; pair means reproduce every stored utility to <=1e-12. All 9,000 development image hashes, 384 mappings, 13 frozen-source hashes, three historical tags, and the V3.3 local release replayed.

## Global result

	Spearman=0.48695895, Kendall tau-b=0.34802002, Pearson magnitude diagnostic=0.60227749, sign agreement=0.67708333. Material states at eta 0.02 are 177 positive, 188 harmful, and 19 neutral. The archived 2,000-resample candidate interval is [0.4014, 0.5670]. The new task-stratified 5,000-resample descriptive interval is [0.3979, 0.5714]; permutation p=0.0002. None is confirmatory for CP02.

## Mechanism review

{
  "supplement_protocol_id": "69600cd6a17c7de1d98112ce9d89e04f1633926494b0672de5f279e596877e20",
  "source_v33_commit": "e893572f694e95c582606a1bc414bf38b4fb5f6a",
  "evidence_class": "POSTHOC_DERIVED",
  "source_manifest": "artifacts/v3.3-analysis-supplement/SOURCE_EVIDENCE_MANIFEST.json",
  "timestamp": "2026-09-08T22:39:02.116882+00:00",
  "selected": [
    "B_SLICE_CONCENTRATED_INSTABILITY",
    "A_GLOBAL_NONLINEARITY",
    "G_MIXED_NO_SINGLE_SIMPLE_MECHANISM"
  ],
  "evidence": [
    {
      "mechanism": "B",
      "support": "task rho range 0.218 to 0.724",
      "contrary": "every task contains both utility signs",
      "n": "48 per task",
      "uncertainty": "descriptive 5000-resample intervals"
    },
    {
      "mechanism": "A",
      "support": "absolute curvature versus rank shift rho 0.5854",
      "contrary": "only two eta scales; curvature is a finite-difference diagnostic",
      "n": 384,
      "uncertainty": "continuous response not identified"
    }
  ],
  "claim_limit": "Localization is post-hoc and cannot revise CP02 or establish causal mechanisms."
}

Gate split and layout are structurally confounded. Shared neighborhoods invalidate naive candidate-independence assumptions for pair outcomes; two-way clustered regression is therefore primary for pair coefficients. Only two eta scales exist, so curvature is an algebraic finite-difference diagnostic, not a fitted response function. See the focused reports and machine-readable ledger for complete favorable, unfavorable, low-N, and multiplicity-adjusted results.

MAD robust scores, untrimmed, 1/99-percent winsorized, and extreme-case-excluded sensitivity results are retained. No outlier was removed from the primary reconstruction.
