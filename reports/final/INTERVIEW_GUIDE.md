# Interview guide

## Scientific design

1. Why distinguish strict current-policy OPD from stale or blockwise distillation?
2. Why is M4 oracle gating diagnostic rather than deployable?
3. Why can high gate AUROC fail to improve the downstream student?
4. What does structural holdout add beyond changing the random seed?
5. Why are training seeds—not evaluation examples—the key replication unit?

## Integrity decisions

1. How was the pre-freeze row-access incident handled?
2. Why was the text parser not repaired after protected results were seen?
3. How did the versioned analysis repair preserve every prediction and score?
4. Why does formal retention noninferiority not establish capability retention here?
5. Why is RETAIN_BASELINE a successful scientific completion state?

## Engineering

1. How were model/tokenizer compatibility and aligned JSD verified?
2. How do project checkpoints differ from training recovery checkpoints?
3. What prevents silent CPU fallback and concurrent GPU ownership?
4. How are heavy artifacts separated from the Windows-backed repository?
5. Which compute mismatches weaken the M7-versus-M3 claim?
