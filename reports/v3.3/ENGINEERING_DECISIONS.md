# V3.3 engineering decisions before scientific outcomes

CP01 attempt 01 passed evaluator and LoRA engineering subchecks but failed the
disposable QLoRA CE check because a generated target retained PyTorch inference
tensor status. Attempt 02 cloned that target and passed all qualification
requirements. Attempt 01, its raw scores, adapter and failure remain preserved.
This is an operational correction, not a negative scientific result.

Historical helper semantics were inspected before reuse. The conditional option
scorer receives question/options/labels only, never answer-key metadata. CP01
retested deterministic scores, batching and reverse-order fixtures. CPU/GPU
parity refers only to a synthetic FP32 scoring kernel, not CPU model inference.

The new synthetic generator makes numerical chart values explicit, avoids
ambiguous hidden/occluded counts, and uses labeled coordinate transformations.
It preserves the eight requested task families while establishing a fresh
V3.3 identity and generation seeds. Semantic-instance hashes omit cosmetic
layout/jitter. Exact images and semantic instances are unique across development
roles. Candidate-to-neighborhood matching additionally rejects equal normalized
answers and near images under two fixed image-distance tests.

The utility perturbation uses normalized FP32 adapter gradients, with fixed L2
steps 0.01 and 0.02. Base-model arithmetic remains BF16 as qualified; numerical
noise is therefore part of the measured stability question. Neither step may be
changed after utility labels are observed. Material loss change is predeclared
at 0.001 nats per answer token.
