# V3.3 premeasurement resource review

Evidence class: PROJECTED, until replaced by measured phase accounting.

The 16 GiB physical GPU passed CP01 using the pinned 2B BF16 student with FP32
LoRA adapters and the 4B NF4 teacher. Qualification artifacts retain measured
VRAM and wrapper telemetry. New raw data, logits, recovery states and adapters
are stored exclusively under the V3.3 heavy namespace.

Retain the requested primary breadth: 4000 bridge pool, 2000 OPD pool, 1000
candidate pool, 384 direct labels and an independent 1000-row neighborhood pool,
plus 1000 long-horizon development rows. Neighborhood size is the recommended
lower bound of eight. A 64-update bridge initializes the fixed utility state;
this is not the subsequently selected long-horizon efficacy training horizon.

Direct labeling requires approximately 9,216 held-out forward evaluations
(baseline and two perturbations, eight neighbors), 384 student rollouts/KD
gradients, 384 teacher scoring/diagnostic generations and 384 ground-truth
gradient diagnostics. Allow initially four GPU hours, with a resource review
using measured candidate durations before increasing that envelope. Candidate
records are fsynced individually, with exact base restoration and per-candidate
RNG resets; bridge recovery states are saved every 16 updates. Mining may use
bounded chunks without changing order, parameters, or labels.

Optional influence-style and reducible-holdout-loss baselines are deferred in
favor of complete primary labels, stability checks and the mandatory oracle
gate. No oracle/gate/confirmatory compute is authorized by an estimate alone.
CP02, CP03 and CP04 must actually pass. No protected rows are generated here.

Projected downstream scope if gates pass: at most three oracle policies and
three gate families; development horizon ladder 32/64/128/256 under a plateau
rule to be locked before those runs; at least three genuine confirmatory seeds,
five only if the pre-freeze estimate permits. All mining, gate fitting, teacher
queries, discarded candidates and retention overhead will be accounted for.

Measured-prefix review: the first 16 candidates averaged 41.963 seconds
(median 51.211). Remaining time projects to 4.29 hours at that mean or 7.29 hours
at the slowest observed duration. This prefix is not representative of every
task family. The next phase is bounded at eight hours and retains every planned
candidate and every scientific criterion. Separate-process replay matched the
original scientific fields exactly. One versus 16 CPU threads also matched but
showed no full-measurement speed benefit, so the original runtime is retained.
