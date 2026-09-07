# Experiment card

Protocol: `cde8636f132443086eb856ccb29a791a7cd0db30f997d97cee11337af2d4c52e`.

Primary comparator/candidate: M3 uniform strict OPD versus M7 deployable learned RG-OPD plus R1 replay. Seeds: 1729, 2718, 3141. Initialization, models, generation, prompt pool, image preprocessing, optimizer steps, and teacher-call count were frozen. Teacher-token and effective-token counts differed and are reported.

Primary metric: equal-weight mean of MathVision and fresh structural ForgeMM seed-mean accuracy. Inference is paired by example. Uncertainty uses 10,000 hierarchical paired bootstrap replicates. Secondary exact McNemar tests use Holm correction.

Outcome: RETAIN_BASELINE. Effect −0.0078125, 95% CI [−0.03125, +0.01302]. No seed was omitted. Protected prompts, parser, gate, threshold, and models were not changed after exposure.
