# Data card

## ForgeMM-Synth

ForgeMM is locally generated after model release (E0) with machine-verifiable answers. Development has 320 rows across five roles and eight task families. The protected set has 64 rows, eight per family, generated only after CP05 from structurally different predeclared families. Protected/development overlap audits found zero exact or thresholded near duplicates.

## Public evaluation

- MathVision testmini: pinned revision, deterministic 128-row subset, E3, evaluation only.
- MMLU: pinned HF mirror plus official-code license provenance, four rows per subject (228), E3, evaluation only.
- ARC-Challenge: pinned revision, deterministic 256-row subset, E3, evaluation only.
- We-Math 2.0: license/source status remained UNKNOWN and was excluded fail-closed.

The three rows seen during pre-freeze schema inspection were excluded. Raw restricted/public data is not redistributed in the local release. Exact revisions, hashes, permissions, and exposure classes are in `data/manifests/`.
