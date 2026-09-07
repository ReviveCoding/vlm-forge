# VLM-Forge 3.2 limitations

- One-step validation has 32 examples and tests only a single predeclared normalized perturbation.
- The utility proxy is adapter-gradient cosine; it may omit magnitude, curvature, optimizer-state, and cross-example effects.
- G-U3 is teacher-informed post-query and cannot reduce teacher calls.
- Gate-fit validation is development-only and cannot substitute for downstream student improvement.
- M13, long-horizon curves, retention, confirmatory replication, robustness, reward integrity, and protected endpoints were not run after CP04 failed.
- CP01 validates evaluator behavior on bounded fixtures, not absolute MMLU/ARC performance.
- Overall statement coverage is 19%; GPU-pipeline unit coverage is not claimed even though final Ruff, strict Mypy, tests, build, and clean-install smoke pass.
