# VLM-Forge durable execution rules

- Authoritative repository: `/mnt/c/Users/bjw-0/Downloads/vlm-forge`.
- Heavy root: `/home/bjw-0/vlm-forge-heavy`; set `VLMFORGE_HEAVY_ROOT` to this path.
- Keep models, caches, raw/canonical row data, checkpoints, logits, rollouts, and large intermediates in the heavy root. Keep the Windows filesystem at or above 15 GiB free and the heavy filesystem at or above 100 GiB free.
- Preserve historical bootstrap and sandbox evidence. Never use destructive Git cleanup/reset operations or discard pre-existing edits.
- Scientific integrity is fail-closed: never fabricate results, silently substitute models/data/revisions, relabel stale rollouts as strict on-policy, omit valid negative seeds, or tune on protected outcomes.
- Evidence classes are `MEASURED`, `DERIVED`, `RESCORED`, `PROJECTED`, `PENDING`, and `UNSUPPORTED`. Only measured and defensible derived evidence may support headline claims.
- Licenses with `UNKNOWN` status cannot be used for training, evaluation, redistribution, or derivatives until their applicable permissions are verified. Code and model-weight licenses are separate records.
- Protected examples are generated/accessed only after CP05; protected outputs are immutable, hashed, and never used for tuning under the same protocol identity.
- Heavy model operations must never silently fall back to CPU. GPU phases use reviewed escalation and `bootstrap/vlmforge-gpu-run.sh`; there is one physical `cuda:0`. Do not enable a global sandbox bypass or legacy Landlock.
- GPU phases must record command identity, timestamps, exit status, utilization/VRAM/temperature telemetry, model/data/config identities, and raw evidence. Stop after two denials of the same indispensable bounded GPU phase.
- Full-distribution token KD requires compatible tokenizer vocabulary and semantics. Otherwise name the method sequence-level KD, not strict OPD.
- Project checkpoints and training recovery checkpoints are distinct. Project checkpoint artifacts are immutable per attempt and atomically written; invalid evidence is retained and marked invalid.
- Run formatting, lint, type checking, unit tests, packaging, license/exposure/leakage/freeze/hash/replay audits as applicable. Hosted CI must not imply GPU retraining.
- Do not push or publish externally without separate user authorization.

