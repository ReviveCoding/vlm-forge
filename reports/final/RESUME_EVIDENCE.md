# Resume evidence

The controller state, phase ledger, failure ledger, command ledger, resource ledger, and protocol identity are under `artifacts/controller/`. Project checkpoints CP00–CP09 are immutable attempt directories with manifests and checksums. Training recovery manifests are stored with each heavy run.

The run history preserves an interrupted early backend attempt and resumed execution after host restart. Confirmatory and protected phases completed without outcome-based restarts. Protected evaluation supports row-level resumption from `.partial.jsonl`; completed raw files are atomically renamed and hashed before summaries.

At release, `python -m vlmforge.controller run-all --resume` reports no incomplete checkpoint.
