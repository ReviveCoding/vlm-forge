# V3.3 reproducibility

The authoritative identity is in `artifacts/v3.3/PROTOCOL_IDENTITY.json`.
The premeasurement freeze binds the direct target, eta values, neighborhood
contract, oracle criterion, development config, audit, measurement code and
reused historical helper source before the first scientific training update.
This is distinct from the future CP06 confirmatory freeze, which requires
successful development gates.

Pinned models are Qwen3-VL-2B-Instruct revision
`89644892e4d85e24eaac8bacfd4f463576704203` and Qwen3-VL-4B-Instruct revision
`ebb281ec70b05090aa6165b016eac8ec08e71b17`. CP01 replays their complete local
file manifests, not just configuration metadata. It records installed versions,
CUDA telemetry and disposable engineering results separately from science.

Development rows are Parquet and DuckDB; mapping IDs and hashes were persisted
before CUDA utility measurement. The exact data-generation source at build time
is retained as `artifacts/v3.3/data/generator_at_build.py.txt`; subsequent local
variable renames/type annotations did not change generated pixels or row bytes.
Use `bash bootstrap/vlmforge-v33-run.sh -m vlmforge.v33.integrity` for read-only
checkpoint, frozen-source, canonical-data, raw-label and historical hash replay
once the utility evidence exists.

Reexecution requires the documented WSL repository and heavy-root paths and a
fresh evidence namespace/environment. Do not overwrite a completed archival
namespace. Required model files, large synthetic rows, raw logits and adapters
are deliberately outside the local release. Reproduction therefore requires
those local assets or separately licensed exact-revision acquisition.

All CUDA commands use reviewed `bootstrap/vlmforge-gpu-run.sh` ownership and
telemetry. A utility chunk invokes `bash bootstrap/vlmforge-v33-run.sh -m
vlmforge.v33.phase --limit N` through that wrapper. A chunk changes only the
number of consecutively processed frozen candidates; it does not change order,
state, seeds, eta, labels, or thresholds. A completed chunk with a verified
prefix is resumable at the next candidate. Never reuse this command over a
terminal completed study.

Unit tests verify data determinism/semantics and record-prefix integrity.
GPU utility measurements remain empirical runtime evidence, not a claim of
complete unit coverage. Hosted CPU checks do not represent GPU retraining.

Final software/package checks are in `artifacts/v3.3/analysis/SOFTWARE_QUALITY_FINAL.json`.
Earlier broad source archives are retained but invalid for release, as recorded
in `PACKAGE_EXPOSURE_CORRECTION.json`. The corrected installable package includes
source, tests, package metadata and license text only. The separate audited local
research release includes the allowlisted V3.3 reports and control evidence.
