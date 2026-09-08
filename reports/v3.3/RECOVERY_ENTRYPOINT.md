# Resume VLM-Forge 3.3 after interruption

Verify repository `/mnt/c/Users/bjw-0/Downloads/vlm-forge`, current branch
`v3.3-followup`, and historical V3.2 tag target
`0e5c1d794c9e4dc0792e0e80bc7e1ac6c8969fb4`. Preserve all existing files and edits.
Read `VLMFORGE_CODEX_MASTER_V3_3.md`, the V3.3 protocol identity, checkpoint LATEST
and status, and this protocol's heavy `phases/` records. Do not invoke the
historical V3.1 controller or V3.2 resume scripts.

The heavy namespace is:
`/home/bjw-0/vlm-forge-heavy/v3.3/f96fd90d6ac148503072428080e51e8868959836f2680058e17b0256c17d85c3/`.

Before any GPU recovery, inspect actual host processes and owner-lock state via
reviewed host access. A sandbox process list may not show a still-running host
GPU process. Never launch a second independent heavy GPU owner. Mark a genuinely
stale RUNNING phase INTERRUPTED in a new artifact while preserving its START.

The first 16 utility records completed successfully. A separate-process replay
of the first candidate matched all compared scientific fields exactly under both
16 and one CPU thread. Original labels were unchanged; original runtime remains
selected. `artifacts/v3.3/utility/PROCESS_RECOVERY_QUALIFICATION.json` and its raw
engineering namespace preserve the evidence. Further completed records may exist;
use the actual hash-verified prefix, not the historical count in this paragraph.

Run read-only integrity replay before recovery:
`bash bootstrap/vlmforge-v33-run.sh -m vlmforge.v33.integrity`.
For a valid complete-candidate prefix, the phase runner restores the frozen base
and resumes at the next frozen candidate automatically. All scientific source
hashes must match PREMEASUREMENT_FREEZE.json. Use the reviewed GPU wrapper and
the existing `vlmforge.v33.phase` entrypoint; retain its bounded timeout and
record the new attempt. Do not alter etas, labels, mappings or thresholds.

After all 384 labels, the runner computes CP02. A failed scientific gate prohibits
oracle/learned-gate expansion and requires terminal analysis/release. A PASS
continues automatically to the predeclared oracle pilot. No protected V3.3 rows
may be generated/accessed before CP07 PASS. Never overwrite a completed terminal
protocol namespace.
