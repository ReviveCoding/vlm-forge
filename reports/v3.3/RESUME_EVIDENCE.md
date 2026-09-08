# V3.3 recovery contract and evidence

Each GPU invocation has an immutable START record with command, PID, protocol,
source identity, timestamp and wrapper telemetry path. Normal exit creates an
immutable END with elapsed time and exit status. The wrapper independently logs
command start/end and samples utilization, memory and temperature every second.

Bridge training saves adapter, optimizer, Python/NumPy/Torch CPU and CUDA RNG
states every 16 updates. Those are recovery artifacts, not project checkpoints.
Full bridge resumption is not claimed as qualified; an interrupted bridge must
be retained and its incomplete phase explicitly recovered or rerun from the
same frozen settings after process inspection.

Direct-utility records are append-only and fsynced per complete candidate. Each
record includes both eta values, pre/post neighborhood losses, update norms,
features, candidate seed, exact base adapter identity, raw-logits hash and a
chained previous-record hash. Resume validates the candidate-order prefix,
mapping identity, protocol, base adapter and record hashes. Each candidate starts
with a fixed RNG seed and exact adapter restore. The first candidate measures
baseline repeatability and checks exact pre/post-perturbation baseline replay.

After a shutdown: inspect host processes and the single-owner lock; mark a stale
RUNNING attempt INTERRUPTED without altering its START; preserve telemetry,
partial labels, orphan logits and recovery states. A torn JSONL line or failed
identity/hash/order check is not silently discarded. Resume only a valid complete
prefix under qualified candidate-boundary semantics; otherwise retain invalid
partial evidence and rerun the incomplete measurement phase from the frozen
base. No eta, threshold, mapping or scientific setting changes on interruption.
