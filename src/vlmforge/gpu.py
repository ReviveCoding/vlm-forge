from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vlmforge.io import atomic_write_json


def qualify(output: Path, seed: int = 1729) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU fallback is prohibited")
    if torch.cuda.device_count() < 1:
        raise RuntimeError("No CUDA devices")
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    if "RTX 4090 Laptop GPU" not in name:
        raise RuntimeError(f"Unexpected GPU: {name}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unsupported")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats(device)
    layer = torch.nn.Linear(2048, 2048, bias=True, device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-3)
    before = layer.weight.detach().float().clone()
    losses: list[float] = []
    grad_norms: list[float] = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        inputs = torch.randn(32, 2048, device=device, dtype=torch.bfloat16)
        target = torch.randn(32, 2048, device=device, dtype=torch.bfloat16)
        loss = torch.nn.functional.mse_loss(layer(inputs).float(), target.float())
        loss.backward()  # type: ignore[no-untyped-call]
        grad_norm = torch.nn.utils.clip_grad_norm_(layer.parameters(), 10.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        grad_norms.append(float(grad_norm.detach()))
    update_norm = float((layer.weight.detach().float() - before).norm())
    finite = all(math.isfinite(x) for x in losses + grad_norms + [update_norm])
    result = {
        "evidence_class": "MEASURED",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": True,
        "device_count": torch.cuda.device_count(),
        "device": "cuda:0",
        "device_name": name,
        "bf16_supported": True,
        "forward_pass": True,
        "backward_pass": True,
        "optimizer_update": update_norm > 0,
        "parameter_update_norm": update_norm,
        "losses": losses,
        "gradient_norms": grad_norms,
        "all_finite": finite,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
    if not finite or update_norm <= 0:
        raise RuntimeError(f"CUDA qualification failed: {result}")
    atomic_write_json(output, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    qualify_parser = sub.add_parser("qualify")
    qualify_parser.add_argument("--output", type=Path, required=True)
    qualify_parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args(argv)
    if args.command == "qualify":
        print(json.dumps(qualify(args.output, args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
