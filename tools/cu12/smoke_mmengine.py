#!/usr/bin/env python3
"""mmengine cu12 GPU smoke: build a tiny mmengine BaseModule and run it on CUDA.

mmengine has no CUDA ops of its own, so this proves the cu12 env is wired up:
mmengine imports, its Registry/BaseModule work, and a conv forward runs on the GPU.

    uv run python tools/cu12/smoke_mmengine.py --output-json /tmp/smoke_mmengine.json
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _smoke_common import run_smoke, standard_argv  # noqa: E402


def runner() -> dict[str, Any]:
    import torch
    from mmengine.model import BaseModule

    class TinyNet(BaseModule):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    net = TinyNet().cuda()
    net.init_weights()
    x = torch.rand(1, 3, 16, 16, device="cuda")
    y = net(x)
    torch.cuda.synchronize()
    return {
        "op": "mmengine.model.BaseModule(Conv2d).forward",
        "cuda_op_device": y.device.type,
        "output_shape": list(y.shape),
        "output_dtype": str(y.dtype),
    }


def main() -> int:
    args = standard_argv("mmengine cu12 GPU smoke")
    return run_smoke(module_name="mmengine", runner=runner, output_json=args.output_json)


if __name__ == "__main__":
    sys.exit(main())
