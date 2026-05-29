# Running this mmengine fork on cu12 (torch 2.1.0 + cu121)

Part of the OpenMMLab cu12 migration (end goal: train
`tomato_pipe_rgbd_rtmdet_obb_training` on cu12). Validated stack:
**Python 3.10 / torch 2.1.0+cu121 / mmengine 0.11.0rc2**.

## Quick start (uv)

```bash
just sync          # uv sync (cu12 deps) + put this mmengine source on the venv path (.pth)
just smoke         # tiny BaseModule conv forward on GPU -> success: true / cuda_op_device: cuda
just env-doctor    # GPU + torch/mmengine/numpy versions
```

`pyproject.toml` is a **virtual** uv project (`tool.uv.package = false`): `uv sync`
installs the cu12 dependency stack (torch/torchvision cu121, numpy<2, mmengine's
runtime deps, setuptools<81). mmengine is pure Python, so rather than a fragile
setuptools build, `just sync` adds the repo root to the venv via a `.pth` file —
`import mmengine` then resolves to this source tree (develop-style).
