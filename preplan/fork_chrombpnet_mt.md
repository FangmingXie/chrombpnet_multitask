# Plan: Fork ChromBPNet and Create chrombpnet_mt Environment

## Context

The `chrombpnet` conda env uses `/data/qlyu/code/chrombpnet/` in editable mode (`pip install -e .`). Modifying that source directly would affect all existing single-task pipelines (P6a, P21a, P10, etc.). This plan forks the source into a separate repo and installs it in a new isolated conda env `chrombpnet_mt`, leaving the original completely untouched.

---

## Steps

### Step 1 — Fork the source repo

```bash
cp -r /data/qlyu/code/chrombpnet /data/qlyu/code/chrombpnet_multitask
cd /data/qlyu/code/chrombpnet_multitask
git init
git add .
git commit -m "fork from chrombpnet for multi-task extension"
```

This gives a clean baseline commit. All subsequent multi-task changes will be tracked as diffs against it.

### Step 2 — Create the new conda env

```bash
conda create -n chrombpnet_mt --clone chrombpnet
```

Cloning the existing env preserves all pinned dependencies (TensorFlow, pyBigWig, pyfaidx, etc.) without having to re-resolve them.

### Step 3 — Install the fork in editable mode

```bash
conda run -n chrombpnet_mt pip install -e /data/qlyu/code/chrombpnet_multitask
```

Verify it points to the fork:
```bash
conda run -n chrombpnet_mt python -c "import chrombpnet; print(chrombpnet.__file__)"
# Expected: /data/qlyu/code/chrombpnet_multitask/chrombpnet/__init__.py
```

### Step 4 — Verify original env is untouched

```bash
conda run -n chrombpnet python -c "import chrombpnet; print(chrombpnet.__file__)"
# Must still show: /data/qlyu/code/chrombpnet/chrombpnet/__init__.py
```

### Step 5 — Update the multi-task training script

In `scripts/s08_run_multitask_chrombpnet.sh`, activate `chrombpnet_mt` instead of `chrombpnet`:
```bash
source /home/qlyu/miniforge3/etc/profile.d/conda.sh && conda activate chrombpnet_mt
```

All other single-task scripts (`s05_v2_run_chrombpnet.sh`, `s07_run_chrombpnet.sh`, etc.) remain unchanged — they still use `chrombpnet`.

---

## Result

| Env | Source | Used by |
|-----|--------|---------|
| `chrombpnet` | `/data/qlyu/code/chrombpnet/` | All existing single-task scripts |
| `chrombpnet_mt` | `/data/qlyu/code/chrombpnet_multitask/` | Multi-task training script only |

---

## Verification

```bash
# Both envs resolve to their own source
conda run -n chrombpnet    python -c "import chrombpnet; print(chrombpnet.__file__)"
conda run -n chrombpnet_mt python -c "import chrombpnet; print(chrombpnet.__file__)"

# chrombpnet_mt CLI works
conda run -n chrombpnet_mt chrombpnet --help

# Original single-task pipeline unaffected (dry-run check)
conda run -n chrombpnet chrombpnet pipeline --help
```
