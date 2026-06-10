# Plan: Multi-Task ChromBPNet for P6a + P21a

## Context

ChromBPNet hard-codes `num_tasks=1` in its model architecture. To train a single model that jointly predicts ATAC-seq accessibility for multiple developmental timepoints (P6a and P21a as a prototype), the ChromBPNet source at `/data/qlyu/code/chrombpnet/` must be modified. The goal is a shared dilated-convolution encoder with per-timepoint output heads, enabling directly comparable contribution scores across development.

Both required bigwig files already exist from prior single-task runs:
- `data/v1l23/chrombpnet_models/P6a/auxiliary/data_unstranded.bw`
- `data/v1l23/chrombpnet_models/P21a/auxiliary/data_unstranded.bw`

All other inputs (peaks, nonpeaks, splits, bias model) are shared and unchanged.

---

## Files to Modify

All in `/data/qlyu/code/chrombpnet_multitask/chrombpnet/training/`:

| File | Change |
|------|--------|
| `models/bpnet_model.py` | Make `num_tasks` a function parameter (default 1) |
| `models/chrombpnet_with_bias_model.py` | Same; broadcast shared bias across all tasks |
| `utils/data_utils.py` | Extend `load_data()` to accept a list of bigwig files |
| `data_generators/batchgen_generator.py` | Extend `ChromBPNetBatchGenerator` to return per-task targets |

New files to create:
- `scripts/run_multitask_train.py` — Python script that calls ChromBPNet internals directly (bypasses CLI, which need not be modified)
- `scripts/s08_run_multitask_chrombpnet.sh` — HPC launcher shell script

---

## Implementation Steps

### Step 1 — Modify `bpnet_model.py`

In the model builder function, change:
```python
num_tasks = 1  # not using multi tasking
```
to a parameter `num_tasks=1` passed in from the caller.

The two output layers already use `num_tasks` as their output dimension:
- Profile head: `Conv1D(filters=num_tasks, kernel_size=75)` → shape `[batch, outputlen, num_tasks]`
- Counts head: `Dense(num_tasks)` → shape `[batch, num_tasks]`

No further changes needed; with `num_tasks=2` the model automatically has two sets of outputs stacked in the last dimension.

### Step 2 — Modify `chrombpnet_with_bias_model.py`

Pass `num_tasks` through to the BPNet constructor. The bias model predicts shape `[batch, outputlen, 1]` (profile) and `[batch, 1]` (counts) — the same Tn5 bias applies equally to all tasks, so broadcast (tile) the bias outputs across all `num_tasks` before adding to the nobias outputs.

Loss compilation changes from:
```python
model.compile(loss=[multinomial_nll, 'mse'], loss_weights=[1, clw])
```
to (for 2 tasks):
```python
model.compile(
    loss=[multinomial_nll, multinomial_nll, 'mse', 'mse'],
    loss_weights=[1, 1, clw, clw]
)
```

### Step 3 — Modify `data_utils.py`

Change `load_data(... cts_bw_file ...)` signature to accept `cts_bw_files` (a list). Return a list of count arrays, one per bigwig, all aligned to the same genomic regions. Preserve backward compatibility: if a single string is passed, wrap it in a list.

### Step 4 — Modify `batchgen_generator.py`

`ChromBPNetBatchGenerator.__init__()` currently takes `cts_bw_file` (single path). Change to `cts_bw_files` (list). Store per-task count arrays. In `__getitem__`, return:
```python
targets = []
for task_cts in batch_cts_list:
    targets.append(task_cts)                                       # profile targets
    targets.append(np.log(1 + task_cts.sum(-1, keepdims=True)))   # counts targets
return (batch_seq, targets)
# → targets = [profile_P6a, profile_P21a, counts_P6a, counts_P21a]
```
Also update `crop_revcomp_data()` to apply the same random crop/flip consistently across all tasks.

### Step 5 — Create `scripts/run_multitask_train.py`

A standalone Python script (run under the `chrombpnet_mt` conda env) that:
1. Calls the modified `getModelGivenModelOptionsAndWeightInits()` with `num_tasks=2`
2. Instantiates `ChromBPNetBatchGenerator` with both bigwig paths
3. Runs `model.fit()` with standard callbacks (ModelCheckpoint, EarlyStopping, CSVLogger)
4. Saves the trained model to `$OUTDIR/models/multitask_chrombpnet.h5`

Key hardcoded paths as capitalized variables at the top:
```python
GENOME     = "data/v1l23/ref/mm10.fa"
CHROMSIZES = "data/v1l23/ref/mm10.chrom.sizes"
PEAKS      = "data/v1l23/peaks/peaks_no_blacklist_10col.bed"
NONPEAKS   = "data/v1l23/peaks/output_negatives.bed"
SPLITS     = "data/v1l23/splits/fold_0.json"
BIAS       = "data/v1l23/bias_models/bias_model_l23/models/l23_bias.h5"
BW_P6A     = "data/v1l23/chrombpnet_models/P6a/auxiliary/data_unstranded.bw"
BW_P21A    = "data/v1l23/chrombpnet_models/P21a/auxiliary/data_unstranded.bw"
OUTDIR     = "data/v1l23/chrombpnet_models/multitask_P6a_P21a"
```

### Step 6 — Create `scripts/s08_run_multitask_chrombpnet.sh`

HPC shell script that activates the `chrombpnet_mt` conda env and runs `python scripts/run_multitask_train.py` from the project root, capturing stdout/stderr to `logs/`.

---

## Post-Training: Interpretation

1. Run `chrombpnet contribs_bw` for each task (using task-specific output indices) → two contribution score bigwig sets
2. Run TFModisco on each task's profile contribution scores independently
3. Compare motif sets between P6a and P21a tasks

---

## Verification

1. **Sanity check**: Training loss for both tasks decreases over epochs in `epoch_loss.csv`
2. **Performance check**: Evaluate each task head separately — expect pearsonr ≥ 0.70 for both (consistent with single-task ~0.739)
3. **Motif check**: TFModisco should recover EGR2 dominant for P21a task and CTCF dominant for P6a task
4. **Regression check**: `bpnet_model.py` with default `num_tasks=1` must produce identical architecture to the original
