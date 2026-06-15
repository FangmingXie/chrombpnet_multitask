# Option: Regularisation on Head Weights for Inter-Task Structure

## What It Is

Keep the current architecture exactly. Add a penalty to the training loss that encourages
temporally adjacent task heads to have similar weights:

```
L_total = L_data  +  λ × L_reg

L_reg = Σ_{adjacent pairs (i,j)} [ ||W_profile[:,i] - W_profile[:,j]||²
                                   + ||W_counts[:,i]  - W_counts[:,j]||²  ]
```

where:
- `W_profile ∈ R^{75 × filters × num_tasks}` — final Conv1D kernel, sliced per task
- `W_counts  ∈ R^{filters × num_tasks}` — final Dense kernel, sliced per task
- Adjacent pairs are defined by developmental ordering: (P8,P10), (P10,P14), (P14,P21)

λ=0 recovers the current independent-head model. λ→∞ forces all task heads to converge
to a single shared head.

---

## Pros in Our Setting

- **Zero architecture change**: only the loss function changes in one file
  (`chrombpnet_with_bias_model.py`). The rest of the pipeline is untouched.
- **Interpretable λ**: a single scalar controls how much developmental smoothness is
  enforced. Easy to ablate across λ ∈ {0, 0.01, 0.1, 1.0}.
- **Encodes known biology directly**: the ordering P8 < P10 < P14 < P21 is hard-coded
  into the adjacency list — no need to learn it from data.
- **Effective even with 2 tasks**: with P8 and P21 there is exactly one adjacent pair,
  and the regulariser still pulls the heads toward each other proportionally to λ.
- **Low implementation risk**: `model.add_loss()` in Keras applies regularisation on
  kernel tensors directly; well-tested pattern.

## Cons in Our Setting

- **Weight-space ≠ output-space smoothness**: similar head weights do not guarantee
  similar predictions — the shared tower can compensate by pushing representations in
  opposite directions for different tasks.
- **Regularises a small fraction of parameters**: the task-specific weights (final Conv1D
  + Dense) are ~0.1% of total parameters (6.4M shared + ~150K task-specific). Strong
  regularisation of these tiny layers may have negligible effect on behaviour.
- **No embedding to inspect**: unlike task embeddings, there is no low-dimensional
  object to visualise or initialise from biology — the structure is implicit.
- **λ tuning required**: wrong λ degrades task-specific expressiveness without gain.
  Requires a held-out validation run per λ value.
- **Adjacent-pair list is manual**: adding a new timepoint requires manually updating
  the adjacency list in the model code.

---

## High-Level Implementation Plan

### Step 1 — Add regularisation loss in `chrombpnet_with_bias_model.py`

File: `/data/qlyu/code/chrombpnet_multitask/chrombpnet/training/models/chrombpnet_with_bias_model.py`

After `model.compile(...)`, retrieve the kernel tensors and add the pairwise penalty:

```python
def add_temporal_regularisation(model, adjacency, lam):
    """
    adjacency: list of (i, j) index pairs for adjacent timepoints
    lam: regularisation strength
    """
    prof_kernel   = model.get_layer('wo_bias_bpnet_prof_out_precrop').kernel
    counts_kernel = model.get_layer('wo_bias_bpnet_logcount_predictions').kernel

    reg_loss = tf.constant(0.0)
    for i, j in adjacency:
        reg_loss += tf.reduce_sum(tf.square(prof_kernel[..., i]   - prof_kernel[..., j]))
        reg_loss += tf.reduce_sum(tf.square(counts_kernel[:, i]   - counts_kernel[:, j]))

    model.add_loss(lam * reg_loss)
```

Call this after `model.compile()` in `getModelGivenModelOptionsAndWeightInits()`.

### Step 2 — Expose `lambda` and `adjacency` in `run_multitask_train.py`

Add to `MODEL_PARAMS`:
```python
MODEL_PARAMS = {
    ...
    'temporal_reg_lambda': 0.1,
    'temporal_adjacency': [(0,1)],   # (P8, P21) for 2-task run; extend for 4-task
}
```

Pass through to `getModelGivenModelOptionsAndWeightInits()` which calls
`add_temporal_regularisation()`.

### Step 3 — Log regularisation loss separately (optional but recommended)

Wrap `lam * reg_loss` as a named metric so it appears in the training CSV log:
```python
model.add_metric(lam * reg_loss, name='temporal_reg', aggregation='mean')
```

This makes it easy to check whether the regulariser is active or negligible relative
to the data loss.

### Step 4 — Ablation runs

Run with `temporal_reg_lambda ∈ {0, 0.01, 0.1, 1.0}` and compare validation pearsonr
per task. The optimal λ is the largest value that does not degrade task-specific performance.

---

## Verification

1. With `lambda=0`, training loss and eval metrics must be identical to current baseline.
2. With `lambda > 0`, the `temporal_reg` metric in the CSV log should be non-zero and
   decrease over training.
3. After training, compute `||W_profile[:,P8] - W_profile[:,P21]||` — expect it to
   decrease monotonically with λ.
4. Check that task-specific pearsonr is not degraded vs baseline at the chosen λ.
