# Option: Task Embeddings for Inter-Task Structure

## What It Is

Learn a vector `e_i ∈ R^d` for each task (timepoint). Inject it into the shared tower output
before the task heads using **FiLM conditioning** (Feature-wise Linear Modulation):

```
x_conditioned_i = γ_i(e_i) ⊙ x  +  β_i(e_i)
```

where `γ_i, β_i ∈ R^filters` are linear projections of `e_i`, and `x` is the dilated-conv
tower output `[batch, seq_len, filters]`. Each task head then operates on its own
conditioned representation rather than the raw shared `x`.

This means the model no longer just learns "what sequence features matter" globally — it
learns "what sequence features matter *for this developmental stage*."

---

## Pros in Our Setting

- **Continuous developmental space**: embeddings can be initialised from pseudotime or
  RNA-seq PCA distances (P8 → P10 → P14 → P21), giving the model a prior on ordering.
- **Interpolation**: a hypothetical intermediate timepoint can be queried by interpolating
  `e_i` between two known embeddings without retraining.
- **Scales gracefully**: adding a 5th or 6th timepoint requires only a new embedding vector
  and minimal retraining — the FiLM projection weights are shared.
- **Explicit representation**: the embedding space can be inspected post-hoc to ask whether
  the model learned a biologically sensible ordering.
- **Stronger inductive bias than regularisation**: rather than penalising weight differences,
  the shared γ/β projection forces the model to explain inter-task variation through a
  low-dimensional bottleneck.

## Cons in Our Setting

- **Architecture change**: requires modifying `bpnet_model.py` to add FiLM layers and
  per-task forward passes (or a vectorised equivalent). Non-trivial.
- **More hyperparameters**: embedding dimension `d` and whether to initialise from biology
  or random. Wrong `d` → underfitting (too small) or ignoring the embedding (too large).
- **Embeddings need signal to learn**: with only 2 tasks (P8, P21) the embedding space
  is a single scalar — meaningless. Becomes useful at 3+ tasks with diversity.
- **Interpretation of contribution scores changes**: per-task contribution scores now reflect
  both the shared tower AND the FiLM modulation, making it harder to attribute a score
  purely to sequence.
- **Training instability risk**: FiLM initialised poorly can suppress or amplify tower
  activations early in training.

---

## High-Level Implementation Plan

### Step 1 — Add FiLM layer to `bpnet_model.py`

File: `/data/qlyu/code/chrombpnet_multitask/chrombpnet/training/models/bpnet_model.py`

After the dilated conv tower produces `x ∈ [batch, seq_len, filters]`, add:

```python
# Task embedding matrix: [num_tasks, embed_dim]
task_emb = Embedding(num_tasks, embed_dim, name='task_embeddings')

# Per-task FiLM conditioning
task_outputs = []
for i in range(num_tasks):
    # e_i: [1, embed_dim] → broadcast over batch and seq_len
    e_i = task_emb(tf.constant([i]))                      # [1, embed_dim]
    gamma_i = Dense(filters, use_bias=False)(e_i)         # [1, filters]
    beta_i  = Dense(filters, use_bias=False)(e_i)         # [1, filters]
    x_i = x * (1.0 + gamma_i) + beta_i                   # [batch, seq_len, filters]
    task_outputs.append(x_i)
```

Then apply the profile Conv1D and counts Dense **per task** on `x_i` (each producing a
`[batch, out_len]` profile and `[batch, 1]` count), and concatenate outputs.

Note: the γ/β Dense layers should be shared across tasks (same projection weights, different
embedding inputs) to keep the number of new parameters at `2 × embed_dim × filters`.

### Step 2 — Propagate `embed_dim` through `chrombpnet_with_bias_model.py`

File: `/data/qlyu/code/chrombpnet_multitask/chrombpnet/training/models/chrombpnet_with_bias_model.py`

Add `embed_dim` to `model_params` and pass to `bpnet_model()`. The bias correction
(add bias profile / logsumexp counts) is applied per task exactly as now.

### Step 3 — Expose `embed_dim` in `run_multitask_train.py`

Add `embed_dim` to `MODEL_PARAMS` (e.g. `embed_dim: 8`). Optionally add
`TASK_EMBEDDING_INIT` (path to a `.npy` of shape `[num_tasks, embed_dim]`) to warm-start
from RNA-seq PCA coordinates.

### Step 4 — Initialisation from biology (optional but recommended)

Compute pairwise RNA-seq cosine distances between timepoints → PCA to `embed_dim`
dimensions → save as `.npy` → load and set `task_emb.set_weights([init_matrix])` after
model construction.

### Step 5 — Interpretation adjustment

In `run_multitask_interpret.py`, the per-task slice model (`task_i_nobias.h5`) already
captures the full forward pass for task i. No changes needed to the interpretation pipeline
— contribution scores will automatically reflect FiLM modulation.

---

## Verification

1. With `embed_dim=0` (FiLM disabled), model should reproduce identical architecture and
   performance to current multitask baseline.
2. After training, inspect `task_emb.get_weights()[0]` — expect P8 and P21 to be furthest
   apart if initialised from scratch with sufficient diversity.
3. Interpolate `e_interp = 0.5*(e_P8 + e_P21)`, feed a test sequence → check that
   predicted profile is intermediate between P8 and P21 predictions.
4. Eval metrics (pearsonr, JSD) should match or exceed the baseline multitask model.
