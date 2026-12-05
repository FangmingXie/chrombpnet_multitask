import numpy as np
from tensorflow.keras.backend import int_shape
from tensorflow.keras.layers import Input, Cropping1D, add, Conv1D, GlobalAvgPool1D, Dense, Add, Concatenate, Lambda, Activation, Subtract
from chrombpnet.training.models.film_layers import (
    TileConditions, UntileConditions, SqueezeLast, ConditionEmbedding, FiLM
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model
from chrombpnet.training.utils.losses import multinomial_nll
import tensorflow as tf
import random as rn
import os

os.environ['PYTHONHASHSEED'] = '0'


def load_pretrained_bias(model_hdf5):
    from tensorflow.keras.models import load_model
    from tensorflow.keras.utils import get_custom_objects
    custom_objects = {"multinomial_nll": multinomial_nll, "tf": tf}
    get_custom_objects().update(custom_objects)
    pretrained_bias_model = load_model(model_hdf5)
    for layer in pretrained_bias_model.layers:
        layer.trainable = False
    return pretrained_bias_model


CONDITIONING_MODES = ('heads', 'film_all', 'film_output')


def bpnet_model(filters, n_dil_layers, sequence_len, out_pred_len, num_tasks=1,
                conditioning='heads', embed_dim=8, task=None):
    """Accessibility (no-bias) model.

    conditioning:
      'heads'       — shared trunk, one profile/counts head per task (num_tasks output channels).
      'film_all'    — one shared head; a learned task embedding modulates every conv layer via FiLM
                      (Conv1D -> FiLM -> ReLU), plan 10.
      'film_output' — one shared head; FiLM only on the tower output, before the head.
    task: None -> all tasks, outputs profile [B, L, T], counts [B, T] (FiLM modes tile the batch to B*T).
          i    -> FiLM modes only: condition i baked in, outputs profile [B, L], counts [B]
                  (same contract as the SliceTask models used for interpretation).
    """
    if conditioning not in CONDITIONING_MODES:
        raise ValueError(f"conditioning must be one of {CONDITIONING_MODES}, got {conditioning!r}")
    film = conditioning != 'heads'
    if task is not None and not film:
        raise ValueError("task=i is only supported for FiLM conditioning; use SliceTask for 'heads'")
    film_trunk = conditioning == 'film_all'
    tiled = film and task is None
    n_out = 1 if film else num_tasks

    conv1_kernel_size = 21
    profile_kernel_size = 75

    inp = Input(shape=(sequence_len, 4), name='sequence')
    x = TileConditions(num_tasks, name='wo_bias_tile_conditions')(inp) if tiled else inp
    if film:
        c = ConditionEmbedding(num_tasks, embed_dim, task=task, name='wo_bias_condition_embedding')(inp)

    def conv_block(h, name, film_name, **conv_kwargs):
        if not film_trunk:
            return Conv1D(filters, padding='valid', activation='relu', name=name, **conv_kwargs)(h)
        h = Conv1D(filters, padding='valid', activation=None, name=name, **conv_kwargs)(h)
        h = FiLM(name=film_name)([h, c])
        return Activation('relu', name=film_name + '_relu')(h)

    x = conv_block(x, 'wo_bias_bpnet_1st_conv', 'wo_bias_film_0', kernel_size=conv1_kernel_size)

    layer_names = [str(i) for i in range(1, n_dil_layers + 1)]
    for i in range(1, n_dil_layers + 1):
        conv_x = conv_block(x, 'wo_bias_bpnet_{}conv'.format(layer_names[i - 1]), f'wo_bias_film_{i}',
                            kernel_size=3, dilation_rate=2 ** i)

        x_len = int_shape(x)[1]
        conv_x_len = int_shape(conv_x)[1]
        assert (x_len - conv_x_len) % 2 == 0

        x = Cropping1D((x_len - conv_x_len) // 2, name="wo_bias_bpnet_{}crop".format(layer_names[i - 1]))(x)
        x = add([conv_x, x])

    if conditioning == 'film_output':
        x = FiLM(name='wo_bias_film_out')([x, c])

    # Profile head: [N, out_pred_len, n_out]
    prof_out_precrop = Conv1D(filters=n_out,
                              kernel_size=profile_kernel_size,
                              padding='valid',
                              name='wo_bias_bpnet_prof_out_precrop')(x)

    cropsize = int(int_shape(prof_out_precrop)[1] / 2) - int(out_pred_len / 2)
    assert cropsize >= 0
    assert int_shape(prof_out_precrop)[1] % 2 == 0

    profile_out = Cropping1D(cropsize, name='wo_bias_bpnet_logits_profile_predictions')(prof_out_precrop)

    # Counts head: [N, n_out]
    gap_combined_conv = GlobalAvgPool1D(name='gap')(x)
    count_out = Dense(n_out, name="wo_bias_bpnet_logcount_predictions")(gap_combined_conv)

    if tiled:
        profile_out = UntileConditions(num_tasks, name='wo_bias_untile_profile')(profile_out)  # [B, L, T]
        count_out = UntileConditions(num_tasks, name='wo_bias_untile_counts')(count_out)        # [B, T]
    elif task is not None:
        profile_out = SqueezeLast(name='wo_bias_squeeze_profile')(profile_out)  # [B, L]
        count_out = SqueezeLast(name='wo_bias_squeeze_counts')(count_out)        # [B]

    model = Model(inputs=[inp], outputs=[profile_out, count_out], name="model_wo_bias")
    return model


def model_params_architecture(model_params):
    """Architecture kwargs for bpnet_model() from a MODEL_PARAMS dict."""
    return dict(filters=int(model_params['filters']),
                n_dil_layers=int(model_params['n_dil_layers']),
                sequence_len=int(model_params['inputlen']),
                out_pred_len=int(model_params['outputlen']),
                conditioning=model_params.get('conditioning', 'heads'),
                embed_dim=int(model_params.get('embed_dim', 8)))


def build_single_task_nobias(model_params, num_tasks, task, weights_h5):
    """No-bias model for one condition of a FiLM model, weights copied by layer name from weights_h5
    (the trained *_nobias.h5). Outputs profile [B, L], counts [B]."""
    arch = model_params_architecture(model_params)
    if arch['conditioning'] == 'heads':
        raise ValueError("build_single_task_nobias is for FiLM models; use SliceTask for 'heads'")
    m = bpnet_model(num_tasks=num_tasks, task=task, **arch)
    m.load_weights(weights_h5, by_name=True)
    return m


def add_temporal_regularisation(model, adjacency, lam):
    """Penalise directional divergence between adjacent-timepoint task heads."""
    if lam < 0.0:
        raise ValueError(f"temporal_reg_lambda must be >= 0, got {lam}")
    if lam == 0.0 or not adjacency:
        return
    inner = model.get_layer("model_wo_bias")
    if not isinstance(inner, tf.keras.Model):
        raise TypeError(f"Expected 'model_wo_bias' to be a tf.keras.Model, got {type(inner)}")
    try:
        prof_kernel   = inner.get_layer('wo_bias_bpnet_prof_out_precrop').kernel
        counts_kernel = inner.get_layer('wo_bias_bpnet_logcount_predictions').kernel
    except ValueError as e:
        available = [l.name for l in inner.layers]
        raise ValueError(f"Temporal regularisation: layer not found — {e}. Available: {available}")

    num_tasks = prof_kernel.shape[-1]
    for i, j in adjacency:
        if not (0 <= i < num_tasks and 0 <= j < num_tasks):
            raise ValueError(f"Adjacency pair ({i},{j}) out of range for num_tasks={num_tasks}")

    eps = 1e-8

    def _reg_fn():
        terms = []
        for i, j in adjacency:
            pi = tf.reshape(prof_kernel[..., i], [-1])
            pj = tf.reshape(prof_kernel[..., j], [-1])
            prof_term = tf.reduce_sum(tf.square(
                pi / (tf.norm(pi) + eps) - pj / (tf.norm(pj) + eps)
            ))
            ci = counts_kernel[:, i]
            cj = counts_kernel[:, j]
            counts_term = tf.reduce_sum(tf.square(
                ci / (tf.norm(ci) + eps) - cj / (tf.norm(cj) + eps)
            ))
            terms.append(prof_term + counts_term)
        return lam * tf.add_n(terms)

    model.add_loss(_reg_fn)


def delta_output_name(i, j):
    return f'delta_counts_{i}_{j}'


def getModelGivenModelOptionsAndWeightInits(args, model_params, num_tasks=1):

    assert "bias_model_path" in model_params.keys()
    counts_loss_weight = float(model_params['counts_loss_weight'])
    bias_model_path = model_params['bias_model_path']
    arch = model_params_architecture(model_params)
    sequence_len = arch['sequence_len']
    out_pred_len = arch['out_pred_len']

    temporal_lam  = float(model_params.get('temporal_reg_lambda', 0.0))
    temporal_adj  = model_params.get('temporal_adjacency', [])
    delta_weight  = float(model_params.get('delta_loss_weight', 0.0))
    if delta_weight < 0.0:
        raise ValueError(f"delta_loss_weight must be >= 0, got {delta_weight}")
    if delta_weight > 0.0 and not temporal_adj:
        raise ValueError("delta_loss_weight > 0 needs temporal_adjacency (the task pairs whose difference is fit)")
    if arch['conditioning'] != 'heads' and temporal_lam > 0.0:
        raise ValueError(f"temporal_reg_lambda={temporal_lam} requires per-task heads, "
                         f"but conditioning={arch['conditioning']!r} has one shared head")

    # Seed before building so the no-bias weights are initialised reproducibly.
    seed = args.seed
    np.random.seed(seed)
    tf.random.set_seed(seed)
    rn.seed(seed)

    bias_model = load_pretrained_bias(bias_model_path)
    bpnet_model_wo_bias = bpnet_model(num_tasks=num_tasks, **arch)

    inp = Input(shape=(sequence_len, 4), name='sequence')

    bias_output = bias_model(inp)
    output_wo_bias = bpnet_model_wo_bias(inp)

    # bias model: profile [batch, out_pred_len], counts [batch, 1]
    assert len(bias_output[1].shape) == 2
    assert len(bias_output[0].shape) == 2
    assert bias_output[1].shape[1] == 1
    assert bias_output[0].shape[1] == out_pred_len

    # no-bias model: profile [batch, out_pred_len, num_tasks], counts [batch, num_tasks]
    assert len(output_wo_bias[0].shape) == 3
    assert len(output_wo_bias[1].shape) == 2
    assert output_wo_bias[0].shape[1] == out_pred_len
    assert output_wo_bias[0].shape[2] == num_tasks

    profile_outputs = []
    counts_outputs = []
    for i in range(num_tasks):
        # Slice task i profile: [batch, out_pred_len, num_tasks] → [batch, out_pred_len]
        nobias_profile_i = Lambda(lambda t, i=i: t[..., i],
                                  name=f'wo_bias_profile_{i}')(output_wo_bias[0])
        profile_out = Add(name=f'profile_task_{i}')([nobias_profile_i, bias_output[0]])
        profile_outputs.append(profile_out)

        # Slice task i counts: [batch, num_tasks] → [batch, 1], then combine with bias via logsumexp
        nobias_counts_i = Lambda(lambda t, i=i: t[:, i:i+1],
                                 name=f'wo_bias_counts_{i}')(output_wo_bias[1])
        concat_counts = Concatenate(axis=-1)([nobias_counts_i, bias_output[1]])
        count_out = Lambda(lambda x: tf.math.reduce_logsumexp(x, axis=-1, keepdims=True),
                           name=f'counts_task_{i}')(concat_counts)
        counts_outputs.append(count_out)

    # Difference loss (optional): one extra output per adjacent pair, predicted log counts of task i minus task j,
    # fit by MSE to the observed difference (targets and peak-only sample weights from the batch generator).
    # Appended after the standard outputs, so [profiles..., counts...] keeps its order for downstream code.
    delta_outputs = []
    if delta_weight > 0.0:
        delta_outputs = [Subtract(name=delta_output_name(i, j))([counts_outputs[i], counts_outputs[j]])
                         for i, j in temporal_adj]

    model = Model(inputs=[inp], outputs=profile_outputs + counts_outputs + delta_outputs)

    losses = {f'profile_task_{i}': multinomial_nll for i in range(num_tasks)}
    losses.update({f'counts_task_{i}': 'mse' for i in range(num_tasks)})
    loss_weights = {f'profile_task_{i}': 1.0 for i in range(num_tasks)}
    loss_weights.update({f'counts_task_{i}': counts_loss_weight for i in range(num_tasks)})
    if delta_weight > 0.0:
        losses.update({delta_output_name(i, j): 'mse' for i, j in temporal_adj})
        loss_weights.update({delta_output_name(i, j): delta_weight for i, j in temporal_adj})

    add_temporal_regularisation(model, temporal_adj, temporal_lam)

    model.compile(optimizer=Adam(learning_rate=args.learning_rate),
                  loss=losses,
                  loss_weights=loss_weights)

    return model


def save_model_without_bias(model, output_prefix):
    model_wo_bias_outputs = model.get_layer("model_wo_bias").output
    model_without_bias = Model(
        inputs=model.get_layer("model_wo_bias").inputs,
        outputs=[model_wo_bias_outputs[0], model_wo_bias_outputs[1]]
    )
    print('save model without bias')
    model_without_bias.save(output_prefix + "_nobias.h5")
