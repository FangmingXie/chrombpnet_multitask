import numpy as np
from tensorflow.keras.backend import int_shape
from tensorflow.keras.layers import Input, Cropping1D, add, Conv1D, GlobalAvgPool1D, Dense, Add, Concatenate, Lambda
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


def bpnet_model(filters, n_dil_layers, sequence_len, out_pred_len, num_tasks=1):

    conv1_kernel_size = 21
    profile_kernel_size = 75

    inp = Input(shape=(sequence_len, 4), name='sequence')

    x = Conv1D(filters,
               kernel_size=conv1_kernel_size,
               padding='valid',
               activation='relu',
               name='wo_bias_bpnet_1st_conv')(inp)

    layer_names = [str(i) for i in range(1, n_dil_layers + 1)]
    for i in range(1, n_dil_layers + 1):
        conv_layer_name = 'wo_bias_bpnet_{}conv'.format(layer_names[i - 1])
        conv_x = Conv1D(filters,
                        kernel_size=3,
                        padding='valid',
                        activation='relu',
                        dilation_rate=2 ** i,
                        name=conv_layer_name)(x)

        x_len = int_shape(x)[1]
        conv_x_len = int_shape(conv_x)[1]
        assert (x_len - conv_x_len) % 2 == 0

        x = Cropping1D((x_len - conv_x_len) // 2, name="wo_bias_bpnet_{}crop".format(layer_names[i - 1]))(x)
        x = add([conv_x, x])

    # Profile head: [batch, out_pred_len, num_tasks] — kept 3D for per-task slicing
    prof_out_precrop = Conv1D(filters=num_tasks,
                              kernel_size=profile_kernel_size,
                              padding='valid',
                              name='wo_bias_bpnet_prof_out_precrop')(x)

    cropsize = int(int_shape(prof_out_precrop)[1] / 2) - int(out_pred_len / 2)
    assert cropsize >= 0
    assert int_shape(prof_out_precrop)[1] % 2 == 0

    profile_out = Cropping1D(cropsize, name='wo_bias_bpnet_logits_profile_predictions')(prof_out_precrop)

    # Counts head: [batch, num_tasks]
    gap_combined_conv = GlobalAvgPool1D(name='gap')(x)
    count_out = Dense(num_tasks, name="wo_bias_bpnet_logcount_predictions")(gap_combined_conv)

    model = Model(inputs=[inp], outputs=[profile_out, count_out], name="model_wo_bias")
    return model


def getModelGivenModelOptionsAndWeightInits(args, model_params, num_tasks=1):

    assert "bias_model_path" in model_params.keys()
    filters = int(model_params['filters'])
    n_dil_layers = int(model_params['n_dil_layers'])
    counts_loss_weight = float(model_params['counts_loss_weight'])
    bias_model_path = model_params['bias_model_path']
    sequence_len = int(model_params['inputlen'])
    out_pred_len = int(model_params['outputlen'])

    bias_model = load_pretrained_bias(bias_model_path)
    bpnet_model_wo_bias = bpnet_model(filters, n_dil_layers, sequence_len, out_pred_len, num_tasks)

    seed = args.seed
    np.random.seed(seed)
    tf.random.set_seed(seed)
    rn.seed(seed)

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

    model = Model(inputs=[inp], outputs=profile_outputs + counts_outputs)

    losses = {f'profile_task_{i}': multinomial_nll for i in range(num_tasks)}
    losses.update({f'counts_task_{i}': 'mse' for i in range(num_tasks)})
    loss_weights = {f'profile_task_{i}': 1.0 for i in range(num_tasks)}
    loss_weights.update({f'counts_task_{i}': counts_loss_weight for i in range(num_tasks)})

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
