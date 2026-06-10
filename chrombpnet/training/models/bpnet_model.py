import numpy as np
from tensorflow.keras.backend import int_shape
from tensorflow.keras.layers import Input, Cropping1D, add, Conv1D, GlobalAvgPool1D, Dense, Lambda
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model
from chrombpnet.training.utils.losses import multinomial_nll
import tensorflow as tf
import random as rn
import os

os.environ['PYTHONHASHSEED'] = '0'

def getModelGivenModelOptionsAndWeightInits(args, model_params, num_tasks=1):
    conv1_kernel_size = 21
    profile_kernel_size = 75

    filters = int(model_params['filters'])
    n_dil_layers = int(model_params['n_dil_layers'])
    counts_loss_weight = float(model_params['counts_loss_weight'])
    sequence_len = int(model_params["inputlen"])
    out_pred_len = int(model_params["outputlen"])

    print("params:")
    print("filters:" + str(filters))
    print("n_dil_layers:" + str(n_dil_layers))
    print("conv1_kernel_size:" + str(conv1_kernel_size))
    print("profile_kernel_size:" + str(profile_kernel_size))
    print("counts_loss_weight:" + str(counts_loss_weight))
    print("num_tasks:" + str(num_tasks))

    seed = args.seed
    np.random.seed(seed)
    tf.random.set_seed(seed)
    rn.seed(seed)

    inp = Input(shape=(sequence_len, 4), name='sequence')

    x = Conv1D(filters,
               kernel_size=conv1_kernel_size,
               padding='valid',
               activation='relu',
               name='bpnet_1st_conv')(inp)

    layer_names = [str(i) for i in range(1, n_dil_layers + 1)]
    for i in range(1, n_dil_layers + 1):
        conv_layer_name = 'bpnet_{}conv'.format(layer_names[i - 1])
        conv_x = Conv1D(filters,
                        kernel_size=3,
                        padding='valid',
                        activation='relu',
                        dilation_rate=2 ** i,
                        name=conv_layer_name)(x)

        x_len = int_shape(x)[1]
        conv_x_len = int_shape(conv_x)[1]
        assert (x_len - conv_x_len) % 2 == 0

        x = Cropping1D((x_len - conv_x_len) // 2, name="bpnet_{}crop".format(layer_names[i - 1]))(x)
        x = add([conv_x, x])

    # Profile head: [batch, out_pred_len, num_tasks]
    prof_out_precrop = Conv1D(filters=num_tasks,
                              kernel_size=profile_kernel_size,
                              padding='valid',
                              name='prof_out_precrop')(x)

    cropsize = int(int_shape(prof_out_precrop)[1] / 2) - int(out_pred_len / 2)
    assert cropsize >= 0
    assert int_shape(prof_out_precrop)[1] % 2 == 0

    profile_stacked = Cropping1D(cropsize, name='logits_profile_predictions_preflatten')(prof_out_precrop)

    # Counts head: [batch, num_tasks]
    gap = GlobalAvgPool1D(name='gap')(x)
    counts_stacked = Dense(num_tasks, name='logcount_predictions_raw')(gap)

    # Split into named per-task outputs
    profile_outputs = [
        Lambda(lambda t, i=i: t[..., i], name=f'profile_task_{i}')(profile_stacked)
        for i in range(num_tasks)
    ]
    counts_outputs = [
        Lambda(lambda t, i=i: t[:, i:i+1], name=f'counts_task_{i}')(counts_stacked)
        for i in range(num_tasks)
    ]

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
    return
