"""Layers for FiLM-conditioned multitask ChromBPNet (v1genereg plan 10).

Condition-tiled batch convention (all-condition mode):
    a batch of B sequences is repeated to B*T rows; row n = b*T + t holds sequence b under condition t.
Single-condition mode (task=i): no tiling; one condition is broadcast over the batch.
"""
import tensorflow as tf
from tensorflow.keras.layers import Layer


class TileConditions(Layer):
    """[B, ...] -> [B*T, ...], each sequence repeated T times (row b*T + t)."""

    def __init__(self, num_tasks, **kwargs):
        super().__init__(**kwargs)
        self.num_tasks = num_tasks

    def call(self, x):
        return tf.repeat(x, self.num_tasks, axis=0)

    def get_config(self):
        return {**super().get_config(), 'num_tasks': self.num_tasks}


class UntileConditions(Layer):
    """Undo TileConditions on a head output with trailing dim 1.
    profile [B*T, L, 1] -> [B, L, T];  counts [B*T, 1] -> [B, T]."""

    def __init__(self, num_tasks, **kwargs):
        super().__init__(**kwargs)
        self.num_tasks = num_tasks

    def call(self, x):
        if x.shape[-1] != 1:
            raise ValueError(f"UntileConditions expects trailing dim 1, got shape {x.shape}")
        inner = list(x.shape[1:-1])
        y = tf.reshape(x, [-1, self.num_tasks] + inner)  # [B, T, ...]
        if len(inner) == 1:
            y = tf.transpose(y, [0, 2, 1])               # [B, L, T]
        return y

    def get_config(self):
        return {**super().get_config(), 'num_tasks': self.num_tasks}


class SqueezeLast(Layer):
    """[..., 1] -> [...]."""

    def call(self, x):
        return tf.squeeze(x, axis=-1)


class ConditionEmbedding(Layer):
    """Learned table E [T, D]. Ignores its input (only there to place the layer in the graph).
    task=None -> returns E [T, D];  task=i -> returns E[i:i+1] [1, D]."""

    def __init__(self, num_tasks, dim, task=None, **kwargs):
        super().__init__(**kwargs)
        if task is not None and not (0 <= task < num_tasks):
            raise ValueError(f"task={task} out of range for num_tasks={num_tasks}")
        self.num_tasks = num_tasks
        self.dim = dim
        self.task = task

    def build(self, input_shape):
        self.embeddings = self.add_weight(
            name='embeddings', shape=(self.num_tasks, self.dim),
            initializer=tf.keras.initializers.RandomNormal(stddev=1.0), trainable=True)

    def call(self, x):
        if self.task is None:
            return tf.identity(self.embeddings)
        return self.embeddings[self.task:self.task + 1]

    def get_config(self):
        return {**super().get_config(), 'num_tasks': self.num_tasks, 'dim': self.dim, 'task': self.task}


class FiLM(Layer):
    """x * (1 + tanh(c W + b)) + (c V + d); all four zero-initialised, so the layer starts as identity.
    Inputs: x [N, L, C], c [K, D].
      K == 1: c is broadcast over the batch (single-condition mode).
      K == T: x is condition-tiled (N = B*T), row n gets condition n % T.
    """

    def build(self, input_shape):
        x_shape, c_shape = input_shape
        channels, dim = int(x_shape[-1]), int(c_shape[-1])
        self.scale_kernel  = self.add_weight(name='scale_kernel',  shape=(dim, channels), initializer='zeros')
        self.scale_bias    = self.add_weight(name='scale_bias',    shape=(channels,),     initializer='zeros')
        self.offset_kernel = self.add_weight(name='offset_kernel', shape=(dim, channels), initializer='zeros')
        self.offset_bias   = self.add_weight(name='offset_bias',   shape=(channels,),     initializer='zeros')

    def scale_offset(self, c):
        scale  = 1.0 + tf.tanh(tf.matmul(c, self.scale_kernel) + self.scale_bias)  # [K, C]
        offset = tf.matmul(c, self.offset_kernel) + self.offset_bias               # [K, C]
        return scale, offset

    def call(self, inputs):
        x, c = inputs
        scale, offset = self.scale_offset(c)
        num_cond = c.shape[0]
        if num_cond is None:
            raise ValueError("FiLM needs a static number of conditions in c")
        if num_cond == 1:
            return x * scale[:, None, :] + offset[:, None, :]
        length, channels = x.shape[1], x.shape[2]
        xt = tf.reshape(x, [-1, num_cond, length, channels])
        xt = xt * scale[None, :, None, :] + offset[None, :, None, :]
        return tf.reshape(xt, [-1, length, channels])


CUSTOM_OBJECTS = {
    'TileConditions': TileConditions,
    'UntileConditions': UntileConditions,
    'SqueezeLast': SqueezeLast,
    'ConditionEmbedding': ConditionEmbedding,
    'FiLM': FiLM,
}
