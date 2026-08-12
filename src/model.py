"""ECA-ResNet1D-Lite — the proposed model only.

Copied from `My_Colabs_Experiments/SPARS9x_Revision_Experiments.ipynb`, cells 12-13
(`eca_block`, `residual_block_att`, `build_resnet1d_lite`, `build_eca_resnet1d_lite`), with
no changes. The other attention variants (SE, CBAM, MHSA) and the baseline architectures
(TCN, DeepConvLSTM, InceptionTime, Transformer, TinyHAR, TinierHAR) that appear in the
source notebook are intentionally not reproduced here — this repository ships the proposed
model only.
"""
import numpy as np
from keras.layers import (Activation, Add, BatchNormalization, Conv1D, Dense, Dropout,
                          GlobalAveragePooling1D, Input, MaxPooling1D, Multiply, Reshape,
                          SeparableConv1D)
from keras.models import Model

from .config import N_CLASSES, N_FEATURES, WINDOW_SIZE


def eca_block(X, k=3):
    """Efficient Channel Attention (Wang et al., CVPR 2020), adapted to 1D."""
    C = X.shape[-1]
    se = GlobalAveragePooling1D()(X)
    se = Reshape((C, 1))(se)
    se = Conv1D(1, kernel_size=k, padding='same', use_bias=False)(se)
    se = Activation('sigmoid')(se)
    return Multiply()([X, Reshape((1, C))(se)])


def residual_block_att(X, filters, kernel_size=3, downsample=False, att_fn=None):
    stride, shortcut = (2 if downsample else 1), X
    X = SeparableConv1D(filters, kernel_size, strides=stride,
                        padding='same', use_bias=False)(X)
    X = BatchNormalization()(X); X = Activation('relu')(X)
    X = SeparableConv1D(filters, kernel_size, padding='same', use_bias=False)(X)
    X = BatchNormalization()(X)
    if att_fn is not None:
        X = att_fn(X)
    if downsample or shortcut.shape[-1] != filters:
        shortcut = Conv1D(filters, 1, strides=stride, padding='same', use_bias=False)(shortcut)
        shortcut = BatchNormalization()(shortcut)
    return Activation('relu')(Add()([X, shortcut]))


def build_resnet1d_lite(name='ResNet1D-Lite', att_fn=None, post_stage_fn=None):
    inp = Input(shape=(WINDOW_SIZE, N_FEATURES))
    X = Conv1D(32, 7, strides=2, padding='same', use_bias=False)(inp)
    X = BatchNormalization()(X); X = Activation('relu')(X)
    X = MaxPooling1D(3, strides=2, padding='same')(X)
    X = residual_block_att(X, 32, att_fn=att_fn)
    if post_stage_fn: X = post_stage_fn(X)
    X = residual_block_att(X, 64, downsample=True, att_fn=att_fn)
    if post_stage_fn: X = post_stage_fn(X)
    X = GlobalAveragePooling1D()(X); X = Dropout(0.3)(X)
    return Model(inp, Dense(N_CLASSES, activation='softmax')(X), name=name)


def build_eca_resnet1d_lite():
    return build_resnet1d_lite('ECA-ResNet1D-Lite', att_fn=eca_block)


def count_params(model):
    """Trainable / non-trainable / total parameter counts, as in cell 17 of the
    source notebook."""
    tr = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    ntr = int(sum(np.prod(v.shape) for v in model.non_trainable_weights))
    return dict(trainable=tr, non_trainable=ntr, total=tr + ntr)


def _out_len(layer):
    shp = layer.output.shape
    return int(shp[1]) if len(shp) >= 3 and shp[1] is not None else 1


def count_macs(model):
    """Analytic multiply-accumulate count for a batch-1 forward pass.

    Copied from cell 19 of the source notebook. The generic branches for layer types
    that do not appear in ECA-ResNet1D-Lite (Conv2D, LSTM/GRU, Bidirectional,
    MultiHeadAttention) are kept so this function stays a verbatim copy rather than a
    silently narrowed one; they are simply never exercised by this model.
    """
    total, unknown = 0, []
    for L in model.layers:
        cls = L.__class__.__name__
        try:
            if cls == 'Conv1D':
                T = _out_len(L)
                cin = int(L.input.shape[-1])
                total += T * L.kernel_size[0] * cin * L.filters // L.groups
            elif cls == 'SeparableConv1D':
                T = _out_len(L)
                cin = int(L.input.shape[-1])
                total += T * (L.kernel_size[0] * cin + cin * L.filters)
            elif cls == 'DepthwiseConv1D':
                T = _out_len(L)
                cin = int(L.input.shape[-1])
                total += T * L.kernel_size[0] * cin * L.depth_multiplier
            elif cls == 'Conv2D':
                shp = L.output.shape
                H, W = int(shp[1]), int(shp[2])
                cin = int(L.input.shape[-1])
                total += H * W * L.kernel_size[0] * L.kernel_size[1] * cin * L.filters
            elif cls == 'Dense':
                lead = 1
                for d in L.output.shape[1:-1]:
                    lead *= int(d)
                total += lead * int(L.input.shape[-1]) * L.units
            elif cls in ('LSTM', 'GRU'):
                T = int(L.input.shape[1]); cin = int(L.input.shape[-1]); u = L.units
                gates = 4 if cls == 'LSTM' else 3
                total += T * gates * (cin * u + u * u)
            elif cls == 'Bidirectional':
                inner = L.forward_layer
                T = int(L.input.shape[1]); cin = int(L.input.shape[-1]); u = inner.units
                gates = 4 if inner.__class__.__name__ == 'LSTM' else 3
                total += 2 * T * gates * (cin * u + u * u)
            elif cls == 'MultiHeadAttention':
                T = int(L.output.shape[1])
                d = int(L.output.shape[-1])
                h = L.num_heads; dk = L.key_dim
                total += T * d * (3 * h * dk)   # q, k, v projections
                total += 2 * T * T * h * dk     # scores and weighted sum
                total += T * h * dk * d         # output projection
        except Exception:
            unknown.append(cls)
    if unknown:
        print(f'   (uncounted layer types: {sorted(set(unknown))})')
    return int(total)
