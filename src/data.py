"""SPARS9x loader — windowing, class remapping, subject and bout identifiers.

Copied from `My_Colabs_Experiments/SPARS9x_Revision_Experiments.ipynb`, cell 8, with no
changes. In particular `contiguous_bouts` takes the activity label only (not activity +
position) — this is the definition that gives 239 bouts and matches every published number.
Do not add `pos` to the bout-change condition; that is the change made in the later,
never-run `SPARS9x_Revision_ScopeB.ipynb` and it changes the grouping (240 bouts) and
therefore Protocol B's folds.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import keras

from .config import (COLUMNS, KEEP_LABELS, LABEL_MAP, N_CLASSES, N_FEATURES,
                      SENSOR_COLS, SKIP_LABELS, STEP_SIZE, STRICT_PURE_WINDOWS,
                      WINDOW_SIZE)


def contiguous_bouts(labels):
    """Integer id per sample; a new id starts whenever the activity label changes."""
    change = np.ones(len(labels), dtype=bool)
    change[1:] = labels[1:] != labels[:-1]
    return np.cumsum(change) - 1


def load_file(filepath):
    """Return per-window arrays for one subject CSV.

    Returns
    -------
    X    (n, 200, 6) float32
    y    (n,)        int32   remapped class index 0..5
    subj (n,)        int32   subject id
    bout (n,)        int32   bout id, local to this file
    pure (n,)        bool    True if every sample in the window is from one bout
    """
    nums = list(map(int, re.findall(r'\d+', os.path.basename(filepath))))
    subj_id = nums[-1] + 1

    df = pd.read_csv(filepath, header=None, names=COLUMNS)
    sig = df[SENSOR_COLS].values.astype(np.float32)
    act = df['activity'].values.astype(int)
    bouts = contiguous_bouts(act)

    X, y, s, b, p = [], [], [], [], []
    for start in range(0, len(df) - WINDOW_SIZE + 1, STEP_SIZE):
        end = start + WINDOW_SIZE
        seg_act = act[start:end]
        seg_bout = bouts[start:end]

        # majority label over the whole window (submitted convention, Eq. 2)
        vals, counts = np.unique(seg_act, return_counts=True)
        maj = int(vals[np.argmax(counts)])
        if maj in SKIP_LABELS or maj not in LABEL_MAP:
            continue

        is_pure = len(np.unique(seg_bout)) == 1
        # bout containing the window midpoint
        mid_bout = int(seg_bout[WINDOW_SIZE // 2])

        X.append(sig[start:end])
        y.append(LABEL_MAP[maj])
        s.append(subj_id)
        b.append(mid_bout)
        p.append(is_pure)

    if not X:
        empty = np.empty((0, WINDOW_SIZE, N_FEATURES), np.float32)
        return (empty, np.empty(0, np.int32), np.empty(0, np.int32),
                 np.empty(0, np.int32), np.empty(0, bool))

    return (np.stack(X),
            np.array(y, np.int32),
            np.array(s, np.int32),
            np.array(b, np.int32),
            np.array(p, bool))


def load_dataset(data_root, strict=STRICT_PURE_WINDOWS):
    """Load every subject CSV in `data_root` into one dataset.

    Bout ids are made globally unique across subjects (offset by the running max),
    matching the source notebook's `load_dataset`.
    """
    files = sorted(glob.glob(os.path.join(data_root, '*.csv')))
    if not files:
        raise FileNotFoundError(f'No CSV files in {data_root!r}')

    Xs, ys, ss, bs, ps = [], [], [], [], []
    bout_offset = 0
    for f in files:
        X, y, s, b, p = load_file(f)
        if len(X) == 0:
            print(f'  WARNING: {os.path.basename(f)} produced no windows')
            continue
        Xs.append(X); ys.append(y); ss.append(s)
        bs.append(b + bout_offset)   # make bout ids globally unique
        ps.append(p)
        bout_offset += int(b.max()) + 1

    X = np.vstack(Xs)
    y = np.concatenate(ys)
    s = np.concatenate(ss)
    b = np.concatenate(bs)
    p = np.concatenate(ps)

    n_impure = int((~p).sum())
    print(f'Windows straddling a bout boundary: {n_impure:,} / {len(X):,} '
          f'({100 * n_impure / len(X):.2f} %)')

    if strict:
        X, y, s, b = X[p], y[p], s[p], b[p]
        print(f'STRICT_PURE_WINDOWS=True -> dropped {n_impure:,} impure windows')

    y_onehot = keras.utils.to_categorical(y, N_CLASSES).astype(np.float32)
    return X, y_onehot, y, s, b
