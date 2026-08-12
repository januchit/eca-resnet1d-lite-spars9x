"""The three cross-validation protocols, and the training loop they share.

Copied from `My_Colabs_Experiments/SPARS9x_Revision_Experiments.ipynb`, cells 24 and 26,
with no changes to the split logic, the callbacks, or the assertions.

The submitted manuscript passed the TEST fold as `validation_data`, so `EarlyStopping`
selected weights using test-set accuracy — Reviewer 1's most serious comment. Every
protocol below builds `validation_data` from the TRAINING partition only, and each keeps an
`assert` that the validation set is disjoint from the test set at the protocol's grouping
level (window / bout / subject). These assertions are the evidence a reader needs that the
leak is fixed — do not remove them.

Protocol B uses `GroupKFold(n_splits=5)` with no shuffle argument (GroupKFold does not
accept one) and an inner `GroupKFold(n_splits=9)`, grouped by bout id. This matches
`SPARS9x_Revision_Experiments.ipynb` exactly. The later, never-run `SPARS9x_Revision_
ScopeB.ipynb` switches to `StratifiedGroupKFold(shuffle=True, random_state=42)`, which
changes the folds and therefore the reported numbers — do not use it.
"""
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, StratifiedKFold

import keras

from .config import (BATCH_SIZE, EPOCHS, ES_PATIENCE, LR, N_VAL_SUBJECTS, RANDOM_SEED,
                      RLR_PATIENCE, VAL_INNER_SPLITS)


def make_callbacks():
    return [keras.callbacks.EarlyStopping(monitor='val_accuracy', mode='max',
                                          patience=ES_PATIENCE,
                                          restore_best_weights=True, verbose=0),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                              patience=RLR_PATIENCE, verbose=0)]


def fit_and_eval(build_fn, Xtr, ytr, Xval, yval, Xte, yte):
    """Train with a genuine validation set and evaluate on a held-out test set.

    The submitted notebooks passed the TEST set as validation_data, so EarlyStopping
    selected weights using test-set accuracy. That is corrected here.
    """
    model = build_fn()
    model.compile(loss='categorical_crossentropy',
                  optimizer=keras.optimizers.Adam(LR), metrics=['accuracy'])
    model.fit(Xtr, ytr, validation_data=(Xval, yval), callbacks=make_callbacks(),
              epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)

    prob = model.predict(Xte, verbose=0)
    pred = np.argmax(prob, axis=1)
    true = np.argmax(yte, axis=1)
    acc = accuracy_score(true, pred)
    p, r, f1, _ = precision_recall_fscore_support(true, pred, average='macro',
                                                  zero_division=0)
    keras.backend.clear_session()
    return dict(accuracy=float(acc), macro_p=float(p), macro_r=float(r),
                macro_f1=float(f1),
                y_true=true.tolist(), y_pred=pred.tolist())


def protocol_A_window(build_fn, data_X, data_y, data_yint, n_splits=5):
    """Window-level stratified 5-fold. Optimistically biased; kept for comparison."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    out = []
    for k, (tr, te) in enumerate(skf.split(data_X, data_yint), 1):
        inner = StratifiedKFold(n_splits=VAL_INNER_SPLITS, shuffle=True,
                                random_state=RANDOM_SEED)
        tr2, val = next(inner.split(data_X[tr], data_yint[tr]))
        keras.utils.set_random_seed(RANDOM_SEED + k)
        res = fit_and_eval(build_fn,
                           data_X[tr][tr2], data_y[tr][tr2],
                           data_X[tr][val], data_y[tr][val],
                           data_X[te],      data_y[te])
        out.append(res)
        print(f'    [A] fold {k}: acc {res["accuracy"]*100:.2f} %  '
              f'F1 {res["macro_f1"]*100:.2f} %')
    return out


def protocol_B_grouped(build_fn, data_X, data_y, data_yint, data_B, n_splits=5):
    """Recording/bout-level GroupKFold. Leakage-free in-distribution estimate."""
    gkf = GroupKFold(n_splits=n_splits)
    out = []
    for k, (tr, te) in enumerate(gkf.split(data_X, data_yint, groups=data_B), 1):
        inner = GroupKFold(n_splits=VAL_INNER_SPLITS)
        tr2, val = next(inner.split(data_X[tr], data_yint[tr], groups=data_B[tr]))
        assert not set(data_B[tr][val]) & set(data_B[te]), 'group leak: val vs test'
        assert not set(data_B[tr][tr2]) & set(data_B[te]), 'group leak: train vs test'
        keras.utils.set_random_seed(RANDOM_SEED + k)
        res = fit_and_eval(build_fn,
                           data_X[tr][tr2], data_y[tr][tr2],
                           data_X[tr][val], data_y[tr][val],
                           data_X[te],      data_y[te])
        out.append(res)
        print(f'    [B] fold {k}: acc {res["accuracy"]*100:.2f} %  '
              f'F1 {res["macro_f1"]*100:.2f} %  '
              f'({len(np.unique(data_B[te]))} test bouts)')
    return out


def protocol_C_loso(build_fn, data_X, data_y, data_S):
    """LOSO with a subject-disjoint inner validation split."""
    rng = np.random.default_rng(RANDOM_SEED)
    subjects = np.unique(data_S)
    out = []
    for k, s in enumerate(subjects, 1):
        te = data_S == s
        train_subj = subjects[subjects != s]
        val_subj = rng.choice(train_subj, N_VAL_SUBJECTS, replace=False)
        val = np.isin(data_S, val_subj)
        tr = (~te) & (~val)

        assert not (te & tr).any() and not (te & val).any(), \
            'test subject leaked into training or validation'

        keras.utils.set_random_seed(RANDOM_SEED + k)
        res = fit_and_eval(build_fn,
                           data_X[tr],  data_y[tr],
                           data_X[val], data_y[val],
                           data_X[te],  data_y[te])
        res['test_subject'] = int(s)
        res['val_subjects'] = sorted(int(v) for v in val_subj)
        out.append(res)
        print(f'    [C] S{s:02d}: acc {res["accuracy"]*100:.2f} %  '
              f'F1 {res["macro_f1"]*100:.2f} %  (val {res["val_subjects"]})')
    return out
