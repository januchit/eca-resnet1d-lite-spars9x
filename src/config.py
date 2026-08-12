"""All constants for the ECA-ResNet1D-Lite / SPARS9x pipeline, in one place.

Values are copied verbatim from `My_Colabs_Experiments/SPARS9x_Revision_Experiments.ipynb`
(cell 6, "Dataset constants" / "Training configuration"). Do not change these without
re-running the original notebook — they are what the verification targets in
`results/expected_results.json` were computed against.
"""

# ── Dataset constants ─────────────────────────────────────────────────────────
N_SUBJECTS  = 20
SKIP_LABELS = {0, 1, 3, 4, 5}
KEEP_LABELS = [2, 6, 7, 8, 9, 10]
LABEL_MAP   = {raw: idx for idx, raw in enumerate(KEEP_LABELS)}

ACTIVITIES = ['Ext. Rotation 90 deg Abd.', 'Biceps Strengthening',
              'Cross Chest Adduction',     'Active Flexion',
              'Shoulder Girdle Stab.',     'Triceps Pull Downs']
N_CLASSES = len(ACTIVITIES)

COLUMNS     = ['acc_x', 'acc_y', 'acc_z', 'mag_x', 'mag_y', 'mag_z',
               'gyro_x', 'gyro_y', 'gyro_z', 'hr', 'position', 'activity']
SENSOR_COLS = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
N_FEATURES  = len(SENSOR_COLS)

SAMPLING_RATE = 50
WINDOW_SIZE   = 200   # L = 4 s
STEP_SIZE     = 100   # S = 50 % overlap
RANDOM_SEED   = 42

# ── Training configuration ────────────────────────────────────────────────────
EPOCHS       = 200
BATCH_SIZE   = 256
LR           = 1e-3
ES_PATIENCE  = 50
RLR_PATIENCE = 10

# ── Validation-split configuration (the leak fix) ─────────────────────────────
N_VAL_SUBJECTS   = 3   # subjects held out from TRAINING subjects, for Protocol C
VAL_INNER_SPLITS = 9   # inner split fraction for Protocols A and B

# ── Windowing strictness for the grouped protocol ─────────────────────────────
# True  -> keep only windows whose samples all belong to a single exercise bout.
# False -> assign each window to the bout containing its midpoint (matches the
#          published dataset composition; used for all reported results).
STRICT_PURE_WINDOWS = False
