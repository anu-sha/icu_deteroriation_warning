"""
ICU Early Deterioration Warning — Classifier Training Pipeline
==============================================================
Dataset : MIMIC-IV (respiratory-support.icu_data.patient_hours_optimized)
Model   : XGBoost with 24h sliding window features
Labels  : Binary — composite deterioration (death / new vasopressor / new intubation)
          within the next HORIZON_HRS hours
SHAP    : TreeExplainer (exact, global beeswarm + local waterfall)

Run environment: Google Colab or GCP VM with BigQuery access
Dependencies   : pip install google-cloud-bigquery pandas-gbq pyarrow db-dtypes
                          xgboost shap scikit-learn matplotlib seaborn joblib
"""

# ============================================================
# 0. IMPORTS
# ============================================================
from google.cloud import bigquery
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import joblib
import json
import warnings
import time
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report,
    RocCurveDisplay, PrecisionRecallDisplay, brier_score_loss,
)
from sklearn.calibration import CalibrationDisplay

warnings.filterwarnings("ignore")

# ── Status helper ────────────────────────────────────────────
_pipeline_start = time.time()

def step(msg: str) -> None:
    """Print a timestamped pipeline status line."""
    elapsed = time.time() - _pipeline_start
    print(f"\n[{elapsed:6.1f}s] ── {msg}")

# Authentication
# Colab:  uncomment the two lines below
#   from google.colab import auth
#   auth.authenticate_user()
#
# Laptop: run once in terminal before starting:
#   gcloud auth application-default login
# Then the BigQuery client picks up credentials automatically.


# ============================================================
# 1. CONFIG
# ============================================================
PROJECT_ID       = "respiratory-support"
DATASET_ID       = "icu_data"
TABLE_LABELED    = "patient_hours_labeled"       # created by Step 2 SQL
FULL_TABLE_RAW   = f"{PROJECT_ID}.{DATASET_ID}.patient_hours_optimized"
FULL_TABLE_LABEL = f"{PROJECT_ID}.{DATASET_ID}.{TABLE_LABELED}"

# Prediction settings
LOOKBACK_HRS     = 12      # hours of history used as features (Q5: shortened for more early-stay coverage)
HORIZON_HRS      = 12      # hours ahead to predict — start with 12h, then train 24h to compare

# Label column to use (composite = death OR new vasopressor OR new intubation — confirmed Q1)
# Options: "label_composite_12h" | "label_composite_24h" | "label_death_12h"
LABEL_COL        = "label_composite_12h"

# Sampling: fraction of stays to download from the pre-built BQ feature table.
# The BQ feature table always covers 100% of patients — sampling only affects download size.
# None = download all ~50K patients (~2 GB)
# 0.20 = download ~10K patients (~400 MB) — good for quick iteration
SAMPLE_FRACTION  = None

# Train / val / test split (patient-level)
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15
# Split strategy: "time_based" | "random"
# Using random — patient outcomes are not expected to drift across admission years.
# Switch to "time_based" if you later want to test temporal generalization.
SPLIT_STRATEGY   = "random"
TRAIN_YEAR_MAX   = 2016   # only used if SPLIT_STRATEGY = "time_based"
VAL_YEAR_MAX     = 2017   # only used if SPLIT_STRATEGY = "time_based"

RANDOM_SEED      = 42

# Feature selection after first training pass (set None to skip)
TOP_N_FEATURES   = 40

# Output paths
MODEL_PATH        = "icu_deterioration_xgb.json"
MODEL_TOP_PATH    = "icu_deterioration_xgb_top.json"
ENCODERS_PATH     = "label_encoders.pkl"
FEATURE_COLS_PATH = "feature_cols.json"


# ============================================================
# 2. COLUMN DEFINITIONS
# ============================================================
# Q6 confirmed: rr (not respiratory_rate), spo2 (lowercase), pcv_level (no prefix/suffix)

COL_PATIENT_ID  = "subject_id"
COL_STAY_ID     = "stay_id"
COL_HR          = "hr"           # integer: hours since ICU admission

# Q7: heart_rate 96.5% missingness is confirmed expected (not a column name issue).
# Values in 70–87 bpm range are clinically normal. Likely charted as spot-checks
# rather than continuous monitor feed. The _missing indicator feature will capture this.
VITAL_COLS = [
    "heart_rate", "temperature",
    "sbp", "dbp", "mbp",
    "sbp_ni", "dbp_ni", "mbp_ni",
    "spo2", "glucose",
]

LAB_COLS = [
    "calculated_bicarbonate", "pH", "pCO2", "pO2", "so2",
]

# Ventilator settings and respiratory measurements (Q6: rr confirmed, pcv_level confirmed)
VENT_COLS = [
    "rr", "set_rr", "total_rr",
    "ppeak", "set_peep", "total_peep",
    "pcv_level", "set_fio2",
    "set_tv", "total_tv",
    "set_ie_ratio", "set_pc",
    "pinsp_draeger", "pinsp_hamilton",
]

INTERVENTION_COLS = [
    "vasopressor", "crrt",
    # invasive, noninvasive, highflow are mutually exclusive ventilation modes —
    # collapsed into a single ordinal vent_support_level in the BQ feature SQL
    # to avoid redundant rolling stats. Raw columns used only for that computation.
]

# sepsis3 added; elixhauser_vanwalraven moved to STATIC_COLS (per-patient comorbidity score)
SCORE_COLS = [
    "gcs", "gcs_motor", "gcs_verbal", "gcs_eyes",
    "gcs_unable", "sofa_24hours", "sepsis3",
]

STATIC_COLS = [
    "anchor_age", "anchor_year",        # anchor_year used for time-based split
    "gender", "race", "first_careunit",
    "insurance", "language", "marital_status",
    "height_inch", "pbw_kg",            # per-patient body metrics
    "elixhauser_vanwalraven",           # comorbidity index — static per admission
]

CATEGORICAL_COLS = ["gender", "race", "first_careunit", "insurance", "language", "marital_status"]

TIME_VARYING_COLS = VITAL_COLS + LAB_COLS + VENT_COLS + INTERVENTION_COLS + SCORE_COLS

# Columns to drop from the final feature matrix
# anchor_year excluded from features — it's only used for the time-based split
_DROP_COLS = [COL_STAY_ID, COL_HR, "label", "patient_id", "anchor_year"]


# ============================================================
# 3. STEP 2: CREATE LABELED TABLE IN BIGQUERY
# ============================================================
# Run this SQL once in the BigQuery console (or via client.query below).
# It creates a new table with prospective labels attached to each row.
#
# ASSUMPTION [Q3]: death_outcome is set to 1 for ALL rows of a dying patient
# (retroactively). A forward window on death_outcome would always fire — instead
# we use (last_hr_in_stay - hr) to measure hours remaining until end of stay.

LABEL_CREATION_SQL = f"""
CREATE OR REPLACE TABLE `{FULL_TABLE_LABEL}` AS
WITH base AS (
    SELECT *,
        COALESCE(vasopressor, 0) AS vaso_now,
        COALESCE(invasive,    0) AS invasive_now,

        -- death_outcome = 1 for ALL rows of a patient who dies (retroactively set).
        -- We cannot use a forward window on it — instead we compute how many hours
        -- remain until end of stay (proxy for time until death).
        -- last_hr_in_stay = the final charted hour for this stay.
        MAX(hr) OVER (PARTITION BY stay_id) AS last_hr_in_stay,

        -- Vasopressor and invasive are NOT retroactively set — forward windows work fine.
        MAX(COALESCE(vasopressor, 0)) OVER (
            PARTITION BY stay_id ORDER BY hr
            RANGE BETWEEN 1 FOLLOWING AND {HORIZON_HRS} FOLLOWING
        ) AS vaso_in_horizon,

        MAX(COALESCE(invasive, 0)) OVER (
            PARTITION BY stay_id ORDER BY hr
            RANGE BETWEEN 1 FOLLOWING AND {HORIZON_HRS} FOLLOWING
        ) AS invasive_in_horizon
    FROM `{FULL_TABLE_RAW}`
)
SELECT *,
    -- Composite label: death within horizon OR new vasopressor OR new intubation.
    --
    -- Death component: patient ultimately dies (death_outcome=1) AND
    --   the end of stay (death) is 1–HORIZON_HRS hours away from the current row.
    --   (last_hr_in_stay - hr) = hours remaining until death.
    --   Rows where death is already past or more than HORIZON_HRS away → 0.
    --
    -- Vasopressor/intubation: currently not on it, but will be within HORIZON_HRS hours.
    CASE WHEN
        (death_outcome = 1
            AND (last_hr_in_stay - hr) BETWEEN 1 AND {HORIZON_HRS})
        OR (vaso_now = 0     AND vaso_in_horizon = 1)
        OR (invasive_now = 0 AND invasive_in_horizon = 1)
    THEN 1 ELSE 0 END AS label_composite_{HORIZON_HRS}h,

    -- Death-only label
    CASE WHEN
        death_outcome = 1
        AND (last_hr_in_stay - hr) BETWEEN 1 AND {HORIZON_HRS}
    THEN 1 ELSE 0 END AS label_death_{HORIZON_HRS}h
FROM base;
"""

def label_table_exists(client) -> bool:
    try:
        client.get_table(FULL_TABLE_LABEL)
        return True
    except Exception:
        return False


def create_label_table(client):
    """
    Submit the label creation SQL as a background BigQuery job and return immediately.
    Monitor progress in the BigQuery console — do NOT run training until the job finishes.

    Estimated runtime: 5–15 min (window functions over 110M rows).
    Estimated cost: ~$0.14 (scans 27.9 GB once).

    Run this function ONCE from a separate script or notebook cell, then set
    SKIP_LABEL_CREATION = True so it never re-runs during training.
    """
    if label_table_exists(client):
        print(f"  Label table already exists: {FULL_TABLE_LABEL} — skipping creation.")
        return
    job = client.query(LABEL_CREATION_SQL)
    print(f"  Label creation job submitted: {job.job_id}")
    print(f"  Monitor at: https://console.cloud.google.com/bigquery")
    print(f"  Target table: {FULL_TABLE_LABEL}")
    print(f"  DO NOT run training until this job completes (check Job History).")
    print(f"  Once done, re-run this script — it will skip creation automatically.")
    raise SystemExit("Waiting for label table. Re-run script after BigQuery job completes.")


step("Connecting to BigQuery")
client = bigquery.Client(project=PROJECT_ID)

step("Checking label table")
create_label_table(client)


# ============================================================
# 4. BIGQUERY FEATURE ENGINEERING
# ============================================================
# Rolling stats are computed entirely in BigQuery via SQL window functions.
# This avoids loading 110M raw rows (~22 GB) into Python RAM.
# The result is ~1.75M rows x ~200 columns (~2 GB) — easily fits in memory.
#
# The feature table is created once and reused on subsequent runs.
# To force a rebuild (e.g. after changing LOOKBACK_HRS or adding columns),
# delete the table from the BigQuery console:
#   bq rm respiratory-support:icu_data.patient_hours_features_12h

FEATURE_TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.patient_hours_features_{LOOKBACK_HRS}h"


def feature_table_exists(client) -> bool:
    try:
        client.get_table(FEATURE_TABLE_ID)
        return True
    except Exception:
        return False


def generate_feature_sql() -> str:
    """
    Generate BigQuery SQL that computes all rolling window features in-database.
    Returns a SELECT...FROM...WHERE block (no CREATE TABLE prefix).

    Window semantics:
      _last    : most recent non-null value up to current row (forward-fill equivalent)
      _mean    : mean over the past LOOKBACK_HRS rows
      _std     : std dev over the past LOOKBACK_HRS rows (0 if window has < 2 non-null values)
      _min/_max: min/max over the past LOOKBACK_HRS rows
      _missing : fraction of NULL rows in window (labs only — absence is clinically meaningful)

    Note: window is row-based (ROWS BETWEEN N-1 PRECEDING AND CURRENT ROW), not
    time-based. If a stay has charting gaps the window may span > LOOKBACK_HRS actual
    hours. This matches the previous pandas rolling() behavior.
    """
    # Rolling window over the past LOOKBACK_HRS rows
    w  = (f"PARTITION BY stay_id ORDER BY hr "
          f"ROWS BETWEEN {LOOKBACK_HRS - 1} PRECEDING AND CURRENT ROW")
    # Unbounded window for forward-fill (_last)
    fw = "PARTITION BY stay_id ORDER BY hr ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"

    parts = []

    # Identity + static columns
    parts.append(f"{COL_PATIENT_ID}, {COL_STAY_ID}, {COL_HR}")
    parts += list(STATIC_COLS)

    # Rolling stats for each time-varying column
    for col in TIME_VARYING_COLS:
        parts += [
            f"LAST_VALUE({col} IGNORE NULLS) OVER ({fw}) AS {col}_last",
            f"AVG({col}) OVER ({w}) AS {col}_mean",
            f"COALESCE(STDDEV_SAMP({col}) OVER ({w}), 0.0) AS {col}_std",
            f"MIN({col}) OVER ({w}) AS {col}_min",
            f"MAX({col}) OVER ({w}) AS {col}_max",
        ]
        if col in LAB_COLS:
            # Only labs: missingness is clinically informative (ordered when suspected)
            # Vitals/vent/scores excluded — their gaps reflect charting behaviour, not clinical state
            parts.append(
                f"AVG(IF({col} IS NULL, 1.0, 0.0)) OVER ({w}) AS {col}_missing"
            )

    # Ordinal ventilation level — replaces three mutually-exclusive binary columns:
    #   0 = no respiratory support
    #   1 = high-flow nasal cannula (HFNC)
    #   2 = non-invasive ventilation (BiPAP / CPAP)
    #   3 = invasive mechanical ventilation
    parts.append(
        "CAST(LEAST(3,\n"
        "        COALESCE(invasive, 0) * 3 +\n"
        "        COALESCE(noninvasive, 0) * 2 +\n"
        "        COALESCE(highflow, 0) * 1\n"
        "    ) AS INT64) AS vent_support_level"
    )

    # Temporal feature: hours since ICU admission
    parts.append(f"{COL_HR} AS hr_since_admission")

    # Label
    parts.append(f"{LABEL_COL} AS label")

    select_clause = ",\n        ".join(parts)

    return f"""
    SELECT
        {select_clause}
    FROM `{FULL_TABLE_LABEL}`
    WHERE {COL_HR} >= {LOOKBACK_HRS}
    """


def build_bq_feature_table(client) -> None:
    """
    Materialize the feature matrix as a BigQuery table using SQL window functions.
    Runs once (~15 min for 110M source rows). Skipped if the table already exists.

    Peak RAM on this machine: ~0 MB (all computation happens inside BigQuery).
    BQ cost: ~$0.14 (scans the labeled table once).
    """
    if feature_table_exists(client):
        step(f"BQ feature table exists — skipping  ({FEATURE_TABLE_ID})")
        return
    step("Creating BQ feature table — window functions on 110M rows (~15 min)...")
    sql = f"CREATE OR REPLACE TABLE `{FEATURE_TABLE_ID}` AS\n{generate_feature_sql()}"
    job = client.query(sql)
    print(f"  Job ID : {job.job_id}")
    print(f"  Monitor: https://console.cloud.google.com/bigquery")
    job.result()  # block until the job completes
    tbl = client.get_table(FEATURE_TABLE_ID)
    step(f"BQ feature table ready: {tbl.num_rows:,} rows x {len(tbl.schema)} columns")


def download_feature_matrix(client, sample_fraction: float | None = SAMPLE_FRACTION) -> pd.DataFrame:
    """
    Download the pre-materialized BQ feature table into pandas.

    The BQ table always covers 100% of patients. sample_fraction only controls
    download size — change it without recreating the BQ table.
    """
    sample_clause = ""
    if sample_fraction is not None:
        pct = int(sample_fraction * 100)
        sample_clause = (
            f"\nWHERE MOD(ABS(FARM_FINGERPRINT(CAST({COL_STAY_ID} AS STRING))), 100) < {pct}"
        )
    query = f"SELECT * FROM `{FEATURE_TABLE_ID}`{sample_clause}"
    step(f"Downloading feature matrix (sample={sample_fraction})")
    df = client.query(query).result().to_dataframe(
        create_bqstorage_client=True,
        progress_bar_type="tqdm",
    )
    f64 = df.select_dtypes("float64").columns
    if len(f64):
        df[f64] = df[f64].astype("float32")
    mem_gb = df.memory_usage(deep=True).sum() / 1e9
    print(f"  Loaded: {df.shape} | label +rate: {df['label'].mean():.1%} | memory: {mem_gb:.2f} GB")
    return df


# ============================================================
# 5. PYTHON-SIDE INTERACTION FEATURES
# ============================================================
def derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lightweight clinical interaction features computed after BQ download.
    All rolling stats (_last, _mean, _std, _min, _max, _missing) are already
    present in the downloaded data — computed by generate_feature_sql() in BigQuery.

    vent_support_level is also computed in SQL — the raw invasive/noninvasive/highflow
    columns are not present here, so that block is silently skipped.
    """
    # Ordinal ventilation (already in data from SQL — this block is a no-op on BQ path)
    if all(c in df.columns for c in ["invasive", "noninvasive", "highflow"]):
        df["vent_support_level"] = (
            df["invasive"].fillna(0).clip(0, 1) * 3
            + df["noninvasive"].fillna(0).clip(0, 1) * 2
            + df["highflow"].fillna(0).clip(0, 1) * 1
        ).clip(0, 3).astype(int)
        df = df.drop(columns=["invasive", "noninvasive", "highflow"], errors="ignore")

    # SpO2 / FiO2 ratio — oxygenation index proxy (lower = worse hypoxemia)
    if "spo2_last" in df.columns and "set_fio2_last" in df.columns:
        df["sf_ratio"] = df["spo2_last"] / (df["set_fio2_last"].clip(lower=0.21) * 100)

    # Pulse pressure (SBP - DBP): low = reduced cardiac output
    if "sbp_last" in df.columns and "dbp_last" in df.columns:
        df["pulse_pressure"] = df["sbp_last"] - df["dbp_last"]

    # Shock index (HR / SBP): >1.0 suggests hemodynamic instability
    if "heart_rate_last" in df.columns and "sbp_last" in df.columns:
        df["shock_index"] = df["heart_rate_last"] / df["sbp_last"].replace(0, np.nan)

    # Acid-base composite
    if "pH_last" in df.columns and "pCO2_last" in df.columns:
        df["ph_pco2"] = df["pH_last"] * df["pCO2_last"]

    # GCS delta: change in consciousness over the window
    if "gcs_max" in df.columns and "gcs_min" in df.columns:
        df["gcs_delta"] = df["gcs_max"] - df["gcs_min"]

    return df


FEATURE_MATRIX_PATH = "feature_matrix.parquet"


def load_or_build_feature_matrix(path: str = FEATURE_MATRIX_PATH) -> pd.DataFrame:
    """
    Three-tier cache:
      1. Parquet on disk     → load instantly, no BigQuery needed
      2. BQ feature table    → create if needed (~15 min), download (~2-5 min)
      3. Derive interactions → sf_ratio, shock_index, etc. (fast, in-memory)

    Delete the parquet file to re-download from BQ.
    Delete FEATURE_TABLE_ID in the BigQuery console to re-run the SQL step.
    """
    import os
    if os.path.exists(path):
        print(f"  Found {path} on disk — loading")
        fm = pd.read_parquet(path)
        print(f"  Loaded: {fm.shape}  |  positive rate: {fm['label'].mean():.1%}")
        return fm

    # Build the BQ feature table (skipped if it already exists)
    build_bq_feature_table(client)

    # Download (optionally sampled by SAMPLE_FRACTION)
    fm = download_feature_matrix(client, SAMPLE_FRACTION)

    # Lightweight Python-side interaction features
    fm = derived_features(fm)

    # Final float32 pass — derived features may introduce float64 columns
    f64 = fm.select_dtypes("float64").columns
    if len(f64):
        fm[f64] = fm[f64].astype("float32")

    pos       = int(fm["label"].sum())
    total     = len(fm)
    n_stays   = fm[COL_STAY_ID].nunique()
    pos_stays = fm[fm["label"] == 1][COL_STAY_ID].nunique()
    print(f"\n  Shape          : {fm.shape}")
    print(f"  Positive rows  : {pos:,} / {total:,} ({pos/total:.2%})")
    print(f"  Positive stays : {pos_stays:,} / {n_stays:,} ({pos_stays/n_stays:.1%})")

    fm.to_parquet(path, index=False, compression="snappy")
    print(f"  Saved to {path}  ({os.path.getsize(path) / 1e6:.1f} MB)")
    return fm


step("Feature matrix — load from disk or build")
feature_matrix = load_or_build_feature_matrix()

# --- Inspect the feature matrix ---
print("\n=== Feature Matrix Preview ===")
print(f"Shape       : {feature_matrix.shape}")
print(f"Columns     : {len(feature_matrix.columns)}")
print(f"Stays       : {feature_matrix[COL_STAY_ID].nunique():,}")
print(f"Label +rate : {feature_matrix['label'].mean():.1%}")
print()
print(feature_matrix.head(3).T)        # first 3 rows, transposed for readability
print()
print("=== Missingness (top 20 columns) ===")
missing = (feature_matrix.isnull().mean() * 100).sort_values(ascending=False).head(20)
print(missing.round(1).to_string())


# ============================================================
# 6. TRAIN / VAL / TEST SPLIT (PATIENT-LEVEL)
# ============================================================
def patient_level_split(
    feature_matrix: pd.DataFrame,
    patient_id_col: str = COL_PATIENT_ID,
    strategy: str = SPLIT_STRATEGY,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split on unique patients (not rows) to prevent any leakage between splits.

    strategy="time_based" (recommended):
        Uses anchor_year to split. Mirrors real deployment — model trained on
        historical patients, tested on future patients. Detects concept drift.
        train = anchor_year <= TRAIN_YEAR_MAX (2008-2016)
        val   = anchor_year == VAL_YEAR_MAX   (2017)
        test  = anchor_year >  VAL_YEAR_MAX   (2018-2019)

    strategy="random":
        Patients randomly assigned. More training data, but evaluation is
        optimistic (test patients may be from same period as train).
        Use for quick prototyping, not final evaluation.
    """
    if strategy == "time_based":
        if "anchor_year" not in feature_matrix.columns:
            raise ValueError("anchor_year column not found — needed for time_based split. "
                             "Add it to STATIC_COLS and re-run data loading.")
        patient_years = (
            feature_matrix.groupby(patient_id_col)["anchor_year"].first()
        )
        train_p = patient_years[patient_years <= TRAIN_YEAR_MAX].index
        val_p   = patient_years[patient_years == VAL_YEAR_MAX].index
        test_p  = patient_years[patient_years >  VAL_YEAR_MAX].index

    else:  # random
        patients = feature_matrix[patient_id_col].unique()
        death_by_patient = (
            feature_matrix.groupby(patient_id_col)["label"].max()
            .reindex(patients).fillna(0).astype(int).values
        )
        train_p, temp_p, _, temp_strat = train_test_split(
            patients, death_by_patient,
            test_size=(1 - TRAIN_FRAC),
            stratify=death_by_patient,
            random_state=RANDOM_SEED,
        )
        val_p, test_p = train_test_split(
            temp_p,
            test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
            stratify=temp_strat,
            random_state=RANDOM_SEED,
        )

    train_df = feature_matrix[feature_matrix[patient_id_col].isin(train_p)].reset_index(drop=True)
    val_df   = feature_matrix[feature_matrix[patient_id_col].isin(val_p)].reset_index(drop=True)
    test_df  = feature_matrix[feature_matrix[patient_id_col].isin(test_p)].reset_index(drop=True)

    for name, split in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        print(f"{name}: {len(split):>8,} rows | {split[patient_id_col].nunique():,} patients "
              f"| {split['label'].mean():.1%} positive")

    return train_df, val_df, test_df


step("Splitting into train / val / test (patient-level)")
train_df, val_df, test_df = patient_level_split(feature_matrix)


# ============================================================
# 7. PREPROCESSING
# ============================================================
def preprocess(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    test_df:  pd.DataFrame,
) -> tuple:
    """
    Encode categorical features. XGBoost handles numeric NaN natively,
    so no imputation is applied to continuous features.
    """
    feature_cols = [c for c in train_df.columns if c not in _DROP_COLS]

    encoders: dict[str, LabelEncoder] = {}
    for col in CATEGORICAL_COLS:
        if col not in feature_cols:
            continue
        le = LabelEncoder()
        combined = pd.concat([train_df[col], val_df[col], test_df[col]]).fillna("Unknown")
        le.fit(combined)
        for split in [train_df, val_df, test_df]:
            split[col] = le.transform(split[col].fillna("Unknown"))
        encoders[col] = le

    # Extract labels first (cheap), then select feature columns without copying
    y_train = train_df["label"].copy()
    y_val   = val_df["label"].copy()
    y_test  = test_df["label"].copy()

    # Reindex in-place — avoids allocating a full copy of each split
    X_train = train_df[feature_cols]
    X_val   = val_df[feature_cols]
    X_test  = test_df[feature_cols]

    # Free the full split DataFrames (they include label + id cols we no longer need)
    del train_df, val_df, test_df

    print(f"  Total features: {len(feature_cols)}")
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_cols, encoders


step("Preprocessing — encoding categoricals")
# Pass splits directly — no .copy() at call site, preprocess frees them internally
X_train, y_train, X_val, y_val, X_test, y_test, feature_cols, encoders = preprocess(
    train_df, val_df, test_df
)
del feature_matrix  # free the full feature matrix — splits are all we need now


# ============================================================
# 8. XGBOOST TRAINING
# ============================================================
def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val:   pd.DataFrame,
    y_val:   pd.Series,
) -> xgb.XGBClassifier:
    """
    Train XGBoost binary classifier with class imbalance correction.

    scale_pos_weight = neg_count / pos_count weights the positive class
    proportionally, equivalent to oversampling minorities in the loss.
    """
    pos  = int(y_train.sum())
    neg  = int(len(y_train) - pos)
    spw  = min(neg / pos, 50)   # cap at 50 — uncapped (~475) causes near-zero precision
    print(f"scale_pos_weight = {spw:.2f}  (neg={neg:,} / pos={pos:,}, raw ratio={neg/pos:.0f})")

    model = xgb.XGBClassifier(
        n_estimators          = 1000,
        max_depth             = 6,
        learning_rate         = 0.05,
        subsample             = 0.8,
        colsample_bytree      = 0.8,
        min_child_weight      = 10,
        gamma                 = 0.1,
        scale_pos_weight      = spw,
        objective             = "binary:logistic",
        eval_metric           = ["logloss", "aucpr"],
        early_stopping_rounds = 30,
        random_state          = RANDOM_SEED,
        n_jobs                = -1,
        device                = "cuda",
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    print(f"Best iteration: {model.best_iteration}")
    return model


step("Training XGBoost (CUDA) — watch val/aucpr below")
model = train_xgboost(X_train, y_train, X_val, y_val)


# ============================================================
# 9. EVALUATION
# ============================================================
def evaluate(
    model:      xgb.XGBClassifier,
    X:          pd.DataFrame,
    y:          pd.Series,
    split_name: str = "Test",
    threshold:  float = 0.5,
) -> dict:
    """
    Evaluate model with AUROC, AUPRC, Brier score, and calibration.
    Also compares to SOFA score as a clinical baseline.
    """
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    auroc  = roc_auc_score(y, probs)
    auprc  = average_precision_score(y, probs)
    brier  = brier_score_loss(y, probs)

    print(f"\n=== {split_name} Evaluation (threshold={threshold}) ===")
    print(f"  AUROC : {auroc:.4f}")
    print(f"  AUPRC : {auprc:.4f}")
    print(f"  Brier : {brier:.4f}  (lower = better calibration)")
    print()
    print(classification_report(y, preds, target_names=["No Deterioration", "Deterioration"]))

    # SOFA baseline comparison (if available in feature matrix)
    if "sofa_24hours_last" in X.columns:
        sofa_vals = X["sofa_24hours_last"].fillna(0)
        sofa_auroc = roc_auc_score(y, sofa_vals)
        sofa_auprc = average_precision_score(y, sofa_vals)
        print(f"  SOFA baseline AUROC={sofa_auroc:.3f}  AUPRC={sofa_auprc:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    RocCurveDisplay.from_predictions(y, probs, ax=axes[0],
                                     name=f"{split_name} (AUROC={auroc:.3f})")
    axes[0].set_title("ROC Curve")

    PrecisionRecallDisplay.from_predictions(y, probs, ax=axes[1],
                                             name=f"{split_name} (AUPRC={auprc:.3f})")
    axes[1].set_title("Precision-Recall Curve")

    CalibrationDisplay.from_predictions(y, probs, n_bins=10, ax=axes[2],
                                         name=split_name)
    axes[2].set_title("Calibration Curve")

    plt.suptitle(f"{split_name} Set — {LABEL_COL}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()

    return {"auroc": auroc, "auprc": auprc, "brier": brier, "probs": probs}


step("Evaluating model")
val_results  = evaluate(model, X_val,  y_val,  "Validation")
test_results = evaluate(model, X_test, y_test, "Test")


# ============================================================
# 10. THRESHOLD SELECTION
# ============================================================
def find_optimal_threshold(y_val: pd.Series, val_probs: np.ndarray, beta: float = 1.5) -> float:
    """
    Sweep thresholds and plot precision/recall/F-beta vs. threshold.
    Returns threshold that maximises F-beta.

    beta > 1 weights recall more than precision (Q8: recall is priority
    but precision should remain reasonable).
    """
    from sklearn.metrics import precision_recall_curve
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)

    beta2 = beta ** 2
    fbeta = ((1 + beta2) * precisions[:-1] * recalls[:-1]
             / (beta2 * precisions[:-1] + recalls[:-1] + 1e-9))
    best_idx = fbeta.argmax()
    best_threshold = thresholds[best_idx]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(thresholds, precisions[:-1], label="Precision")
    ax.plot(thresholds, recalls[:-1],    label="Recall")
    ax.plot(thresholds, fbeta,           label=f"F-beta (b={beta})")
    ax.axvline(best_threshold, color="red", linestyle="--",
               label=f"Best F-beta threshold = {best_threshold:.3f}")
    ax.set_xlabel("Decision Threshold")
    ax.set_title(f"Precision / Recall / F-beta (b={beta}) vs. Threshold")
    ax.legend()
    plt.tight_layout()
    plt.show()

    print(f"Optimal threshold (max F-beta b={beta}): {best_threshold:.3f}")
    print(f"  Precision: {precisions[best_idx]:.3f}  "
          f"Recall: {recalls[best_idx]:.3f}  "
          f"F-beta: {fbeta[best_idx]:.3f}")
    return best_threshold


step("Selecting optimal decision threshold")
best_threshold = find_optimal_threshold(y_val, val_results["probs"])
evaluate(model, X_test, y_test, "Test (optimal threshold)", threshold=best_threshold)


# ============================================================
# 11. SHAP ANALYSIS
# ============================================================
def shap_analysis(
    model:        xgb.XGBClassifier,
    X:            pd.DataFrame,
    max_display:  int = 30,
    n_sample:     int = 3000,
) -> shap.Explanation:
    """
    Compute and plot SHAP values for model explainability.
    Uses TreeExplainer (exact values for XGBoost — not sampled approximations).
    """
    if len(X) > n_sample:
        X_sample = X.sample(n_sample, random_state=RANDOM_SEED)
    else:
        X_sample = X.copy()

    print(f"Computing SHAP values on {len(X_sample):,} samples...")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)

    # --- 1. Beeswarm: importance + direction ---
    plt.figure(figsize=(10, 14))
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
    plt.title("SHAP Beeswarm — Feature Impact on Deterioration Risk", fontsize=13, pad=20)
    plt.tight_layout()
    plt.savefig("shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.show()

    # --- 2. Bar chart: mean |SHAP| ---
    plt.figure(figsize=(10, 10))
    shap.plots.bar(shap_values, max_display=max_display, show=False)
    plt.title("Mean |SHAP| Feature Importance", fontsize=13, pad=20)
    plt.tight_layout()
    plt.savefig("shap_bar.png", dpi=150, bbox_inches="tight")
    plt.show()

    # --- 3. Waterfall: single highest-risk prediction ---
    high_risk_idx = int(np.argmax(shap_values.values.sum(axis=1)))
    plt.figure(figsize=(10, 8))
    shap.plots.waterfall(shap_values[high_risk_idx], max_display=15, show=False)
    plt.title("SHAP Waterfall — Highest-Risk Patient Hour", fontsize=12, pad=20)
    plt.tight_layout()
    plt.savefig("shap_waterfall_high_risk.png", dpi=150, bbox_inches="tight")
    plt.show()

    # --- 4. Dependence plots for top-3 features ---
    shap_df    = pd.DataFrame(shap_values.values, columns=X_sample.columns)
    top_feats  = shap_df.abs().mean().nlargest(3).index.tolist()
    print(f"\nTop 3 features by mean |SHAP|: {top_feats}")

    for feat in top_feats:
        shap.plots.scatter(shap_values[:, feat], color=shap_values, show=False)
        plt.title(f"SHAP Dependence — {feat}", fontsize=12)
        plt.tight_layout()
        plt.savefig(f"shap_dependence_{feat}.png", dpi=150, bbox_inches="tight")
        plt.show()

    return shap_values


step("SHAP analysis — computing explanations")
shap_values = shap_analysis(model, X_test)


# ============================================================
# 12. FEATURE SELECTION + RETRAIN
# ============================================================
def select_top_features(shap_exp: shap.Explanation, n: int) -> list[str]:
    """Rank by mean |SHAP| and return top-n feature names."""
    importance = pd.Series(
        np.abs(shap_exp.values).mean(axis=0),
        index=shap_exp.feature_names,
    ).sort_values(ascending=False)
    top = importance.head(n).index.tolist()
    print(f"\n  Top {n} features by mean |SHAP|:")
    for rank, (feat, val) in enumerate(importance.head(n).items(), 1):
        print(f"    {rank:>3}. {feat:<45} {val:.4f}")
    return top


if TOP_N_FEATURES is not None:
    step(f"Feature selection — keeping top {TOP_N_FEATURES} features from SHAP")
    top_features = select_top_features(shap_values, TOP_N_FEATURES)

    X_train_top = X_train[top_features]
    X_val_top   = X_val[top_features]
    X_test_top  = X_test[top_features]

    step(f"Retraining XGBoost on {TOP_N_FEATURES} selected features")
    model_top = train_xgboost(X_train_top, y_train, X_val_top, y_val)

    step("Evaluating retrained model (top features)")
    val_results_top  = evaluate(model_top, X_val_top,  y_val,  f"Validation (top {TOP_N_FEATURES})")
    test_results_top = evaluate(model_top, X_test_top, y_test, f"Test (top {TOP_N_FEATURES})")

    best_threshold_top = find_optimal_threshold(y_val, val_results_top["probs"])
    evaluate(model_top, X_test_top, y_test,
             f"Test (top {TOP_N_FEATURES}, optimal threshold)", threshold=best_threshold_top)

    step("SHAP analysis on retrained model")
    shap_values_top = shap_analysis(model_top, X_test_top)
else:
    print("  TOP_N_FEATURES is None — skipping feature selection, using full model.")
    model_top       = model
    X_train_top     = X_train
    X_val_top       = X_val
    X_test_top      = X_test
    top_features    = feature_cols
    shap_values_top = shap_values


# ============================================================
# 13. SUBGROUP ANALYSIS (OPTIONAL)
# ============================================================
def subgroup_evaluation(
    model:   xgb.XGBClassifier,
    X_test:  pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Evaluate AUROC / AUPRC within patient subgroups.
    Useful for identifying where the model under-performs.
    """
    probs = model.predict_proba(X_test)[:, 1]
    results = []

    # By ICU unit
    if "first_careunit" in test_df.columns:
        for unit, idx in test_df.groupby("first_careunit").groups.items():
            shared = X_test.index.intersection(idx)
            if len(shared) < 50:
                continue
            mask = X_test.index.isin(shared)
            y_sub = test_df.loc[shared, "label"]
            p_sub = probs[mask]
            if y_sub.nunique() < 2:
                continue
            results.append({
                "subgroup": f"ICU={unit}",
                "n": len(y_sub),
                "pos_rate": y_sub.mean(),
                "auroc": roc_auc_score(y_sub, p_sub),
                "auprc": average_precision_score(y_sub, p_sub),
            })

    # By age group
    if "anchor_age" in X_test.columns:
        for label, (lo, hi) in [("age<50", (0, 50)), ("age50-70", (50, 70)), ("age>70", (70, 200))]:
            mask = (X_test["anchor_age"] >= lo) & (X_test["anchor_age"] < hi)
            y_sub = test_df.loc[X_test[mask].index, "label"]
            p_sub = probs[mask.values]
            if y_sub.nunique() < 2 or len(y_sub) < 50:
                continue
            results.append({
                "subgroup": label,
                "n": len(y_sub),
                "pos_rate": y_sub.mean(),
                "auroc": roc_auc_score(y_sub, p_sub),
                "auprc": average_precision_score(y_sub, p_sub),
            })

    result_df = pd.DataFrame(results).sort_values("auroc", ascending=False)
    print("\n=== Subgroup Evaluation ===")
    print(result_df.to_string(index=False))
    return result_df


subgroup_results = subgroup_evaluation(model_top, X_test_top, test_df.copy())


# ============================================================
# 14. SAVE ARTIFACTS
# ============================================================
model.save_model(MODEL_PATH)            # full-feature model kept for reference
model_top.save_model(MODEL_TOP_PATH)    # top-feature model — use this for inference
joblib.dump(encoders, ENCODERS_PATH)
with open(FEATURE_COLS_PATH, "w") as f:
    json.dump(top_features, f)          # top_features == feature_cols when TOP_N_FEATURES is None

print(f"\nSaved: {MODEL_PATH}, {MODEL_TOP_PATH}, {ENCODERS_PATH}, {FEATURE_COLS_PATH}")
print(f"Feature matrix : {FEATURE_MATRIX_PATH}  (reload with pd.read_parquet('{FEATURE_MATRIX_PATH}'))")
print("SHAP plots saved: shap_beeswarm.png, shap_bar.png, shap_waterfall_high_risk.png")
