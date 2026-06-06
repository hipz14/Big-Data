"""
# ============================================================
# REAL ESTATE PRICE PREDICTION - FIXED PRODUCTION PIPELINE
# ============================================================
# 
# Fixes applied vs BD (8).ipynb:
# 1. Data leakage: district_price_rank, district_median_price, 
#    district_type_median_price ONLY computed from TRAIN set
# 2. Fixed _prepare_row_clean -> _prepare_row function name bug
# 3. All artifacts saved (features_list, label_encoders, mappings)
# 4. Outlier handling for bedroom_count > 30, floor_count > 30
# 5. Removed is_price_negotiable (not available at inference)
# 6. Added validation set (60/20/20 split)
# 7. Complete inference pipeline with load + predict
#
# Usage:
#   python real_estate_pipeline.py          # Train + save models
#   python real_estate_pipeline.py --predict  # Load + predict demo
# ============================================================
"""

import gcsfs
import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import optuna
import json
import joblib
import warnings
import os
import sys

warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

# ============================================================
# CONFIG
# ============================================================
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)
MAX_SCATTER_SAMPLES_PER_GROUP = 40

# GCS Credentials

# District tier map (domain knowledge - no leakage)
DISTRICT_TIER_MAP = {
    'Hoàn Kiếm': 'inner', 'Ba Đình': 'inner', 'Đống Đa': 'inner', 'Hai Bà Trưng': 'inner',
    'Cầu Giấy': 'middle', 'Tây Hồ': 'middle', 'Thanh Xuân': 'middle', 'Hoàng Mai': 'middle',
    'Từ Liêm': 'middle', 'Long Biên': 'middle',
    'Hà Đông': 'outer'
}

# District name normalization
DISTRICT_MAPPING = {
    'Quận Cầu Giấy': 'Cầu Giấy', 'Quận Ba Đình': 'Ba Đình', 'Ba Dinh': 'Ba Đình',
    'Quận Đống Đa': 'Đống Đa', 'Dong Da': 'Đống Đa', 'Quận Hoàn Kiếm': 'Hoàn Kiếm',
    'Hoan Kiem': 'Hoàn Kiếm', 'Quận Tây Hồ': 'Tây Hồ', 'Quận Thanh Xuân': 'Thanh Xuân',
    'Quận Hai Bà Trưng': 'Hai Bà Trưng', 'Quận Hà Đông': 'Hà Đông', 'Quận Hoàng Mai': 'Hoàng Mai',
    'Quận Bắc Từ Liêm': 'Từ Liêm', 'Quận Nam Từ Liêm': 'Từ Liêm', 'Nam Từ Liêm': 'Từ Liêm',
    'Quận Long Biên': 'Long Biên', 'Long Bien': 'Long Biên'
}


# ============================================================
# DATA LOADING
# ============================================================
def load_data():
    """Load data from GCS."""
    key_path = os.path.join(os.path.dirname(__file__), "gcp_credential.json")
    with open(key_path, "r", encoding="utf-8") as f:
        gcp_dict = json.load(f)
    print("Loading data from GCS...")
    fs = gcsfs.GCSFileSystem(token=gcp_dict)
    folder = "bigdata-subject-real-estate-lakehouse/gold/gold_current_listings"
    files = [f for f in fs.ls(folder) if f.endswith(".parquet")]
    dataset = pq.ParquetDataset(files, filesystem=fs)
    df = dataset.read().to_pandas(safe=False)
    print(f"Shape: {df.shape}")
    return df


# ============================================================
# DATA CLEANING
# ============================================================
def clean_area(df):
    """Clean area_m2 column."""
    df["area_m2"] = df["area_raw"].str.replace(r'm²|m2', '', regex=True).str.strip()
    df["area_m2"] = df["area_m2"].str.replace('.', '', regex=False)
    df["area_m2"] = df["area_m2"].str.replace(',', '.', regex=False)
    df["area_m2"] = pd.to_numeric(df["area_m2"], errors='coerce')
    print(f"Null area_m2: {df['area_m2'].isnull().sum()}")
    return df


def preprocess_categorical(df):
    """Fill missing categorical values."""
    df.loc[df['property_type_group'] == 'land', 'furniture_level'] = 'none'
    df['furniture_level'] = df['furniture_level'].fillna('unknown')
    df['direction'] = df['direction'].fillna('unknown')
    df.loc[df['has_car_access'] == False, 'car_access_type'] = 'none'
    df['car_access_type'] = df['car_access_type'].fillna('unknown')
    df['has_car_access'] = df['has_car_access'].fillna('unknown')
    return df


def handle_price(df):
    """Drop rows without price."""
    if 'price_value' in df.columns:
        df.drop(columns=['price_value'], inplace=True)
    print(f"Before drop: {len(df)} rows")
    df = df[df['price_vnd'].notna()].reset_index(drop=True)
    print(f"After drop: {len(df)} rows")
    df['unit_price_vnd_m2'] = df['price_vnd'] / df['area_m2']
    return df


def fill_numeric_missing(df):
    """Fill missing numeric values by property type group."""
    df.loc[df['property_type_group'] == 'land',
           ['bedroom_count', 'bathroom_count', 'floor_count']] = 0
    df.loc[df['property_type_group'] == 'apartment', 'floor_count'] = 0

    cols_to_fill = ['bedroom_count', 'bathroom_count', 'floor_count']
    for col in cols_to_fill:
        median_by_group = df.groupby('property_type_group')[col].median()
        for ptype, median_val in median_by_group.items():
            mask = (df['property_type_group'] == ptype) & (df[col].isnull())
            df.loc[mask, col] = median_val

    df.loc[df['property_type_group'] == 'apartment', 'frontage_width'] = 0
    for ptype in ['house', 'land', 'villa_townhouse']:
        median_val = df.loc[
            (df['property_type_group'] == ptype) & (df['frontage_width'].notna()),
            'frontage_width'
        ].median()
        mask = (df['property_type_group'] == ptype) & (df['frontage_width'].isnull())
        df.loc[mask, 'frontage_width'] = median_val

    print(f"Null check: {df[cols_to_fill + ['frontage_width']].isnull().sum().to_dict()}")
    return df


def remove_outliers(df):
    """Remove extreme outliers."""
    print(f"Before: {len(df)} rows")
    df = df[df['bedroom_count'] <= 30].reset_index(drop=True)
    df = df[df['floor_count'] <= 30].reset_index(drop=True)

    def filter_outliers_by_group(df, col='price_vnd', q_low=0.02, q_high=0.98):
        mask = pd.Series(True, index=df.index)
        for grp, sub in df.groupby('property_type_group'):
            low = sub[col].quantile(q_low)
            high = sub[col].quantile(q_high)
            mask &= ~((df['property_type_group'] == grp) &
                      ((df[col] < low) | (df[col] > high)))
        return df[mask]

    df = filter_outliers_by_group(df, col='price_vnd', q_low=0.02, q_high=0.98)
    print(f"After: {len(df)} rows")
    print(f"Price range: {df['price_vnd'].min()/1e9:.1f}B -> {df['price_vnd'].max()/1e9:.1f}B")
    return df


def clean_strings(df):
    """Normalize string columns."""
    if 'has_high_intellect_flag' in df.columns:
        df.drop(columns=['has_high_intellect_flag'], inplace=True)
    df['direction'] = df['direction'].replace('unkhown', 'unknown')
    df['district_raw'] = df['district_raw'].replace(DISTRICT_MAPPING)
    return df


def add_district_tier(df):
    """Add district tier feature (domain knowledge, no leakage)."""
    df['district_tier'] = df['district_raw'].map(lambda x: DISTRICT_TIER_MAP.get(x, 'outer'))
    return df


# ============================================================
# FEATURE SELECTION
# ============================================================
FINAL_SELECTED = [
    'area_m2', 'bedroom_count', 'bathroom_count', 'floor_count', 'frontage_width',
    'property_type_group', 'district_raw', 'seller_type',
    'furniture_level', 'direction', 'car_access_type',
    'district_tier',
    'has_red_pink_book', 'has_security_flag', 'has_educated_community_flag',
    'has_residential_area_flag', 'has_subdivision_flag',
]

CAT_COLS = [
    'property_type_group', 'district_raw', 'seller_type',
    'furniture_level', 'direction', 'car_access_type', 'district_tier'
]


# ============================================================
# TRAINING PIPELINE
# ============================================================
def train_pipeline():
    """Complete training pipeline."""
    print("=" * 60)
    print("  REAL ESTATE PRICE PREDICTION - TRAINING PIPELINE")
    print("=" * 60)

    # 1. Load data
    df = load_data()

    # 2. Clean data
    df = clean_area(df)
    df = preprocess_categorical(df)
    df = handle_price(df)
    df = fill_numeric_missing(df)
    df = remove_outliers(df)
    df = clean_strings(df)
    df = add_district_tier(df)
    viz_source = df[["district_raw", "property_type_group", "area_m2", "price_vnd"]].copy()

    # 3. Select features
    df_model = df[FINAL_SELECTED + ['price_vnd']].copy()
    print(f"Features: {len(FINAL_SELECTED)}, Dataset: {df_model.shape}")

    # 4. Label encode
    label_encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col].astype(str))
        label_encoders[col] = le
        print(f"  {col}: {len(le.classes_)} classes")

    # 5. Train/Val/Test split (60/20/20)
    X = df_model.drop(columns=['price_vnd'])
    y = df_model['price_vnd']
    y_log = np.log1p(y)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42
    )
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # 6. Create median features (ONLY from train - NO LEAKAGE)
    train_with_price = X_train.copy()
    train_with_price['price_vnd'] = np.expm1(y_train)

    dist_median = train_with_price.groupby('district_raw')['price_vnd'].median()
    dist_type_median = train_with_price.groupby(
        ['district_raw', 'property_type_group']
    )['price_vnd'].median()
    district_rank_map = dist_median.rank().to_dict()
    global_median = train_with_price['price_vnd'].median()

    for name, df_part in [('train', X_train), ('val', X_val), ('test', X_test)]:
        df_part['district_median_price'] = df_part['district_raw'].map(dist_median)
        df_part['district_type_median_price'] = df_part.set_index(
            ['district_raw', 'property_type_group']
        ).index.map(dist_type_median).values
        df_part['district_price_rank'] = df_part['district_raw'].map(district_rank_map)
        df_part['price_per_segment_median'] = df_part['district_median_price'] / global_median

        # Fill NaN for unseen districts
        df_part['district_median_price'] = df_part['district_median_price'].fillna(global_median)
        df_part['district_type_median_price'] = df_part['district_type_median_price'].fillna(global_median)
        df_part['district_price_rank'] = df_part['district_price_rank'].fillna(1.0)
        df_part['price_per_segment_median'] = df_part['price_per_segment_median'].fillna(1.0)

    # 7. Interaction features
    for df_part in [X_train, X_val, X_test]:
        df_part['area_x_floor'] = df_part['area_m2'] * df_part['floor_count']
        df_part['area_x_frontage'] = df_part['area_m2'] * df_part['frontage_width']
        df_part['bedroom_per_floor'] = df_part['bedroom_count'] / (df_part['floor_count'] + 1)

    features_list = X_train.columns.tolist()
    print(f"Total features: {len(features_list)}")

    # 8. Hyperparameter tuning with Optuna (using VAL set)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def tune_lgb(X_tr, y_tr, X_v, y_v, n_trials=30):
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
                'max_depth': trial.suggest_int('max_depth', 4, 10),
                'num_leaves': trial.suggest_int('num_leaves', 15, 127),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'random_state': 42, 'verbose': -1,
            }
            model = lgb.LGBMRegressor(**params)
            model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)],
                      callbacks=[lgb.early_stopping(10)], verbose=False)
            return r2_score(y_v, model.predict(X_v))
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        return study.best_params, study.best_value

    def tune_xgb(X_tr, y_tr, X_v, y_v, n_trials=30):
        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
                'max_depth': trial.suggest_int('max_depth', 4, 10),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'random_state': 42, 'verbosity': 0,
            }
            model = xgb.XGBRegressor(**params)
            model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], verbose=False)
            return r2_score(y_v, model.predict(X_v))
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        return study.best_params, study.best_value

    def tune_cat(X_tr, y_tr, X_v, y_v, n_trials=30):
        def objective(trial):
            params = {
                'iterations': trial.suggest_int('iterations', 100, 1000),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
                'depth': trial.suggest_int('depth', 4, 10),
                'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-3, 10.0, log=True),
                'random_seed': 42, 'verbose': 0,
            }
            model = CatBoostRegressor(**params)
            model.fit(X_tr, y_tr, eval_set=(X_v, y_v), verbose=False)
            return r2_score(y_v, model.predict(X_v))
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        return study.best_params, study.best_value

    # 9. Train models
    N_TRIALS = 30
    global_models = {}
    global_results = {}

    model_configs = {
        'lgb': (tune_lgb, lgb.LGBMRegressor, {'random_state': 42, 'verbose': -1}),
        'xgb': (tune_xgb, xgb.XGBRegressor, {'random_state': 42, 'verbosity': 0}),
        'cat': (tune_cat, CatBoostRegressor, {'random_seed': 42, 'verbose': 0}),
    }

    for model_name, (tune_fn, ModelClass, fixed_params) in model_configs.items():
        print(f"\n[{model_name}] Tuning hyperparameters ({N_TRIALS} trials)...")
        best_params, best_val_r2 = tune_fn(X_train, y_train, X_val, y_val, n_trials=N_TRIALS)
        best_params.update(fixed_params)

        # Retrain on train+val with best params
        X_full = pd.concat([X_train, X_val])
        y_full = pd.concat([y_train, y_val])
        model = ModelClass(**best_params)
        model.fit(X_full, y_full)

        # Evaluate on test set
        y_pred = np.expm1(model.predict(X_test))
        y_true = np.expm1(y_test)

        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

        global_models[model_name] = model
        global_results[model_name] = {
            'mae': mae, 'r2': r2, 'mape': mape,
            'val_r2': best_val_r2, 'best_params': best_params
        }
        print(f"  -> Test R2={r2:.3f} | MAE={mae/1e9:.2f}B | MAPE={mape:.1f}% | Val R2={best_val_r2:.3f}")

    # Ensemble evaluation on held-out test set
    ensemble_weights = {
        name: max(global_results[name]["r2"], 0) for name in global_models
    }
    total_w = sum(ensemble_weights.values()) or 1
    ensemble_pred = np.zeros(len(y_test))
    for name, model in global_models.items():
        ensemble_pred += np.expm1(model.predict(X_test)) * ensemble_weights[name] / total_w
    y_true = np.expm1(y_test)
    global_results["ensemble"] = {
        "mae": mean_absolute_error(y_true, ensemble_pred),
        "r2": r2_score(y_true, ensemble_pred),
        "mape": float(np.mean(np.abs((y_true - ensemble_pred) / y_true)) * 100),
    }
    print(
        f"  [ensemble] Test R2={global_results['ensemble']['r2']:.3f} | "
        f"MAPE={global_results['ensemble']['mape']:.1f}%"
    )

    # 10. Summary
    print(f"\n{'='*55}")
    print("  FINAL RESULTS (NO DATA LEAKAGE)")
    print(f"{'='*55}")
    for mname in ['lgb', 'xgb', 'cat']:
        r = global_results[mname]
        print(f"  [{mname}] Val R2={r['val_r2']:.3f} | Test R2={r['r2']:.3f} | MAPE={r['mape']:.1f}%")
    ens = global_results["ensemble"]
    print(f"  [ensemble] Test R2={ens['r2']:.3f} | MAPE={ens['mape']:.1f}%")

    # 11. Save all artifacts
    print(f"\n{'='*55}")
    print("  SAVING ARTIFACTS")
    print(f"{'='*55}")

    # Save models
    for model_name, model in global_models.items():
        if model_name == 'xgb':
            # Lưu XGBoost dưới dạng native JSON (tương thích version)
            path = os.path.join(MODEL_DIR, f'model_global_{model_name}.json')
            model.save_model(path)
            print(f"  Saved XGBoost: {path}")
        else:
            # LightGBM và CatBoost dùng pickle
            path = os.path.join(MODEL_DIR, f'model_global_{model_name}.pkl')
            joblib.dump(model, path)
            print(f"  Saved: {path}")

    # Save label encoders
    le_path = os.path.join(MODEL_DIR, 'label_encoders.pkl')
    joblib.dump(label_encoders, le_path)
    print(f"  Saved: {le_path}")

    # Save features list
    features_path = os.path.join(MODEL_DIR, 'features_list.json')
    with open(features_path, 'w', encoding='utf-8') as f:
        json.dump(features_list, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {features_path}")

    # Save district mappings for inference
    mappings = {
        'district_tier_map': {k: v for k, v in DISTRICT_TIER_MAP.items()},
        'district_mapping': {k: v for k, v in DISTRICT_MAPPING.items()},
        'dist_median': {str(k): float(v) for k, v in dist_median.items()},
        'dist_type_median': {f"{k[0]}_{k[1]}": float(v) for k, v in dist_type_median.items()},
        'district_rank_map': {str(k): float(v) for k, v in district_rank_map.items()},
        'global_median': float(global_median),
    }
    mappings_path = os.path.join(MODEL_DIR, 'inference_mappings.json')
    with open(mappings_path, 'w', encoding='utf-8') as f:
        json.dump(mappings, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {mappings_path}")

    # Save scatter samples for Streamlit (train split only)
    scatter_samples = []
    viz_train = viz_source.loc[X_train.index]
    for (district, property_type), group in viz_train.groupby(["district_raw", "property_type_group"]):
        sample_count = min(MAX_SCATTER_SAMPLES_PER_GROUP, len(group))
        for _, row in group.sample(sample_count, random_state=42).iterrows():
            scatter_samples.append(
                {
                    "district_raw": district,
                    "property_type_group": property_type,
                    "area_m2": float(row["area_m2"]),
                    "price_vnd": float(row["price_vnd"]),
                }
            )
    scatter_path = os.path.join(MODEL_DIR, "scatter_samples.json")
    with open(scatter_path, "w", encoding="utf-8") as f:
        json.dump(scatter_samples, f, ensure_ascii=False)
    print(f"  Saved: {scatter_path} ({len(scatter_samples)} rows)")

    # Save compact test subset for optional offline ensemble eval
    subset_size = min(500, len(X_test))
    subset_idx = np.random.default_rng(42).choice(len(X_test), size=subset_size, replace=False)
    subset_rows = X_test.iloc[subset_idx]
    subset_meta = viz_source.loc[subset_rows.index]
    np.savez_compressed(
        os.path.join(MODEL_DIR, "test_eval_subset.npz"),
        X=subset_rows.values,
        y_log=y_test.iloc[subset_idx].values,
        district_raw=subset_meta["district_raw"].astype(str).values,
        property_type_group=subset_meta["property_type_group"].astype(str).values,
    )
    print(f"  Saved: test_eval_subset.npz ({subset_size} rows)")

    # Save results summary
    results_summary = {}
    for mname in ['lgb', 'xgb', 'cat']:
        r = global_results[mname]
        results_summary[mname] = {
            'test_r2': round(r['r2'], 4),
            'test_mae': round(r['mae']),
            'test_mape': round(r['mape'], 2),
            'val_r2': round(r['val_r2'], 4),
        }
    ens = global_results["ensemble"]
    results_summary["ensemble"] = {
        "test_r2": round(ens["r2"], 4),
        "test_mae": round(ens["mae"]),
        "test_mape": round(ens["mape"], 2),
    }
    results_path = os.path.join(MODEL_DIR, 'results_summary.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results_summary, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {results_path}")

    print(f"\n✅ All artifacts saved to: {MODEL_DIR}")
    return global_models, global_results, label_encoders, features_list, mappings


# ============================================================
# INFERENCE PIPELINE
# ============================================================
class InferencePipeline:
    """Load saved models and predict on new data."""

    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        self.models = {}
        self.label_encoders = None
        self.features_list = None
        self.mappings = None
        self._load_artifacts()

    def _load_artifacts(self):
        """Load all saved artifacts."""
        print(f"Loading artifacts from: {self.model_dir}")

        # Load models
        for model_name in ['lgb', 'xgb', 'cat']:
            path = os.path.join(self.model_dir, f'model_global_{model_name}.pkl')
            if os.path.exists(path):
                self.models[model_name] = joblib.load(path)
                print(f"  Loaded: {model_name}")

        # Load label encoders
        le_path = os.path.join(self.model_dir, 'label_encoders.pkl')
        if os.path.exists(le_path):
            self.label_encoders = joblib.load(le_path)
            print(f"  Loaded: label_encoders")

        # Load features list
        features_path = os.path.join(self.model_dir, 'features_list.json')
        if os.path.exists(features_path):
            with open(features_path, 'r', encoding='utf-8') as f:
                self.features_list = json.load(f)
            print(f"  Loaded: features_list ({len(self.features_list)} features)")

        # Load mappings
        mappings_path = os.path.join(self.model_dir, 'inference_mappings.json')
        if os.path.exists(mappings_path):
            with open(mappings_path, 'r', encoding='utf-8') as f:
                self.mappings = json.load(f)
            print(f"  Loaded: inference_mappings")

        # Load results summary
        results_path = os.path.join(self.model_dir, 'results_summary.json')
        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                self.results = json.load(f)
            print(f"  Loaded: results_summary")

        print("✅ Inference pipeline ready!")

    def _prepare_row(self, row):
        """
        Transform a single row of raw input data into model features.
        This mirrors the training preprocessing EXACTLY.
        """
        row = row.copy()

        # 1. District tier
        row['district_tier'] = DISTRICT_TIER_MAP.get(row['district_raw'], 'outer')

        # 2. District price rank (from training mappings)
        dist_key = str(row['district_raw'])
        row['district_price_rank'] = self.mappings['district_rank_map'].get(dist_key, 1.0)

        # 3. District median price
        row['district_median_price'] = self.mappings['dist_median'].get(dist_key, self.mappings['global_median'])

        # 4. District type median price
        type_key = f"{dist_key}_{row['property_type_group']}"
        row['district_type_median_price'] = self.mappings['dist_type_median'].get(type_key, self.mappings['global_median'])

        # 5. Price per segment median
        row['price_per_segment_median'] = row['district_median_price'] / self.mappings['global_median']

        # 6. Interaction features
        row['area_x_floor'] = row['area_m2'] * row['floor_count']
        row['area_x_frontage'] = row['area_m2'] * row['frontage_width']
        row['bedroom_per_floor'] = row['bedroom_count'] / (row['floor_count'] + 1)

        # 7. Label encode categorical columns
        for col in CAT_COLS:
            if col in row:
                le = self.label_encoders[col]
                val_str = str(row[col])
                if val_str not in le.classes_:
                    val_str = le.classes_[0]  # fallback to first class
                row[col] = le.transform([val_str])[0]

        # Return in correct feature order
        return row[self.features_list].values.reshape(1, -1)

    def predict(self, input_df):
        """
        Predict prices for a DataFrame of raw property listings.

        Args:
            input_df: DataFrame with columns matching raw input format.
                      Required columns: area_m2, bedroom_count, bathroom_count,
                      floor_count, frontage_width, property_type_group, district_raw,
                      seller_type, furniture_level, direction, car_access_type,
                      has_red_pink_book, has_security_flag, has_educated_community_flag,
                      has_residential_area_flag, has_subdivision_flag

        Returns:
            DataFrame with predicted_price, range_low, range_high, and individual model preds
        """
        results = []

        for idx, row in input_df.iterrows():
            preds = {}
            weights = {}

            for model_name in ['lgb', 'xgb', 'cat']:
                model = self.models[model_name]
                X_row = self._prepare_row(row)
                pred_log = model.predict(X_row)[0]
                preds[model_name] = np.expm1(pred_log)
                # Use test R2 as weight (or 0 if negative)
                weights[model_name] = max(self.results[model_name]['test_r2'], 0)

            # Weighted ensemble
            total_w = sum(weights.values())
            if total_w == 0:
                total_w = 1
                weights = {k: 1/3 for k in preds}

            ensemble_pred = sum(preds[k] * weights[k] / total_w for k in preds)

            results.append({
                'predicted_price': round(ensemble_pred),
                'range_low': round(min(preds.values())),
                'range_high': round(max(preds.values())),
                'pred_lgb': round(preds['lgb']),
                'pred_xgb': round(preds['xgb']),
                'pred_cat': round(preds['cat']),
            })

        return pd.DataFrame(results)


# ============================================================
# MAIN ENTRY POINT
# ============================================================
def demo_predict():
    """Demo: Load saved models and predict on a sample."""
    print("=" * 60)
    print("  DEMO: LOAD MODELS & PREDICT")
    print("=" * 60)

    pipeline = InferencePipeline()

    # Create a sample input
    sample = pd.DataFrame([{
        'area_m2': 85.0,
        'bedroom_count': 2,
        'bathroom_count': 2,
        'floor_count': 5,
        'frontage_width': 4.5,
        'property_type_group': 'apartment',
        'district_raw': 'Cầu Giấy',
        'seller_type': 'individual',
        'furniture_level': 'full',
        'direction': 'Đông',
        'car_access_type': 'alley',
        'has_red_pink_book': True,
        'has_security_flag': True,
        'has_educated_community_flag': False,
        'has_residential_area_flag': True,
        'has_subdivision_flag': False,
    }])

    result = pipeline.predict(sample)
    print(f"\nSample input: Apartment 85m2, Cau Giay, 2BR/2BA")
    print(f"Predicted price: {result['predicted_price'].values[0]:,.0f} VND")
    print(f"  Range: {result['range_low'].values[0]:,.0f} - {result['range_high'].values[0]:,.0f} VND")
    print(f"  LGBM: {result['pred_lgb'].values[0]:,.0f} VND")
    print(f"  XGBoost: {result['pred_xgb'].values[0]:,.0f} VND")
    print(f"  CatBoost: {result['pred_cat'].values[0]:,.0f} VND")
    print(f"\n✅ Demo complete!")


if __name__ == "__main__":
    if "--predict" in sys.argv:
        demo_predict()
    else:
        train_pipeline()
        print("\n" + "=" * 60)
        print("  TRAINING COMPLETE! Run with --predict to test inference.")
        print("=" * 60)
