"""
src/credit_models.py
====================
Credit risk classification pipeline.

Implements a modular pipeline for training, evaluating, and comparing
multiple ML classifiers for credit default prediction.

Models implemented:
  1. Logistic Regression     — Interpretable baseline (L2 regularized)
  2. Random Forest           — Bagging ensemble with feature importance
  3. Gradient Boosting       — Sequential boosting (sklearn)
  4. XGBoost Proxy           — Aggressive boosting (via sklearn GB with tuned params)
  5. Neural Network (MLP)    — Feed-forward deep learning proxy

Evaluation metrics:
  - AUC-ROC (primary)
  - Accuracy, Precision, Recall, F1-Score
  - Confusion matrix
  - 5-fold cross-validated AUC
  - Feature importance / coefficient analysis

Usage:
    from src.credit_models import CreditRiskPipeline
    pipeline = CreditRiskPipeline(config)
    pipeline.load_data("data/raw/credit_data.csv")
    pipeline.preprocess()
    results = pipeline.train_all()
    pipeline.evaluate_all()
"""

import time
import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any

from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier
)
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, roc_curve,
    classification_report, precision_recall_curve, average_precision_score
)
from sklearn.calibration import calibration_curve

warnings.filterwarnings("ignore")


class CreditRiskPipeline:
    """
    End-to-end credit risk modeling pipeline.

    Handles data loading, preprocessing, model training, evaluation,
    and explainability analysis in a clean, reproducible workflow.

    Parameters
    ----------
    config : dict
        Configuration dictionary with model hyperparameters.
        See configs/config.yaml for the expected structure.
    """

    # Model registry — maps names to sklearn constructors + config keys
    MODEL_REGISTRY = {
        "Logistic Regression": {
            "class": LogisticRegression,
            "config_key": "logistic_regression",
            "needs_scaling": True,
        },
        "Random Forest": {
            "class": RandomForestClassifier,
            "config_key": "random_forest",
            "needs_scaling": False,
        },
        "Gradient Boosting": {
            "class": GradientBoostingClassifier,
            "config_key": "gradient_boosting",
            "needs_scaling": False,
        },
        "XGBoost (Proxy)": {
            "class": GradientBoostingClassifier,
            "config_key": "xgboost_proxy",
            "needs_scaling": False,
        },
        "Neural Network": {
            "class": MLPClassifier,
            "config_key": "neural_network",
            "needs_scaling": True,
        },
    }

    def __init__(self, config: dict):
        self.config = config
        self.data_config = config.get("data", {})
        self.model_configs = config.get("credit_models", {})
        self.random_state = self.data_config.get("random_state", 42)

        # Populated during pipeline execution
        self.df: Optional[pd.DataFrame] = None
        self.feature_cols: List[str] = []
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.X_train_scaled = self.X_test_scaled = None
        self.scaler: Optional[StandardScaler] = None
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, dict] = {}

    def load_data(self, path: str) -> pd.DataFrame:
        """Load credit dataset from CSV."""
        self.df = pd.read_csv(path)
        self.feature_cols = [c for c in self.df.columns if c != "default"]
        print(f"[Pipeline] Loaded {path}: {self.df.shape[0]} rows × "
              f"{self.df.shape[1]} cols")
        print(f"[Pipeline] Default rate: {self.df['default'].mean():.1%}")
        return self.df

    def preprocess(self) -> None:
        """
        Split data and apply standardization.

        Performs:
          1. Stratified train/test split (75/25)
          2. StandardScaler fit on training data only (data leakage prevention)
          3. Transform both train and test sets
        """
        test_size = self.data_config.get("test_size", 0.25)

        X = self.df[self.feature_cols].values
        y = self.df["default"].values

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=y,
        )

        # Fit scaler on training data only — critical to avoid data leakage
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        print(f"[Pipeline] Train: {self.X_train.shape[0]} | "
              f"Test: {self.X_test.shape[0]} | "
              f"Features: {self.X_train.shape[1]}")
        print(f"[Pipeline] Train default rate: {self.y_train.mean():.1%} | "
              f"Test default rate: {self.y_test.mean():.1%}")

    def _build_model(self, name: str) -> Any:
        """Instantiate a model from the registry with config parameters."""
        reg = self.MODEL_REGISTRY[name]
        cfg = self.model_configs.get(reg["config_key"], {})

        # Map config keys to sklearn constructor arguments
        params = {"random_state": self.random_state}

        if name == "Logistic Regression":
            params.update({
                "C": cfg.get("C", 1.0),
                "max_iter": cfg.get("max_iter", 2000),
                "solver": cfg.get("solver", "lbfgs"),
                "penalty": cfg.get("penalty", "l2"),
            })
        elif name in ("Random Forest",):
            params.update({
                "n_estimators": cfg.get("n_estimators", 500),
                "max_depth": cfg.get("max_depth", 15),
                "min_samples_leaf": cfg.get("min_samples_leaf", 8),
                "min_samples_split": cfg.get("min_samples_split", 20),
                "max_features": cfg.get("max_features", "sqrt"),
                "n_jobs": -1,
            })
        elif name in ("Gradient Boosting", "XGBoost (Proxy)"):
            params.update({
                "n_estimators": cfg.get("n_estimators", 300),
                "max_depth": cfg.get("max_depth", 5),
                "learning_rate": cfg.get("learning_rate", 0.05),
                "subsample": cfg.get("subsample", 0.8),
                "min_samples_leaf": cfg.get("min_samples_leaf", 10),
            })
        elif name == "Neural Network":
            hl = cfg.get("hidden_layers", [128, 64, 32])
            params.update({
                "hidden_layer_sizes": tuple(hl),
                "activation": cfg.get("activation", "relu"),
                "solver": cfg.get("solver", "adam"),
                "max_iter": cfg.get("max_iter", 800),
                "early_stopping": cfg.get("early_stopping", True),
                "validation_fraction": cfg.get("validation_fraction", 0.15),
                "learning_rate_init": cfg.get("learning_rate_init", 0.001),
                "alpha": cfg.get("alpha", 0.0001),
            })

        model_class = reg["class"]
        return model_class(**params)

    def train_all(self) -> Dict[str, dict]:
        """
        Train all models in the registry and collect results.

        Returns
        -------
        dict
            Mapping of model name → results dict containing:
            model, auc, cv_auc, accuracy, precision, recall, f1,
            confusion_matrix, fpr, tpr, y_pred_prob, training_time
        """
        print("\n" + "=" * 65)
        print("  MODEL TRAINING")
        print("=" * 65)

        for name, reg in self.MODEL_REGISTRY.items():
            model = self._build_model(name)
            needs_scaling = reg["needs_scaling"]

            # Select appropriate data
            X_tr = self.X_train_scaled if needs_scaling else self.X_train
            X_te = self.X_test_scaled if needs_scaling else self.X_test

            # ── Train ────────────────────────────────────────────────────
            t0 = time.time()
            model.fit(X_tr, self.y_train)
            train_time = time.time() - t0

            # ── Predict ──────────────────────────────────────────────────
            y_pred = model.predict(X_te)
            y_prob = model.predict_proba(X_te)[:, 1]

            # ── Metrics ──────────────────────────────────────────────────
            auc = roc_auc_score(self.y_test, y_prob)
            acc = accuracy_score(self.y_test, y_pred)
            prec = precision_score(self.y_test, y_pred, zero_division=0)
            rec = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            cm = confusion_matrix(self.y_test, y_pred)
            fpr, tpr, _ = roc_curve(self.y_test, y_prob)

            # ── Cross-validation AUC (5-fold stratified) ─────────────────
            cv = StratifiedKFold(n_splits=5, shuffle=True,
                                  random_state=self.random_state)
            cv_scores = cross_val_score(
                model, X_tr, self.y_train,
                cv=cv, scoring="roc_auc"
            )
            cv_auc = cv_scores.mean()
            cv_std = cv_scores.std()

            # ── Precision-Recall curve ───────────────────────────────────
            pr_precision, pr_recall, _ = precision_recall_curve(
                self.y_test, y_prob
            )
            avg_prec = average_precision_score(self.y_test, y_prob)

            # ── Calibration curve ────────────────────────────────────────
            cal_true, cal_pred = calibration_curve(
                self.y_test, y_prob, n_bins=10, strategy="uniform"
            )

            # ── Store ────────────────────────────────────────────────────
            self.models[name] = model
            self.results[name] = {
                "model":             model,
                "auc":               auc,
                "cv_auc":            cv_auc,
                "cv_std":            cv_std,
                "accuracy":          acc,
                "precision":         prec,
                "recall":            rec,
                "f1":                f1,
                "confusion_matrix":  cm,
                "fpr":               fpr,
                "tpr":               tpr,
                "y_pred":            y_pred,
                "y_pred_prob":       y_prob,
                "pr_precision":      pr_precision,
                "pr_recall":         pr_recall,
                "avg_precision":     avg_prec,
                "cal_true":          cal_true,
                "cal_pred":          cal_pred,
                "training_time":     train_time,
            }

            print(f"  ✓ {name:25s} | AUC={auc:.4f} | "
                  f"CV-AUC={cv_auc:.4f}±{cv_std:.4f} | "
                  f"F1={f1:.4f} | {train_time:.2f}s")

        return self.results

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Extract feature importance from tree-based models.

        Uses Gini impurity-based importance from Gradient Boosting
        and Random Forest, then averages them for a consensus ranking.

        Returns
        -------
        pd.DataFrame
            Columns: feature, gb_importance, rf_importance, avg_importance
        """
        importances = {}

        for name in ["Gradient Boosting", "Random Forest", "XGBoost (Proxy)"]:
            if name in self.models:
                imp = self.models[name].feature_importances_
                importances[name] = pd.Series(imp, index=self.feature_cols)

        df_imp = pd.DataFrame(importances)
        df_imp["avg_importance"] = df_imp.mean(axis=1)
        df_imp = df_imp.sort_values("avg_importance", ascending=False)
        df_imp.index.name = "feature"

        return df_imp

    def get_lr_coefficients(self) -> pd.Series:
        """
        Get standardized Logistic Regression coefficients.

        Returns
        -------
        pd.Series
            Feature coefficients sorted by absolute value.
        """
        if "Logistic Regression" not in self.models:
            raise ValueError("Logistic Regression not trained.")

        coefs = pd.Series(
            self.models["Logistic Regression"].coef_[0],
            index=self.feature_cols,
            name="coefficient"
        )
        return coefs.sort_values()

    def get_performance_table(self) -> pd.DataFrame:
        """Build a summary DataFrame of all model metrics."""
        rows = []
        for name, r in self.results.items():
            rows.append({
                "Model":          name,
                "AUC-ROC":        r["auc"],
                "CV AUC":         r["cv_auc"],
                "CV Std":         r["cv_std"],
                "Accuracy":       r["accuracy"],
                "Precision":      r["precision"],
                "Recall":         r["recall"],
                "F1-Score":       r["f1"],
                "Avg Precision":  r["avg_precision"],
                "Train Time (s)": r["training_time"],
            })
        return pd.DataFrame(rows).sort_values("AUC-ROC", ascending=False)
