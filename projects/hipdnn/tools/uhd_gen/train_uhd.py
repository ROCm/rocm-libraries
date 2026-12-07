#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Train a LightGBM model for UHD heuristics on log(target) (see score_transform.py)."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

from . import score_transform
from .features import (
    UnseenCategoryError,
    encode_feature_value,
    evaluate_feature_rows,
    feature_reference,
)
from .progress import Phase

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "num_leaves": 127,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
}


def build_feature_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    categorical_encoding: dict[str, dict[str, int]] | None = None,
    *,
    signature: list | None = None,
    feature_evaluator: str | None = None,
) -> np.ndarray:
    """Project raw columns or batch inline expressions through the shared runtime."""
    if signature is not None:
        if any(isinstance(entry, dict) for entry in signature):
            _, values = evaluate_feature_rows(
                df, signature, categorical_encoding, feature_evaluator
            )
            return np.asarray(values, dtype=np.float64)
        feature_cols = [entry[1:] for entry in signature]
    if not feature_cols:
        raise ValueError("no feature columns; there is nothing to train on")

    columns = []
    for name in feature_cols:
        series = df[name]
        # Only b/i/u/f are numeric. pandas `category` would hand LightGBM first-seen codes,
        # which RFC 0019 §6.5 rules out, so it is encoded below like a string.
        if getattr(series.dtype, "kind", "O") in "biuf":
            columns.append(series.to_numpy(dtype=np.float64))
            if not np.isfinite(columns[-1]).all():
                raise ValueError(f"feature column {name!r} contains non-finite values")
            continue

        reference = feature_reference(name)
        codes = categorical_encoding.get(reference) if categorical_encoding else None
        encoded = np.empty(len(series), dtype=np.float64)
        for row, raw in enumerate(series):
            try:
                if codes is not None and isinstance(raw, str):
                    code = codes.get(raw)
                    if code is None:
                        raise UnseenCategoryError(
                            f"categorical value {raw!r} is not in the encoding for "
                            f"{reference}, whose vocabulary is {sorted(codes)}. The "
                            "encoding is derived from the training corpus and ships "
                            "with the model, so a value outside it has no number here "
                            "and none at inference either."
                        )
                    encoded[row] = float(code)
                else:
                    encoded[row] = encode_feature_value(reference, raw)
            except (TypeError, ValueError) as error:
                kind = (
                    UnseenCategoryError
                    if isinstance(error, UnseenCategoryError)
                    else ValueError
                )
                raise kind(f"feature column {name!r}, row {row}: {error}") from error
        columns.append(encoded)

    return np.column_stack(columns)


class _RoundProgress:
    """A LightGBM callback advancing `phase` to the boosting rounds run so far. Its order
    puts it before early stopping (30), so the round that stops the fit is counted;
    LightGBM reads the order from the instance."""

    def __init__(self, phase: Phase) -> None:
        self.phase = phase
        self.order = 10
        self.before_iteration = False

    def __call__(self, env) -> None:
        self.phase.advance(env.iteration + 1 - env.begin_iteration)


def train_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    group_cols: list[str] | None = None,
    params: dict | None = None,
    num_boost_round: int = 500,
    early_stopping_rounds: int = 50,
    n_splits: int = 5,
    categorical_encoding: dict[str, dict[str, int]] | None = None,
    feature_matrix: np.ndarray | None = None,
    cross_validation: list | None = None,
    report_progress: bool = False,
) -> lgb.Booster:
    """Train a LightGBM regressor on log(target) -- score_transform.TRAINED.

    `group_cols` identifies a problem (shape first, then device) and selects GroupKFold
    over shapes: every device's measurements of one shape fall in the same fold, so no
    shape is in both train and validation.
    `categorical_encoding` (from features.derive_categorical_encoding) is the map the
    model is fitted with, so it is the map the descriptor must ship.
    `cross_validation`, when a list, receives one dict: the folds (with `group_cols`), each
    fold's booster and the chosen tree count -- out-of-fold models for choosing an
    early-exit schedule (early_exit.py) without scoring rows a model was trained on.
    `report_progress` prints the `train` phase (progress.py): the cross-validated rounds
    out of `num_boost_round` (unit `cv-round`), then the final fit's rounds out of the
    count cross-validation chose (unit `round`).
    """
    X = (
        build_feature_matrix(df, feature_cols, categorical_encoding)
        if feature_matrix is None
        else feature_matrix
    )
    target = df[target_col].to_numpy(dtype=np.float64)
    if not np.isfinite(target).all() or (target <= 0).any():
        # RFC 0019 §8.3: a non-positive measurement is no measurement.
        raise ValueError(
            f"target {target_col!r} must contain finite, strictly positive values"
        )
    y = score_transform.forward(target)

    if params is None:
        params = dict(_DEFAULT_PARAMS)

    train_data = lgb.Dataset(
        X, label=y, feature_name=[f"f{index}" for index in range(X.shape[1])]
    )

    # `folds` takes precomputed splits; a plain split count must go in `nfold`.
    if group_cols:
        groups = df.groupby(group_cols[0]).ngroup().values
        cv_kwargs = {"folds": list(GroupKFold(n_splits=n_splits).split(X, y, groups))}
        logger.info("Using GroupKFold with %d shapes", len(np.unique(groups)))
    else:
        # stratified=True would use StratifiedKFold, which rejects a continuous target.
        cv_kwargs = {"nfold": n_splits, "stratified": False}
        logger.info("Using standard KFold with %d splits", n_splits)

    cv_progress = Phase("train", num_boost_round, "cv-round")
    callbacks = [lgb.early_stopping(early_stopping_rounds)]
    if report_progress:
        callbacks.append(_RoundProgress(cv_progress.start()))
    cv_results = lgb.cv(
        params,
        train_data,
        num_boost_round=num_boost_round,
        callbacks=callbacks,
        return_cvbooster=cross_validation is not None,
        **cv_kwargs,
    )
    if report_progress:
        cv_progress.end()
    cvbooster = cv_results.pop("cvbooster", None)

    metric_key = "valid rmse-mean"
    if metric_key not in cv_results:
        metric_key = list(cv_results.keys())[0]
    best_iter = len(cv_results[metric_key])
    best_rmse = cv_results[metric_key][-1]
    logger.info("Best iteration: %d, RMSE: %.4f", best_iter, best_rmse)

    fit_progress = Phase("train", best_iter, "round")
    model = lgb.train(
        params,
        train_data,
        num_boost_round=best_iter,
        callbacks=[_RoundProgress(fit_progress.start())] if report_progress else None,
    )
    if report_progress:
        fit_progress.end()
    logger.info("Trained model with %d trees", model.num_trees())
    if cross_validation is not None:
        cross_validation.append(
            {
                "folds": cv_kwargs.get("folds"),
                "boosters": list(cvbooster.boosters) if cvbooster is not None else [],
                "trees": model.num_trees(),
                "matrix": X,
            }
        )
    return model
