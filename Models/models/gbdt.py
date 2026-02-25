"""
Gradient-boosted decision trees (GBDT) for hardness prediction.
Uses LightGBM (LGBMRegressor).
"""

import lightgbm as lgb


def get_gbdt_model(
    n_estimators=2000, # n_estimators = 200/500/2000
    max_depth=None,
    learning_rate=0.05,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=0,
    reg_lambda=1.0,
    device="cpu",
    num_leaves= 2048, # num_leaves=8192/4096/1024
    # early_stopping_rounds=50,
    early_stopping_rounds=None,
    **kwargs,
):
    """
    Return a LightGBM GBDT regressor.

    Args:
        n_estimators: Number of boosting rounds.
        max_depth: Maximum depth of each tree (-1 = no limit).
        learning_rate: Shrinks the contribution of each tree.
        min_child_samples: Minimum number of samples in a leaf.
        subsample: Row subsample ratio (0, 1].
        colsample_bytree: Column subsample ratio (0, 1].
        random_state: Random state for reproducibility.
        n_jobs: Number of parallel threads (-1 = all).
        verbosity: Verbosity (-1 = silent).
        device: "gpu" or "cuda" for GPU, "cpu" for CPU.
        **kwargs: Other arguments for lgb.LGBMRegressor.

    Returns:
        lightgbm.LGBMRegressor
    """
    return lgb.LGBMRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_samples=min_child_samples,
        min_split_gain=0.0,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=random_state,
        reg_lambda=reg_lambda,
        device=device,
        num_leaves=num_leaves,
        early_stopping_rounds=early_stopping_rounds,
        **kwargs,
    )
