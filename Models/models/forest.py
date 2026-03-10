"""
Random forest model for hardness prediction.
To limit model size (e.g. avoid ~14GB), reduce n_estimators and limit each tree
via max_depth / max_leaf_nodes / min_samples_leaf.
"""

from sklearn.ensemble import RandomForestRegressor


def get_forest_model(
    n_estimators=2000, # n_estimators = 200/500/2000
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=5,
    max_leaf_nodes=2048, # max_leaf_nodes = 8192/4096/2048
    max_samples=None,
    random_state=None,
    n_jobs=-1,
    **kwargs,
):
    """
    Return a random forest regressor.

    Parameters (tune these to limit model size vs accuracy)
    ----------
    n_estimators : int, default=50
        Number of trees in the forest. Total size ∝ n_estimators × size_per_tree.
        Reduce (e.g. 20–50) for smaller models; 100+ can be very large.
    max_depth : int or None, default=15
        Maximum depth of each tree. Shallower trees = smaller model per tree.
        None = no limit. Typical: 10–20 for size-limited models.
    min_samples_split : int or float, default=10
        Minimum samples required to split an internal node. Larger = fewer
        splits = smaller trees. int = absolute count; float = fraction of n_samples.
    min_samples_leaf : int or float, default=5
        Minimum samples required at a leaf. Larger = fewer leaves = smaller
        trees. int = absolute count; float = fraction of n_samples.
    max_leaf_nodes : int or None, default=1024
        Maximum number of leaf nodes per tree. Hard cap on each tree’s size.
        None = no limit. Typical: 256–2048 to keep forest size manageable.
    max_samples : int or float or None, default=None
        Number/fraction of samples to draw per tree (bootstrap). Smaller =
        slightly smaller/faster trees. int = count; float in (0, 1] = fraction; None = n_samples.
    random_state : int or None
        Random state for reproducibility.
    n_jobs : int, default=-1
        Number of parallel jobs (-1 = all cores).
    **kwargs
        Other arguments for sklearn.ensemble.RandomForestRegressor.

    Returns
    -------
    sklearn.ensemble.RandomForestRegressor
    """
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_leaf_nodes=max_leaf_nodes,
        max_samples=max_samples,
        random_state=random_state,
        n_jobs=n_jobs,
        **kwargs,
    )
