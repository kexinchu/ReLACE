"""
Single decision tree model for hardness prediction.
"""

from sklearn.tree import DecisionTreeRegressor


def get_tree_model(
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=5,
    max_leaf_nodes=8192, # max_leaf_nodes = 4096
    random_state=None,
    **kwargs,
):
    """
    Return a single decision tree regressor.

    Parameters (tune these to limit model size vs accuracy)
    ----------
    max_depth : int or None, default=20
        Maximum depth of the tree. Deeper trees = more nodes = larger model.
        None = no limit (can lead to very large trees). Typical: 10–30.
    min_samples_split : int or float, default=10
        Minimum number of samples required to split an internal node. Larger
        values = fewer splits = smaller tree. int = absolute count; float = fraction of n_samples.
    min_samples_leaf : int or float, default=5
        Minimum number of samples required at a leaf. Larger = fewer leaves =
        smaller tree. int = absolute count; float = fraction of n_samples.
    max_leaf_nodes : int or None, default=4096
        Maximum number of leaf nodes. Hard cap on tree size; most direct way to
        limit model size. None = no limit. Typical: 512–8192 for smaller models.
    random_state : int or None
        Random state for reproducibility.
    **kwargs
        Other arguments for sklearn.tree.DecisionTreeRegressor.

    Returns
    -------
    sklearn.tree.DecisionTreeRegressor
    """
    return DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_leaf_nodes=max_leaf_nodes,
        random_state=random_state,
        **kwargs,
    )
