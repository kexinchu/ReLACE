"""
Linear regression model for hardness prediction.
"""

from sklearn.linear_model import LinearRegression


def get_linear_model(**kwargs):
    """
    Return a linear regression estimator.

    Args:
        **kwargs: Passed to sklearn.linear_model.LinearRegression
            (e.g. fit_intercept=True, positive=False).

    Returns:
        sklearn.linear_model.LinearRegression
    """
    return LinearRegression(**kwargs)
