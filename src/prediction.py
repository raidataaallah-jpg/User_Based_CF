"""Rating prediction for user-based collaborative filtering.

Predictions use the classic mean-centered weighted average of the
neighbors' deviations::

    pred(u, i) = mean(u) + sum_v sim(u, v) * (r(v, i) - mean(v))
                           -----------------------------------
                                  sum_v |sim(u, v)|

where ``v`` ranges over the neighbors of ``u`` who rated item ``i``.

Neighbor selection is *not* redefined here: it is imported from
:mod:`src.neighborhood`.

Conventions
-----------
* ``R`` is a ``scipy.sparse`` user-item rating matrix (0 = not rated).
* Users and items are identified by their **0-based** indices. The test
  DataFrames use the raw 1-based MovieLens ids, which
  :func:`predict_dataset` converts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix

from src.neighborhood import get_neighbors

__all__ = ["predict_rating", "predict_dataset"]


def predict_rating(
    user_id: int,
    item_id: int,
    R: spmatrix,
    similarity_matrix: np.ndarray,
    user_rating_means: np.ndarray,
    neighbors: np.ndarray,
    global_mean: float,
) -> float:
    """Predict the rating of one user for one item.

    Fallbacks: if none of the neighbors rated the item (or the sum of
    absolute similarities is zero), the user's own mean is returned, or
    ``global_mean`` when the user has no mean (``<= 0``).

    Parameters
    ----------
    user_id : int
        0-based index of the target user.
    item_id : int
        0-based index of the target item.
    R : scipy.sparse matrix
        Training user-item rating matrix (0 = not rated).
    similarity_matrix : numpy.ndarray
        Square user-user similarity matrix.
    user_rating_means : numpy.ndarray
        Mean rating of every user, indexed by user row index.
    neighbors : numpy.ndarray
        0-based indices of the neighbors of ``user_id``
        (see :func:`src.neighborhood.get_neighbors`).
    global_mean : float
        Mean of all training ratings, used as last-resort fallback.

    Returns
    -------
    float
        Predicted rating, clipped to ``[1, 5]`` (the fallbacks are
        returned as is).
    """
    user_mean = user_rating_means[user_id]

    # Ratings of the neighbors for this item and their similarity to the user
    neighbor_ratings = R[neighbors, :][:, item_id].toarray().flatten()
    similarities = similarity_matrix[user_id, neighbors]

    # Keep only the neighbors who rated the item
    rated_mask = neighbor_ratings > 0

    neighbor_ratings = neighbor_ratings[rated_mask]
    similarities = similarities[rated_mask]
    rated_neighbors = neighbors[rated_mask]

    # No neighbor rated this item
    if len(rated_neighbors) == 0:
        if user_mean > 0:
            return user_mean
        return global_mean

    # Weighted deviations from each neighbor's own mean
    numerator = np.sum(
        similarities * (neighbor_ratings - user_rating_means[rated_neighbors])
    )
    denominator = np.sum(np.abs(similarities))

    # Avoid division by zero
    if denominator == 0:
        if user_mean > 0:
            return user_mean
        return global_mean

    prediction = user_mean + numerator / denominator

    # Keep the prediction on the rating scale
    return np.clip(prediction, 1, 5)


def predict_dataset(
    test: pd.DataFrame,
    R: spmatrix,
    similarity_matrix: np.ndarray,
    user_rating_means: np.ndarray,
    k: int,
    global_mean: float,
) -> np.ndarray:
    """Predict the rating of every (user, item) pair of a test set.

    Neighbors are computed once per user, then reused for all of that
    user's test rows.

    Parameters
    ----------
    test : pandas.DataFrame
        Test ratings with (at least) the columns ``user_id`` and
        ``item_id`` (raw **1-based** MovieLens ids).
    R : scipy.sparse matrix
        Training user-item rating matrix (0 = not rated).
    similarity_matrix : numpy.ndarray
        Square user-user similarity matrix.
    user_rating_means : numpy.ndarray
        Mean rating of every user, indexed by user row index.
    k : int
        Number of neighbors per user.
    global_mean : float
        Mean of all training ratings, used as last-resort fallback.

    Returns
    -------
    numpy.ndarray
        One prediction per test row, in the order of ``test``.
    """
    number_of_users = R.shape[0]

    # Precompute the neighbors of every user
    neighbors_by_user = [
        get_neighbors(similarity_matrix, user_id, k)
        for user_id in range(number_of_users)
    ]

    predictions = []

    for raw_user, raw_item in zip(test["user_id"], test["item_id"]):
        user_id = int(raw_user) - 1
        item_id = int(raw_item) - 1

        predictions.append(
            predict_rating(
                user_id,
                item_id,
                R,
                similarity_matrix,
                user_rating_means,
                neighbors_by_user[user_id],
                global_mean,
            )
        )

    return np.array(predictions)