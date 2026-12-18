"""Top-N recommendation for user-based collaborative filtering.

The scores use the same rule as :func:`src.prediction.predict_rating`, but
they are computed for **all items at once** with sparse products, which is
much faster than calling ``predict_rating`` item by item.

Neighbor selection is imported from :mod:`src.neighborhood`.

Conventions
-----------
* ``R_train`` is a ``scipy.sparse`` user-item rating matrix (0 = not rated).
* Inside :func:`get_top_n_recommendations`, users and items are **0-based**.
  :func:`generate_top_n_all_users` returns **1-based** MovieLens ids.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix

from src.neighborhood import get_neighbors

__all__ = ["get_top_n_recommendations", "generate_top_n_all_users"]


def get_top_n_recommendations(
    user_id: int,
    R_train: spmatrix,
    similarity_matrix: np.ndarray,
    user_rating_means: np.ndarray,
    neighbors: np.ndarray,
    global_mean: float,
    N: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Top-N unseen items for one user.

    Only items the user did **not** rate in the training matrix are
    candidates. Candidates are sorted by predicted rating (highest
    first); ties are broken by item popularity (number of training
    ratings).

    Items no neighbor rated get the same fallback as ``predict_rating``:
    the user's mean, or ``global_mean`` if the user has no mean.

    Parameters
    ----------
    user_id : int
        0-based index of the target user.
    R_train : scipy.sparse matrix
        Training user-item rating matrix (0 = not rated).
    similarity_matrix : numpy.ndarray
        Square user-user similarity matrix.
    user_rating_means : numpy.ndarray
        Mean rating of every user, indexed by user row index.
    neighbors : numpy.ndarray
        0-based indices of the neighbors of ``user_id``.
    global_mean : float
        Mean of all training ratings, used as last-resort fallback.
    N : int, default 10
        Number of items to recommend.

    Returns
    -------
    items : numpy.ndarray
        0-based item indices, best first.
    scores : numpy.ndarray
        Predicted ratings of ``items``.
    """
    user_mean = user_rating_means[user_id]

    # Fallback value when no neighbor rated the item (same as predict_rating)
    fallback = user_mean if user_mean > 0 else global_mean

    # Ratings of the neighbors (k x items) and their similarity to the user
    neighbor_matrix = R_train[neighbors].tocsr()
    similarities = similarity_matrix[user_id, neighbors]

    # 1 where the neighbor rated the item
    rated = neighbor_matrix.copy()
    rated.data = np.ones_like(rated.data, dtype=np.float64)

    # Neighbor ratings minus the neighbor's own mean (only where rated)
    centered = neighbor_matrix.astype(np.float64)
    centered.data = centered.data - np.repeat(
        user_rating_means[neighbors], np.diff(centered.indptr)
    )

    # Weighted deviations for every item at once
    numerator = centered.T @ similarities
    denominator = rated.T @ np.abs(similarities)

    predictions = np.full(R_train.shape[1], fallback, dtype=np.float64)
    valid = denominator > 0
    predictions[valid] = np.clip(
        user_mean + numerator[valid] / denominator[valid], 1, 5
    )

    # Candidates = items the user did NOT rate in the training matrix
    user_row = R_train[user_id].toarray().flatten()
    candidates = np.where(user_row == 0)[0]

    # Highest prediction first, ties broken by popularity
    popularity = np.diff(R_train.tocsc().indptr)
    order = np.lexsort((-popularity[candidates], -predictions[candidates]))
    top_items = candidates[order][:N]

    return top_items, predictions[top_items]


def generate_top_n_all_users(
    R_train: spmatrix,
    similarity_matrix: np.ndarray,
    user_rating_means: np.ndarray,
    k: int,
    global_mean: float,
    N: int = 10,
) -> pd.DataFrame:
    """Top-N recommendation lists for every user of one split.

    Parameters
    ----------
    R_train : scipy.sparse matrix
        Training user-item rating matrix (0 = not rated).
    similarity_matrix : numpy.ndarray
        Square user-user similarity matrix.
    user_rating_means : numpy.ndarray
        Mean rating of every user, indexed by user row index.
    k : int
        Number of neighbors per user.
    global_mean : float
        Mean of all training ratings, used as last-resort fallback.
    N : int, default 10
        Number of items recommended per user.

    Returns
    -------
    pandas.DataFrame
        Columns ``user_id``, ``item_id`` (both **1-based**), ``rank``
        (1 = best) and ``predicted_rating``.
    """
    rows = []

    for user_id in range(R_train.shape[0]):
        neighbors = get_neighbors(similarity_matrix, user_id, k)

        items, scores = get_top_n_recommendations(
            user_id,
            R_train,
            similarity_matrix,
            user_rating_means,
            neighbors,
            global_mean,
            N,
        )

        for rank, (item, score) in enumerate(zip(items, scores), start=1):
            rows.append((user_id + 1, item + 1, rank, score))

    return pd.DataFrame(
        rows,
        columns=["user_id", "item_id", "rank", "predicted_rating"],
    )