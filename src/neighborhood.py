"""Neighborhood selection utilities for user-based collaborative filtering.

This module reuses the pair-wise similarity measures from :mod:`src.similarity`
and provides helpers that build full user-user similarity matrices as well as
a top-k neighbor selector.

Conventions
-----------
- ``R`` is a ``scipy.sparse`` user-item rating matrix of shape
  ``(n_users, n_items)``. A value of ``0`` means "not rated".
- Users are identified by their **0-based row index** in ``R``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.sparse import spmatrix

from src.similarity import (
    cosine_similarity as pair_cosine_similarity,
    pearson_similarity as pair_pearson_similarity,
)

__all__ = [
    "cosine_similarity",
    "pearson_similarity",
    "build_similarity_matrix",
    "cosine_similarity_matrix",
    "build_pearson_matrix",
    "get_neighbors",
]

cosine_similarity = pair_cosine_similarity
pearson_similarity = pair_pearson_similarity


def build_similarity_matrix(
    R: spmatrix,
    similarity_fn: Callable[[int, int], float],
    diagonal: float = 1.0,
) -> np.ndarray:
    """Build a symmetric user-user similarity matrix.

    Only the upper triangle is computed; it is mirrored to the lower one.

    Parameters
    ----------
    R : scipy.sparse matrix
        User-item rating matrix, used only for its number of users.
    similarity_fn : callable
        Function ``f(user1, user2) -> float``. Wrap extra arguments
        (matrix, means, ...) with a lambda or ``functools.partial``.
    diagonal : float, default 1.0
        Value placed on the diagonal (self-similarity).

    Returns
    -------
    numpy.ndarray
        Float64 array of shape ``(n_users, n_users)``.
    """
    n_users = R.shape[0]
    matrix = np.zeros((n_users, n_users), dtype=np.float64)

    for user1 in range(n_users):
        for user2 in range(user1 + 1, n_users):
            similarity = similarity_fn(user1, user2)
            matrix[user1, user2] = similarity
            matrix[user2, user1] = similarity
        matrix[user1, user1] = diagonal

    return matrix


def cosine_similarity_matrix(R: spmatrix) -> np.ndarray:
    """Build the full user-user cosine similarity matrix for ``R``."""
    return build_similarity_matrix(
        R, lambda u1, u2: pair_cosine_similarity(R, u1, u2)
    )


def build_pearson_matrix(R: spmatrix, user_means: np.ndarray) -> np.ndarray:
    """Build the full user-user Pearson similarity matrix for ``R``."""
    return build_similarity_matrix(
        R, lambda u1, u2: pair_pearson_similarity(R, user_means, u1, u2)
    )


def get_neighbors(
    similarity_matrix: np.ndarray, user_id: int, k: int
) -> np.ndarray:
    """Return the indices of the ``k`` users most similar to ``user_id``."""
    similarities = similarity_matrix[user_id].copy()
    similarities[user_id] = -np.inf
    neighbors = np.argsort(similarities)[::-1]
    return neighbors[:k]