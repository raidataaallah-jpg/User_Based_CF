"""User-user similarity metrics for User-Based Collaborative Filtering.

All functions work on a sparse user-item rating matrix ``R`` of shape
``(n_users, n_items)`` where ``0`` means "the user did not rate the item".
Only the items rated by **both** users of a pair are used, so a missing rating
is never treated as a rating of 0.

Two metrics are provided, each one in two forms:

* a *pair* function (one pair of users, easy to read and to test)
* a *matrix* function (all pairs at once with sparse operations, fast)

=========  ==============================  ==============================
Metric     Pair function                   Full ``(n_users, n_users)`` matrix
=========  ==============================  ==============================
Pearson    :func:`pearson_similarity`      :func:`pearson_similarity_matrix`
Cosine     :func:`cosine_similarity`       :func:`cosine_similarity_matrix`
=========  ==============================  ==============================

Common conventions
------------------
* Pairs with no co-rated item have a similarity of ``0.0``.
* Division by zero (zero variance for Pearson, zero norm for cosine) gives ``0.0``.
* In the matrix functions the diagonal is ``1.0`` when the user has a defined
  similarity with himself, and ``0.0`` otherwise (no ratings, or constant
  ratings for Pearson), the same value the pair function returns.
"""

import numpy as np

__all__ = [
    "pearson_similarity",
    "cosine_similarity",
    "pearson_similarity_matrix",
    "cosine_similarity_matrix",
]


# ---------------------------------------------------------------------------
# Pair functions
# ---------------------------------------------------------------------------

def pearson_similarity(R, user_means, user1, user2):
    """Pearson correlation between two users, centered on each user's mean.

    Only the items rated by both users are used. The ratings are centered
    around the average rating of each user (computed on all of his ratings),
    which is the form used in User-Based CF.

    Parameters
    ----------
    R : scipy.sparse matrix, shape (n_users, n_items)
        User-item rating matrix (``0`` = not rated).
    user_means : array-like, shape (n_users,)
        Average rating of each user (same split as ``R``).
    user1, user2 : int
        Row indices of the two users (0-based).

    Returns
    -------
    float
        Similarity in ``[-1, 1]``. ``0.0`` if the users have no co-rated item
        or if one of them has no variance on the co-rated items.
    """

    # Get the ratings of both users (sparse row -> dense vector)
    ratings1 = R[user1].toarray().flatten()
    ratings2 = R[user2].toarray().flatten()

    # Find movies rated by both users
    common = (ratings1 > 0) & (ratings2 > 0)

    # If there are no common movies
    if np.sum(common) == 0:
        return 0.0

    # Get common ratings
    r1 = ratings1[common]
    r2 = ratings2[common]

    # Mean-center the ratings
    r1_centered = r1 - user_means[user1]
    r2_centered = r2 - user_means[user2]

    # Numerator and denominator of the correlation
    numerator = np.sum(r1_centered * r2_centered)
    denominator = np.sqrt(
        np.sum(r1_centered ** 2) *
        np.sum(r2_centered ** 2)
    )

    # Avoid division by zero
    if denominator == 0:
        return 0.0

    return numerator / denominator


def cosine_similarity(R, user1, user2):
    """Cosine similarity between two users on their co-rated items.

    The raw ratings (not centered) of the items rated by both users are
    compared. Because ratings are positive the result is in ``[0, 1]``.

    Parameters
    ----------
    R : scipy.sparse matrix, shape (n_users, n_items)
        User-item rating matrix (``0`` = not rated).
    user1, user2 : int
        Row indices of the two users (0-based).

    Returns
    -------
    float
        Similarity in ``[0, 1]``. ``0.0`` if the users have no co-rated item.
    """

    # Get ratings of both users
    ratings1 = R[user1].toarray().flatten()
    ratings2 = R[user2].toarray().flatten()

    # Find common movies
    common = (ratings1 > 0) & (ratings2 > 0)

    # If no common movies
    if np.sum(common) == 0:
        return 0.0

    # Get common ratings
    r1 = ratings1[common]
    r2 = ratings2[common]

    # Dot product and norms
    numerator = np.sum(r1 * r2)
    denominator = np.sqrt(
        np.sum(r1 ** 2) *
        np.sum(r2 ** 2)
    )

    if denominator == 0:
        return 0.0

    return numerator / denominator


# ---------------------------------------------------------------------------
# Full similarity matrices
# ---------------------------------------------------------------------------

def _clean_similarity(numerator, denominator):
    """Divide safely, remove NaN/inf, clip to [-1, 1] and set the diagonal.

    Shared end of the two matrix functions.

    Parameters
    ----------
    numerator, denominator : numpy.ndarray, shape (n_users, n_users)
        ``denominator[u, v] > 0`` only if the pair has a defined similarity.

    Returns
    -------
    numpy.ndarray, shape (n_users, n_users)
        Clean similarity matrix.
    """

    # Division by zero (no co-rated items / zero variance or norm) -> 0.0
    similarity = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=similarity, where=denominator > 0)

    # NaN / inf -> 0.0 and remove tiny floating point errors
    similarity = np.nan_to_num(similarity, nan=0.0, posinf=0.0, neginf=0.0)
    similarity = np.clip(similarity, -1.0, 1.0)

    # Self-similarity = 1.0 when it is defined, 0.0 otherwise
    defined = np.diag(denominator) > 0
    np.fill_diagonal(similarity, defined.astype(np.float64))

    return similarity


def pearson_similarity_matrix(R, user_means):
    """Full user-user Pearson similarity matrix, computed with sparse products.

    Same definition as :func:`pearson_similarity` (co-rated items only,
    ratings centered on each user's mean) for all pairs at once. With ``B``
    the 0/1 mask of the rated items and ``C`` the centered ratings::

        numerator   = C @ C.T
        sum_sq      = (C ** 2) @ B.T      # sum of c_u^2 over items rated by u AND v
        denominator = sqrt(sum_sq * sum_sq.T)

    Parameters
    ----------
    R : scipy.sparse matrix, shape (n_users, n_items)
        User-item rating matrix (``0`` = not rated).
    user_means : array-like, shape (n_users,)
        Average rating of each user (same split as ``R``).

    Returns
    -------
    numpy.ndarray, shape (n_users, n_users)
        Symmetric matrix in ``[-1, 1]``, without NaN or inf.
    """

    R = R.tocsr().copy()
    R.eliminate_zeros()

    # Binary mask of rated items
    B = R.copy()
    B.data = np.ones_like(B.data, dtype=np.float64)

    # Mean-centered ratings (only on rated items, the sparsity pattern is kept)
    C = R.astype(np.float64)
    C.data = C.data - np.repeat(user_means, np.diff(C.indptr))

    # Squared centered ratings
    C2 = C.copy()
    C2.data = C2.data ** 2

    numerator = (C @ C.T).toarray()
    sum_sq = (C2 @ B.T).toarray()
    denominator = np.sqrt(sum_sq * sum_sq.T)

    return _clean_similarity(numerator, denominator)


def cosine_similarity_matrix(R):
    """Full user-user cosine similarity matrix, computed with sparse products.

    Same definition as :func:`cosine_similarity` (co-rated items only) for all
    pairs at once. With ``B`` the 0/1 mask of the rated items::

        numerator   = R @ R.T
        sum_sq      = (R ** 2) @ B.T      # sum of r_u^2 over items rated by u AND v
        denominator = sqrt(sum_sq * sum_sq.T)

    Parameters
    ----------
    R : scipy.sparse matrix, shape (n_users, n_items)
        User-item rating matrix (``0`` = not rated).

    Returns
    -------
    numpy.ndarray, shape (n_users, n_users)
        Symmetric matrix in ``[0, 1]``, without NaN or inf.
    """

    R = R.tocsr().astype(np.float64)
    R.eliminate_zeros()

    # Binary mask of rated items
    B = R.copy()
    B.data = np.ones_like(B.data)

    # Squared ratings
    R2 = R.copy()
    R2.data = R2.data ** 2

    numerator = (R @ R.T).toarray()
    sum_sq = (R2 @ B.T).toarray()
    denominator = np.sqrt(sum_sq * sum_sq.T)

    return _clean_similarity(numerator, denominator)
