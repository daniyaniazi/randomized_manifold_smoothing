"""Instrument neighbor ID lookup separately from vector materialization."""
from time import perf_counter

import numpy as np

from src.indexing.base import query_index


def timed_neighbors(index, anchor, k):
    """Preserve ManifoldSmoother's K+1 query and optional self-match removal."""
    start = perf_counter()
    ids = query_index(index=index, k=k + 1, vector=anchor)
    lookup_seconds = perf_counter() - start
    start = perf_counter()
    if index.vectors is None:
        if index.backend != "annoy":
            raise ValueError("Neighbor vectors require stored vectors for this backend.")
        rows = [index.index.get_item_vector(int(idx)) for idx in ids]
        neighbors = np.asarray(rows, dtype=np.float32)
    else:
        neighbors = index.vectors[ids]
    if neighbors.shape[0] == 0:
        raise ValueError("Neighbor lookup returned no neighbors.")
    first_is_self = np.allclose(neighbors[0], anchor, rtol=1e-5, atol=1e-7)
    if first_is_self and neighbors.shape[0] > 1:
        neighbors = neighbors[1:k + 1]
    else:
        neighbors = neighbors[:k]
    neighbors = np.array(neighbors, dtype=np.float32, order="C", copy=True)
    vector_fetch_seconds = perf_counter() - start
    return neighbors, lookup_seconds, vector_fetch_seconds
