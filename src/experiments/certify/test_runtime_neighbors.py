import unittest
import numpy as np
from src.indexing.types import NeighborIndex
from src.smoothing.manifold import ManifoldSmoother
from src.experiments.certify.runtime_neighbors import timed_neighbors


class FakeAnnoy:
    def __init__(self, rows):
        self.rows = rows

    def get_nns_by_vector(self, vector, k):
        return list(range(min(k, len(self.rows))))

    def get_item_vector(self, idx):
        return self.rows[idx].tolist()


class NeighborTimingTest(unittest.TestCase):
    def test_matches_production(self):
        anchor = np.array([1, 2, 3], dtype=np.float32)
        for self_match in (True, False):
            for stored in (True, False):
                with self.subTest(self_match=self_match, stored=stored):
                    rows = np.stack([anchor + i + (0 if self_match else 1) for i in range(4)])
                    index = NeighborIndex("annoy", 3, "euclidean",
                        vectors=rows if stored else None, index=FakeAnnoy(rows))
                    expected = ManifoldSmoother(sigma=.1, index=index, knn_k=2)._get_neighbors(anchor)
                    actual, lookup, fetch = timed_neighbors(index, anchor, 2)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertTrue(actual.flags.owndata)
                    self.assertGreaterEqual(lookup, 0)
                    self.assertGreaterEqual(fetch, 0)

    def test_empty(self):
        index = NeighborIndex("annoy", 3, "euclidean", index=FakeAnnoy([]))
        with self.assertRaisesRegex(ValueError, "no neighbors"):
            timed_neighbors(index, np.zeros(3, dtype=np.float32), 2)


if __name__ == "__main__":
    unittest.main()
