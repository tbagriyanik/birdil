import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.aggregator import (NUM_CLASSES, NUM_SLOTS, ChunkAggregator,
                              build_aggregation_features)


class AggregationFeatureTests(unittest.TestCase):
    def test_feature_width(self):
        infos = [([0.7, 0.2, 0.1], 30), ([0.1, 0.8, 0.1], 20)]
        feats = build_aggregation_features(infos)
        self.assertEqual(feats.shape, (NUM_SLOTS * (NUM_CLASSES + 2),))
        # First slot carries the first chunk's probabilities.
        self.assertAlmostEqual(feats[0].item(), 0.7)
        self.assertAlmostEqual(feats[1].item(), 0.2)
        self.assertAlmostEqual(feats[2].item(), 0.1)
        self.assertEqual(feats[3].item(), 1.0)  # present flag
        # Empty slots are zeroed.
        self.assertEqual(feats[5 * 2].item(), 0.0)

    def test_overflow_chunks_merge_into_last_slot(self):
        infos = [([0.9, 0.05, 0.05], 10)] * (NUM_SLOTS + 3)
        feats = build_aggregation_features(infos)
        last_slot = feats[(NUM_SLOTS - 1) * (NUM_CLASSES + 2):]
        self.assertEqual(last_slot[NUM_CLASSES].item(), 1.0)

    def test_combine_returns_probabilities(self):
        aggregator = ChunkAggregator()
        infos = [([0.7, 0.2, 0.1], 30), ([0.1, 0.8, 0.1], 20)]
        probs = aggregator.combine(infos)
        self.assertEqual(len(probs), NUM_CLASSES)
        self.assertAlmostEqual(sum(probs), 1.0, places=5)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

    def test_save_and_load_roundtrip(self):
        import tempfile
        aggregator = ChunkAggregator()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "aggregator.pt")
            aggregator.save(path)
            loaded = ChunkAggregator.load(path)
        for (name, p), (_, q) in zip(aggregator.state_dict().items(),
                                    loaded.state_dict().items()):
            self.assertTrue(torch.equal(p, q), name)


if __name__ == "__main__":
    unittest.main()
