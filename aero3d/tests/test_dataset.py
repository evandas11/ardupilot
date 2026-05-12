"""
Tests for dataset.py — augmentation, normalization, dataset building.
"""

import math
import unittest
import numpy as np

from aero3d.dataset import (
    RunningNormalizer,
    augment_mirror_roll,
    augment_noise,
    augment_time_warp,
    STATE_DIM,
    ACTION_DIM,
)


class TestRunningNormalizer(unittest.TestCase):

    def test_fit_transform_zero_mean(self):
        data = np.random.randn(1000, STATE_DIM).astype(np.float32)
        norm = RunningNormalizer(STATE_DIM)
        norm.fit(data)
        transformed = norm.transform(data)
        self.assertAlmostEqual(float(transformed.mean()), 0.0, places=1)

    def test_fit_transform_unit_std(self):
        data = np.random.randn(1000, STATE_DIM).astype(np.float32)
        norm = RunningNormalizer(STATE_DIM)
        norm.fit(data)
        transformed = norm.transform(data)
        self.assertAlmostEqual(float(transformed.std()), 1.0, places=1)

    def test_inverse_transform(self):
        data = np.random.randn(100, STATE_DIM).astype(np.float32)
        norm = RunningNormalizer(STATE_DIM)
        norm.fit(data)
        transformed = norm.transform(data)
        recovered = norm.inverse_transform(transformed)
        np.testing.assert_allclose(recovered, data, atol=1e-5)

    def test_save_load(self, tmp_path=None):
        import tempfile, os
        data = np.random.randn(100, STATE_DIM).astype(np.float32)
        norm = RunningNormalizer(STATE_DIM)
        norm.fit(data)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name

        try:
            norm.save(path)
            loaded = RunningNormalizer.load(path)
            np.testing.assert_allclose(norm.mean, loaded.mean, atol=1e-6)
            np.testing.assert_allclose(norm.std, loaded.std, atol=1e-6)
        finally:
            os.unlink(path)

    def test_constant_feature_no_div_zero(self):
        """Constant feature should not cause division by zero."""
        data = np.ones((100, STATE_DIM), dtype=np.float32)
        norm = RunningNormalizer(STATE_DIM)
        norm.fit(data)
        transformed = norm.transform(data)
        self.assertFalse(np.any(np.isnan(transformed)))
        self.assertFalse(np.any(np.isinf(transformed)))


class TestAugmentMirrorRoll(unittest.TestCase):

    def test_doubles_dataset(self):
        states  = np.random.randn(100, STATE_DIM).astype(np.float32)
        actions = np.random.randn(100, ACTION_DIM).astype(np.float32)
        s2, a2 = augment_mirror_roll(states, actions)
        self.assertEqual(len(s2), 200)
        self.assertEqual(len(a2), 200)

    def test_roll_negated(self):
        states  = np.ones((10, STATE_DIM), dtype=np.float32)
        actions = np.ones((10, ACTION_DIM), dtype=np.float32)
        s2, a2 = augment_mirror_roll(states, actions)
        # Original rows: roll_rad (idx 0) = 1.0
        # Mirrored rows: roll_rad (idx 0) = -1.0
        np.testing.assert_allclose(s2[:10, 0], 1.0)
        np.testing.assert_allclose(s2[10:, 0], -1.0)

    def test_aileron_negated(self):
        states  = np.ones((10, STATE_DIM), dtype=np.float32)
        actions = np.ones((10, ACTION_DIM), dtype=np.float32)
        s2, a2 = augment_mirror_roll(states, actions)
        # Original aileron (action idx 1) = 1.0
        # Mirrored aileron = -1.0
        np.testing.assert_allclose(a2[:10, 1], 1.0)
        np.testing.assert_allclose(a2[10:, 1], -1.0)

    def test_throttle_unchanged(self):
        """Throttle should not be affected by roll mirroring."""
        states  = np.ones((10, STATE_DIM), dtype=np.float32)
        actions = np.ones((10, ACTION_DIM), dtype=np.float32) * 0.7
        s2, a2 = augment_mirror_roll(states, actions)
        np.testing.assert_allclose(a2[:, 0], 0.7)   # throttle unchanged


class TestAugmentNoise(unittest.TestCase):

    def test_noise_changes_values(self):
        states = np.zeros((100, STATE_DIM), dtype=np.float32)
        noisy  = augment_noise(states, std=0.1)
        self.assertFalse(np.allclose(states, noisy))

    def test_noise_magnitude(self):
        states = np.zeros((10000, STATE_DIM), dtype=np.float32)
        noisy  = augment_noise(states, std=0.02)
        # Empirical std should be close to 0.02
        self.assertAlmostEqual(float(noisy.std()), 0.02, places=2)

    def test_shape_preserved(self):
        states = np.random.randn(50, STATE_DIM).astype(np.float32)
        noisy  = augment_noise(states, std=0.05)
        self.assertEqual(noisy.shape, states.shape)


class TestAugmentTimeWarp(unittest.TestCase):

    def test_output_shape_changes(self):
        states  = np.random.randn(100, STATE_DIM).astype(np.float32)
        actions = np.random.randn(100, ACTION_DIM).astype(np.float32)
        s2, a2 = augment_time_warp(states, actions, warp_range=0.1)
        # Length should be within ±10% of original
        self.assertGreater(len(s2), 85)
        self.assertLess(len(s2), 115)

    def test_states_actions_same_length(self):
        states  = np.random.randn(100, STATE_DIM).astype(np.float32)
        actions = np.random.randn(100, ACTION_DIM).astype(np.float32)
        s2, a2 = augment_time_warp(states, actions)
        self.assertEqual(len(s2), len(a2))

    def test_dtype_preserved(self):
        states  = np.random.randn(50, STATE_DIM).astype(np.float32)
        actions = np.random.randn(50, ACTION_DIM).astype(np.float32)
        s2, a2 = augment_time_warp(states, actions)
        self.assertEqual(s2.dtype, np.float32)
        self.assertEqual(a2.dtype, np.float32)


class TestAeroDataset(unittest.TestCase):

    def setUp(self):
        try:
            import torch
            self._torch_available = True
        except ImportError:
            self._torch_available = False

    def test_dataset_length(self):
        if not self._torch_available:
            self.skipTest("PyTorch not installed")
        from aero3d.dataset import AeroDataset
        import torch
        n, seq_len = 200, 20
        states  = np.random.randn(n, STATE_DIM).astype(np.float32)
        actions = np.random.randn(n, ACTION_DIM).astype(np.float32)
        ds = AeroDataset(states, actions, seq_len=seq_len)
        self.assertEqual(len(ds), n - seq_len)

    def test_dataset_item_shapes(self):
        if not self._torch_available:
            self.skipTest("PyTorch not installed")
        from aero3d.dataset import AeroDataset
        import torch
        n, seq_len = 100, 20
        states  = np.random.randn(n, STATE_DIM).astype(np.float32)
        actions = np.random.randn(n, ACTION_DIM).astype(np.float32)
        ds = AeroDataset(states, actions, seq_len=seq_len)
        seq, act = ds[0]
        self.assertEqual(seq.shape, (seq_len, STATE_DIM))
        self.assertEqual(act.shape, (ACTION_DIM,))

    def test_dataset_with_normalizer(self):
        if not self._torch_available:
            self.skipTest("PyTorch not installed")
        from aero3d.dataset import AeroDataset
        import torch
        n, seq_len = 100, 10
        states  = np.random.randn(n, STATE_DIM).astype(np.float32) * 10
        actions = np.random.randn(n, ACTION_DIM).astype(np.float32)
        norm = RunningNormalizer(STATE_DIM)
        norm.fit(states)
        ds = AeroDataset(states, actions, seq_len=seq_len, normalizer=norm)
        seq, _ = ds[0]
        # Normalized values should be roughly in [-3, 3]
        self.assertLess(float(seq.abs().max()), 10.0)


if __name__ == "__main__":
    unittest.main()
