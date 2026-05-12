"""
Tests for model.py — architecture correctness, output shapes, checkpoint I/O.
"""

import unittest
import tempfile
import os


class TestModelArchitectures(unittest.TestCase):

    def setUp(self):
        try:
            import torch
            self._torch = torch
            self._available = True
        except ImportError:
            self._available = False

    def _skip_if_no_torch(self):
        if not self._available:
            self.skipTest("PyTorch not installed")

    def test_lstm_bc_output_shape(self):
        self._skip_if_no_torch()
        from aero3d.model import LSTMBehaviorCloner
        torch = self._torch
        model = LSTMBehaviorCloner(state_dim=15, action_dim=4,
                                   hidden_dim=64, num_layers=2)
        x = torch.randn(4, 20, 15)   # (batch=4, seq=20, state=15)
        out, hidden = model(x)
        self.assertEqual(out.shape, (4, 4))
        self.assertIsNotNone(hidden)

    def test_mlp_bc_output_shape(self):
        self._skip_if_no_torch()
        from aero3d.model import MLPBehaviorCloner
        torch = self._torch
        model = MLPBehaviorCloner(state_dim=15, action_dim=4,
                                  seq_len=20, hidden_dim=64, num_layers=2)
        x = torch.randn(4, 20, 15)
        out, hidden = model(x)
        self.assertEqual(out.shape, (4, 4))

    def test_transformer_bc_output_shape(self):
        self._skip_if_no_torch()
        from aero3d.model import TransformerBC
        torch = self._torch
        model = TransformerBC(state_dim=15, action_dim=4,
                              seq_len=20, hidden_dim=64,
                              num_layers=2, num_heads=4)
        x = torch.randn(4, 20, 15)
        out, hidden = model(x)
        self.assertEqual(out.shape, (4, 4))

    def test_throttle_in_range(self):
        """Throttle output must be in [0, 1] (sigmoid activation)."""
        self._skip_if_no_torch()
        from aero3d.model import LSTMBehaviorCloner
        torch = self._torch
        model = LSTMBehaviorCloner(state_dim=15, action_dim=4,
                                   hidden_dim=64, num_layers=2)
        model.eval()
        with torch.no_grad():
            x = torch.randn(100, 20, 15)
            out, _ = model(x)
            throttle = out[:, 0]
            self.assertTrue((throttle >= 0.0).all())
            self.assertTrue((throttle <= 1.0).all())

    def test_controls_in_range(self):
        """Control surface outputs must be in [-1, 1] (tanh activation)."""
        self._skip_if_no_torch()
        from aero3d.model import LSTMBehaviorCloner
        torch = self._torch
        model = LSTMBehaviorCloner(state_dim=15, action_dim=4,
                                   hidden_dim=64, num_layers=2)
        model.eval()
        with torch.no_grad():
            x = torch.randn(100, 20, 15)
            out, _ = model(x)
            controls = out[:, 1:]
            self.assertTrue((controls >= -1.0).all())
            self.assertTrue((controls <= 1.0).all())

    def test_lstm_hidden_state_persistence(self):
        """LSTM hidden state should change between calls."""
        self._skip_if_no_torch()
        from aero3d.model import LSTMBehaviorCloner
        torch = self._torch
        model = LSTMBehaviorCloner(state_dim=15, action_dim=4,
                                   hidden_dim=64, num_layers=2)
        model.eval()
        with torch.no_grad():
            x = torch.randn(1, 20, 15)
            out1, h1 = model(x)
            out2, h2 = model(x, h1)
            # Outputs should differ because hidden state changed
            self.assertFalse(torch.allclose(out1, out2))

    def test_init_hidden_shape(self):
        self._skip_if_no_torch()
        from aero3d.model import LSTMBehaviorCloner
        torch = self._torch
        model = LSTMBehaviorCloner(state_dim=15, action_dim=4,
                                   hidden_dim=64, num_layers=3)
        h, c = model.init_hidden(batch_size=8, device=torch.device("cpu"))
        self.assertEqual(h.shape, (3, 8, 64))
        self.assertEqual(c.shape, (3, 8, 64))

    def test_build_model_factory(self):
        self._skip_if_no_torch()
        from aero3d.model import build_model
        for arch in ["lstm_bc", "mlp_bc", "transformer_bc"]:
            model = build_model(architecture=arch, hidden_dim=64, num_layers=2)
            self.assertIsNotNone(model)

    def test_build_model_unknown_raises(self):
        self._skip_if_no_torch()
        from aero3d.model import build_model
        with self.assertRaises(ValueError):
            build_model(architecture="nonexistent_arch")

    def test_count_parameters(self):
        self._skip_if_no_torch()
        from aero3d.model import LSTMBehaviorCloner, count_parameters
        model = LSTMBehaviorCloner(state_dim=15, action_dim=4,
                                   hidden_dim=64, num_layers=2)
        n_params = count_parameters(model)
        self.assertGreater(n_params, 0)

    def test_checkpoint_save_load(self):
        self._skip_if_no_torch()
        from aero3d.model import (
            LSTMBehaviorCloner, save_checkpoint, load_checkpoint
        )
        torch = self._torch
        model = LSTMBehaviorCloner(state_dim=15, action_dim=4,
                                   hidden_dim=32, num_layers=1)
        optimizer = torch.optim.Adam(model.parameters())

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name

        try:
            save_checkpoint(model, optimizer, epoch=5, val_loss=0.123, path=path)
            # Load into new model
            model2 = LSTMBehaviorCloner(state_dim=15, action_dim=4,
                                        hidden_dim=32, num_layers=1)
            ckpt = load_checkpoint(path, model2)
            self.assertEqual(ckpt["epoch"], 5)
            self.assertAlmostEqual(ckpt["val_loss"], 0.123)

            # Verify weights match
            for p1, p2 in zip(model.parameters(), model2.parameters()):
                self.assertTrue(torch.allclose(p1, p2))
        finally:
            os.unlink(path)

    def test_gradient_flow(self):
        """Gradients should flow through the entire model."""
        self._skip_if_no_torch()
        from aero3d.model import LSTMBehaviorCloner
        torch = self._torch
        model = LSTMBehaviorCloner(state_dim=15, action_dim=4,
                                   hidden_dim=32, num_layers=2)
        x = torch.randn(2, 10, 15, requires_grad=False)
        target = torch.rand(2, 4)
        out, _ = model(x)
        loss = ((out - target) ** 2).mean()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"No gradient for {name}")


if __name__ == "__main__":
    unittest.main()
