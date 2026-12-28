"""Small CPU checks for the sampling, Gaussian fit and guided update."""

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from kgr import reconstruct
from kgr.atoms import GaussianField, grid_axes
from kgr.config import Band
from kgr.data import h5_slice, phantom, sampling
from kgr.low_rank import complete
from kgr.reconstruction import rss


class KGRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_grid_matches_pointwise_values_and_gradients(self):
        shape = (15, 20)
        axes = tuple(v.double() for v in grid_axes(shape, "cpu"))
        points = torch.cartesian_prod(*axes)
        for per_atom in (False, True):
            band = Band(7, 2, 0.1, 3, False, 0.5, per_atom)
            field = GaussianField(
                shape,
                3,
                1,
                9,
                band,
                np.random.RandomState(3),
                torch.Generator().manual_seed(3),
                "cpu",
            ).double()
            with torch.no_grad():
                field.a.normal_()
                field.b.normal_()
            direct, factored = field(points), field.grid(axes)
            torch.testing.assert_close(direct, factored)
            probe = torch.randn_like(direct)
            a = torch.autograd.grad(direct, tuple(field.parameters()), probe)
            b = torch.autograd.grad(factored, tuple(field.parameters()), probe)
            for u, v in zip(a, b):
                torch.testing.assert_close(u, v)

    def test_guide_fraction_and_data_consistency(self):
        # A full-rank projection leaves the input unchanged. An 8 x 8 window
        # covers the center 64 times and the corner only once.
        a = torch.full((1, 16, 16), 2 + 1j, dtype=torch.complex64)
        mask = torch.zeros(16, 16, dtype=torch.bool)
        mask[:, 1] = True
        guide = torch.where(mask, a, 4 - 2j)
        result = complete(a, mask, 8, 64, 1, guide)
        torch.testing.assert_close(result[0, 8, 8], torch.tensor(2.02 + 0.97j))
        lam = 64 / 99
        torch.testing.assert_close(result[0, 0, 0], (a[0, 0, 0] + lam * guide[0, 0, 0]) / (1 + lam))
        self.assertTrue(torch.equal(result[:, mask], a[:, mask]))

    def test_masks_and_input_layouts(self):
        patterns = ("poisson_R6", "poisson_R10", "radial_R6", "radial_R10")
        for shape in [(218, 170), (218, 180), (640, 320)]:
            for label in patterns:
                m = sampling(shape, label)
                self.assertEqual(m.shape, shape)
                self.assertEqual(m.dtype, np.bool_)
                self.assertTrue(m.any() and not m.all())
        for name, count in [("equispaced_R4", 99), ("equispaced_R8", 51)]:
            m = sampling((640, 320), name)
            self.assertTrue((m == m[0]).all())
            self.assertEqual(m[0].sum(), count)
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "slice.h5"
            with h5py.File(src, "w") as f:
                f["kspace"] = np.ones((1, 4, 642, 322), "F")
            self.assertEqual(h5_slice("fastMRI", src, 0).shape, (4, 640, 320))
            with h5py.File(src, "w") as f:
                f["kspace"] = np.ones((1, 218, 170, 24), "f")
            self.assertEqual(h5_slice("CC359", src, 0).shape, (12, 218, 170))

    def test_demo_preserves_input_units(self):
        truth, mask = phantom()
        y = np.where(mask, truth * 3, 0)
        saved = y.copy()
        result = reconstruct(y, mask, profile="demo", device="cpu", return_stages=True)
        np.testing.assert_array_equal(saved, y)
        for z in (result.stages["initial"], result.stages["guide"], result.kspace):
            np.testing.assert_array_equal(z[:, mask], y[:, mask])
        np.testing.assert_array_equal(
            result.stages["guide"][:, ~mask], result.stages["raw"][:, ~mask]
        )
        self.assertTrue(np.any(result.kspace[:, ~mask]))
        np.testing.assert_allclose(result.rss, rss(result.kspace))
        self.assertTrue(np.isfinite(result.rss).all())

    def test_reject_unmasked_or_empty_input(self):
        x, mask = phantom()
        for y in (x, np.zeros_like(x)):
            with self.assertRaises(ValueError):
                reconstruct(y, mask, profile="demo", device="cpu")


if __name__ == "__main__":
    unittest.main()
