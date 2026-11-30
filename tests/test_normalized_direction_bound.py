"""Independent vector checks for the manuscript's normalization bound.

No production certificate code is imported or changed. The checks concern
real-arithmetic formulas evaluated numerically, not machine certification.
"""
import unittest

import numpy as np


def direction(z):
    z = np.asarray(z, dtype=np.float64)
    norm = np.linalg.norm(z)
    return z / norm if norm > 0 else np.zeros_like(z)


def direction_envelope(z, upper):
    """Stable evaluation of sqrt(2*(1-n/hypot(n,e))), with the zero case."""
    n, e = np.linalg.norm(z), np.linalg.norm(upper)
    if n == 0:
        return float(e > 0)
    radius = np.hypot(n, e)
    # Rationalization avoids subtracting nearly equal values when e/n is tiny.
    return np.sqrt(2.) * (e / radius) / np.sqrt(1. + n / radius)


class NormalizedDirectionBoundTests(unittest.TestCase):
    def test_random_nonnegative_box_perturbations(self):
        rng = np.random.default_rng(20261128)
        for size in (1, 2, 5, 23, 127):
            for _ in range(150):
                z = rng.exponential(size=size) * 10. ** rng.uniform(-6, 6)
                upper = rng.exponential(size=size) * 10. ** rng.uniform(-6, 6)
                z[rng.random(size) < .35] = 0
                upper[rng.random(size) < .35] = 0
                delta = upper * rng.random(size)
                actual = np.linalg.norm(direction(z + delta) - direction(z))
                bound = direction_envelope(z, upper)
                self.assertLessEqual(actual, bound + 3e-14)
                n = np.linalg.norm(z)
                if n:
                    simpler = min(np.sqrt(2.), np.linalg.norm(upper) / n)
                    self.assertLessEqual(bound, simpler + 3e-14)

    def test_orthogonal_nonnegative_vectors_attain_sharp_envelope(self):
        for norm in (1e-6, 1., 1e6):
            for ratio in (1e-10, 1e-6, .1, 1., 10., 1e6):
                z = np.array([norm, 0., 0.])
                delta = np.array([0., ratio * norm, 0.])
                actual = np.linalg.norm(direction(z + delta) - direction(z))
                np.testing.assert_allclose(actual, direction_envelope(z, delta),
                                           rtol=2e-13, atol=1e-15)

    def test_parallel_positive_tail_does_not_change_direction(self):
        z = np.array([.2, .3, 0., .5])
        for factor in (0., .01, 1., 100.):
            delta = factor * z
            np.testing.assert_allclose(direction(z + delta), direction(z), atol=2e-16)
            self.assertGreaterEqual(direction_envelope(z, delta), 0.)

    def test_common_spectral_and_residual_terms_cancel_in_score_bound(self):
        rng = np.random.default_rng(42)
        for _ in range(100):
            b2, b4, residual = rng.normal(size=(3, 11))
            z, upper = rng.exponential(size=(2, 11))
            delta = rng.random(11) * upper
            beta, gamma = rng.uniform(0, 2, size=2)
            radius = np.linalg.norm(b2)
            first = b2 - beta * radius * direction(z) - gamma * b4 + residual
            full = b2 - beta * radius * direction(z + delta) - gamma * b4 + residual
            actual = np.linalg.norm(full - first)
            bound = beta * radius * direction_envelope(z, upper)
            self.assertLessEqual(actual, bound + 2e-14)
            np.testing.assert_allclose(full - first,
                -beta * radius * (direction(z + delta) - direction(z)), atol=2e-15)

    def test_zero_vector_convention_and_discontinuity(self):
        zero = np.zeros(3)
        self.assertEqual(direction_envelope(zero, zero), 0.)
        np.testing.assert_array_equal(direction(zero), zero)
        beta, radius = .7, 2.
        for magnitude in (1., 1e-6, 1e-60, 1e-120):
            delta = np.array([0., magnitude, 0.])
            actual = beta * radius * np.linalg.norm(direction(delta) - direction(zero))
            self.assertAlmostEqual(actual, beta * radius)
            self.assertEqual(direction_envelope(zero, delta), 1.)
        # Zero beta or B2 norm makes the complete score difference zero.
        self.assertEqual(0. * direction_envelope(zero, np.ones(3)), 0.)

    def test_normalization_invalidates_original_one_sided_score_interval(self):
        z, delta = np.array([1., 0.]), np.array([0., 1.])
        score_change = -(direction(z + delta) - direction(z))
        self.assertGreater(score_change[0], 0.)
        self.assertLess(score_change[1], 0.)
        np.testing.assert_allclose(score_change, [1. - 1. / np.sqrt(2.), -1. / np.sqrt(2.)])

    def test_nonnegative_tail_and_fixed_weights_are_essential(self):
        z = np.array([1., 0.])
        signed_delta = np.array([-1., .01])
        actual = np.linalg.norm(direction(z + signed_delta) - direction(z))
        self.assertGreater(actual, direction_envelope(z, np.abs(signed_delta)))
        # Even zero localization error says nothing about separately tuned beta.
        self.assertEqual(direction_envelope(z, np.zeros(2)), 0.)
        self.assertGreater(np.linalg.norm(2. * direction(z) - direction(z)), 0.)


if __name__ == "__main__":
    unittest.main()
