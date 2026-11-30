"""Empirical spectral normalization and a configurable polynomial response.

Historical class, method and parameter aliases are retained for saved callers.
These formulas do not establish a discrepancy-principle solution or SURE optimum.
"""
import numpy as np


class SpectralFilter:
    """Construct numerical scales and degree-four Gegenbauer filter gains."""
    def __init__(self, c_morozov: float = 0.05, alpha: float = 1.0, tau_gegen: float = 0.08):
        self.c_morozov = float(c_morozov)
        self.alpha = float(alpha)
        self.tau_gegen = float(tau_gegen)

    def normalization_parameters(self, sigma_max_sq: float, num_users: int, num_items: int, nnz: int):
        """
        Return the positive heuristic shift, normalization scale and radius ratio.

        The ratio is for the linear Gram operator and supplied leading singular
        value; it is not a contractivity guarantee for nonlinear Top-M scoring.
        """
        density = float(nnz) / max(1.0, float(num_users) * float(num_items))
        avg_item_deg = float(nnz) / max(1.0, float(num_items))
        noise_floor = self.c_morozov * float(sigma_max_sq) * np.sqrt(
            -np.log(max(density, 1e-12)) / max(1.0, avg_item_deg)
        )
        delta_star = max(1e-5, float(noise_floor))
        s_morozov = float(sigma_max_sq) + delta_star
        contracted_radius = float(sigma_max_sq) / s_morozov
        return delta_star, s_morozov, contracted_radius

    def compute_gegenbauer_recurrence_coeffs(self, K: int = 3, alpha_override: float = None):
        """
        Returns exact analytical recurrence coefficients (k, a_k, b_k) for orthogonal
        Gegenbauer polynomials C_k^{(alpha)}(xi) on xi in [-1, 1] up to degree K:
          C_0^{(alpha)}(xi) = 1
          C_1^{(alpha)}(xi) = 2 * alpha * xi
          C_k^{(alpha)}(xi) = a_k * xi * C_{k-1}^{(alpha)}(xi) - b_k * C_{k-2}^{(alpha)}(xi)
        """
        a = float(self.alpha if alpha_override is None else alpha_override)
        a = max(a, 1e-4)
        coeffs = []
        for k in range(2, K + 1):
            a_k = 2.0 * (k + a - 1.0) / float(k)
            b_k = (k + 2.0 * a - 2.0) / float(k)
            coeffs.append((k, a_k, b_k))
        return coeffs

    def normalized_spectrum(self, s_svd: np.ndarray, s_morozov: float) -> np.ndarray:
        """
        Evaluate and clip the empirical nonlinear spectral arguments to [0, 1].

        lambda_hat_k = sigma_k^4 / (sigma_1^2 * (sigma_k^2 + delta_*)).
        """
        sig_sq = np.asarray(s_svd, dtype=np.float64) ** 2
        sigma1_sq = max(float(sig_sq[0]), 1e-12)
        delta_star = max(float(s_morozov) - sigma1_sq, 1e-6)
        lam_hat = (sig_sq ** 2) / (sigma1_sq * (sig_sq + delta_star))
        return np.clip(lam_hat, 0.0, 1.0)

    def eval_gegenbauer_spectral_gains(
        self, s_svd: np.ndarray, s_morozov: float, alpha_override: float = None
    ) -> np.ndarray:
        """Evaluate a cubic Gegenbauer recurrence times the spectral argument.

        The resulting gain is degree four in the normalized argument. Endpoint
        normalization fixes the parameterized response, not ranking superiority.
        """
        a = float(self.alpha if alpha_override is None else alpha_override)
        a = max(a, 1e-4)
        lam_hat = self.normalized_spectrum(s_svd, s_morozov)
        xi = 2.0 * lam_hat - 1.0

        rec = self.compute_gegenbauer_recurrence_coeffs(K=3, alpha_override=a)
        _, a2, b2 = rec[0]
        _, a3, b3 = rec[1]

        c0 = np.ones_like(xi)
        c1 = 2.0 * a * xi
        c2 = a2 * xi * c1 - b2 * c0
        c3 = a3 * xi * c2 - b3 * c1

        c2_at_0 = -b2
        c2_at_1 = a2 * (2.0 * a) - b2
        c3_at_1 = (2.0 / 3.0) * a * (a + 1.0) * (2.0 * a + 1.0)

        passband_c2 = c2_at_1 / max(c2_at_1 - c2_at_0, 1e-12)
        c3_tilde = c3 / max(c3_at_1, 1e-12)

        gains = lam_hat * (passband_c2 - self.tau_gegen * c3_tilde)
        return gains.astype(np.float32)


    # Compatibility names used by archived experiments and saved configurations.
    solve_morozov_damping = normalization_parameters
    eval_morozov_spectrum = normalized_spectrum


MorozovSUREOptimizer = SpectralFilter
