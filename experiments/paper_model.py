"""Explicit interventions around the score-compatible CM-GegenCF core.

The default full/numpy/seed42 path is the original model. Other variants share
its graph normalization and kernels, with the exact intervention recorded in
metadata. A seed sweep varies only the randomized resolvent decomposition:
the inherited base svds and training calibration still use fixed seed42.
"""
from __future__ import annotations

import ctypes
import inspect
import time
import numpy as np
import scipy.sparse as sp
from scipy.special import eval_gegenbauer

from data.split import perturb_edge_dropout
from models.proposed_model import CMGegenCF
from models.mathematical_modules import lib, fast_randomized_svd, apply_woodbury_resolvent_inplace
from trainers.optimizer import SpectralFilter


INTERVENTIONS = {
    "full": "Original complete CM score, including configured resolvent correction.",
    "no_gauge": "Set both item-degree exponents to zero; refit training anchors with unit gauge; retain cavity and resolvent.",
    "no_cavity": "Use P*x0 and P*TopM(P*x0), and zero diagonal subtraction in spectral projection; retain gauge and resolvent.",
    "no_local": "Remove B3 from score AND adaptive norm/anchor; retain B2, B4 and resolvent.",
    "no_spectral": "Remove Gegenbauer B4 from score AND adaptive norm/anchor; retain local and resolvent branches.",
    "no_resolvent": "Remove only the additive gamma*V*(lambda/(lambda+mu)-lambda)*V.T branch.",
    "no_adaptive": "Set user multiplier alpha=1, retaining empirical spectral normalization and every configured score branch.",
    "unit_radius": "Set propagation s=sigma1^2; use linear lambda=sigma_k^2/sigma1^2 in both spectral branches, no nonlinear shrink and no clipping.",
    "raw_spectrum": "Set propagation s=1; use raw lambda=sigma_k^2 in both spectral branches, no nonlinear shrink and no clipping.",
    "ridge_only": "Global control: Wout*V_res*diag(lambda/(lambda+mu))*V_res.T*Win*h; gamma ignored, no -lambda or local/cavity/Gegenbauer branches.",
    "spectral_only": "Global control: Wout*V_svd*diag(g(lambda_nonlin))*V_svd.T*Win*h; direct weighted input, no cavity/local/resolvent.",
}
FAMILIES = ("gegenbauer", "chebyshev", "legendre", "monomial", "linear")


def _csr(value):
    matrix = sp.csr_matrix(value, dtype=np.float32).copy()
    matrix.sum_duplicates(); matrix.sort_indices()
    matrix.indices = np.ascontiguousarray(matrix.indices, dtype=np.int32)
    matrix.indptr = np.ascontiguousarray(matrix.indptr, dtype=np.int32)
    matrix.data = np.ascontiguousarray(matrix.data, dtype=np.float32)
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("The recommendation kernels require finite nonnegative interactions")
    return matrix


class PaperModel:
    def __init__(self, config: dict, intervention="full", seed=42, backend="numpy", device="cpu",
                 filter_family="gegenbauer", matched_gain=False):
        if intervention not in INTERVENTIONS:
            raise ValueError(f"Unknown intervention: {intervention}")
        if backend not in ("numpy", "torch"):
            raise ValueError("backend must be numpy or torch (resolvent SVD only)")
        supplied = dict(config)
        self.filter_family = filter_family
        self.matched_gain = bool(matched_gain)
        self.batch_size_hint = supplied.pop("batch_size", None)
        if self.filter_family not in FAMILIES:
            raise ValueError(f"Unknown filter family: {self.filter_family}")
        defaults = {key: value.default for key, value in inspect.signature(CMGegenCF).parameters.items()}
        unknown = set(supplied) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown CM configuration fields: {sorted(unknown)}")
        self.config = {**defaults, **supplied}
        if self.config["m_keep"] < 1 or self.config["svd_rank"] < 1:
            raise ValueError("m_keep and svd_rank must be positive")
        if self.config["mu_res"] <= 0:
            raise ValueError("mu_res must be strictly positive")
        if self.config["sure_clip_min"] > self.config["sure_clip_max"]:
            raise ValueError("Invalid adaptive clipping interval")
        self.intervention, self.seed = intervention, int(seed)
        self.backend, self.device = backend, str(device)
        self.model = None
        self._gain_scale = 1.0
        self._res_svd = {"executed": False}
        self._anchor_policy = "Original training-only anchors, frozen after fit"

    @property
    def op_data(self):
        return None if self.model is None else self.model.op_data

    def fit(self, csr):
        start = time.perf_counter()
        matrix = _csr(csr)
        if min(matrix.shape) < 4 or matrix.nnz == 0:
            raise ValueError("Use a nonempty graph with at least four users/items for inherited svds")
        self._fit_shape, self._fit_nnz = list(matrix.shape), int(matrix.nnz)
        self._gain_scale = 1.0
        self._res_svd = {"executed": False}
        self._anchor_policy = "Original training-only anchors, frozen after fit"
        cfg = dict(self.config)
        if self.intervention == "no_gauge":
            cfg.update(eta_in=0.0, eta_out=0.0)
            self._anchor_policy = "Native training calibration rebuilt with unit gauge, then frozen"
        needs_res = (self.config["gamma_res"] != 0 and self.config["r_res"] > 0
                     and self.intervention not in ("no_resolvent", "spectral_only")) or self.intervention == "ridge_only"
        external_res = needs_res and (self.backend == "torch" or self.seed != 42
                         or self.intervention in ("unit_radius", "raw_spectrum", "ridge_only"))
        if not needs_res or external_res:
            cfg.update(gamma_res=0.0)
        self.model = CMGegenCF(**cfg).fit(matrix)
        self.model.gamma_res = self.config["gamma_res"]
        self._original_s = float(self.op_data["s_morozov"])
        self._original_delta = float(self.op_data["delta_morozov"])
        self._original_gains = self.model.lam_norm.copy()
        if self.intervention == "unit_radius":
            self.op_data["s_morozov"] = float(self.op_data["sigma1_sq"])
            self.op_data["delta_morozov"] = 0.0
        elif self.intervention == "raw_spectrum":
            self.op_data["s_morozov"] = 1.0
            self.op_data["delta_morozov"] = 0.0
        self.op_data["contracted_radius"] = float(self.op_data["sigma1_sq"] / self.op_data["s_morozov"])
        self._set_filter()
        if self.intervention == "no_adaptive":
            self.model.sure_clip_min = self.model.sure_clip_max = 1.0
        if external_res:
            self._build_resolvent()
        elif needs_res:
            self._res_svd = {"executed": True, "backend": "numpy", "seed": 42,
                             "rank": int(self.op_data["r_res"]),
                             "q": min(int(self.op_data["r_res"]) + 16, min(matrix.shape) - 1),
                             "n_iter": 3, "source": "Original build_normalized_bipartite_operator"}
        else:
            self.op_data["gamma_res"] = 0.0
        changed_filter = self.filter_family != "gegenbauer" or self.matched_gain
        if self.intervention in ("no_cavity", "no_local", "no_spectral", "unit_radius", "raw_spectrum") or (
                changed_filter and self.intervention not in ("ridge_only", "spectral_only")):
            self._recalibrate(matrix)
        self.fit_seconds = time.perf_counter() - start
        return self

    def _spectrum(self):
        squares = self.op_data["s_svd"].astype(np.float64)**2
        if self.intervention == "raw_spectrum":
            return squares  # Deliberately retain values outside [0,1].
        if self.intervention == "unit_radius":
            return squares / float(self.op_data["sigma1_sq"])
        return SpectralFilter().normalized_spectrum(self.op_data["s_svd"], self.op_data["s_morozov"])

    def _set_filter(self):
        lam = self._spectrum()
        a, tau = max(float(self.config["gegenbauer_alpha"]), 1e-4), float(self.config["tau_gegen"])
        xi = 2 * lam - 1
        c = (2 * a + 1) / (2 * (a + 1))
        target = lam * (c - tau * eval_gegenbauer(3, a, xi) / eval_gegenbauer(3, a, 1.0))
        family = self.filter_family
        if family == "gegenbauer":
            gain = target
        elif family == "chebyshev":
            gain = lam * (c - tau * (4 * xi**3 - 3 * xi))
        elif family == "legendre":
            gain = lam * (c - tau * (5 * xi**3 - 3 * xi) / 2)
        elif family == "monomial":
            gain = lam * (c - tau * xi**3)
        else:
            gain = lam
        if self.matched_gain:
            source_rms = float(np.sqrt(np.mean(gain**2)))
            target_rms = float(np.sqrt(np.mean(target**2)))
            if source_rms == 0 and target_rms != 0:
                raise ValueError("Cannot RMS-match a zero spectral response")
            self._gain_scale = target_rms / source_rms if source_rms else 1.0
            gain = gain * self._gain_scale
        # Retain exact inherited recurrence/FP32 rounding for the original filter.
        if family == "gegenbauer" and self.intervention not in ("unit_radius", "raw_spectrum"):
            gain = self._original_gains.copy()
            self._gain_scale = 1.0
        if not np.isfinite(gain).all():
            raise FloatingPointError("Unclipped spectrum produced nonfinite gain; do not silently clip")
        self._spectral_argument = lam
        self._target_rms = float(np.sqrt(np.mean(target**2)))
        self.model.lam_norm = np.ascontiguousarray(gain, dtype=np.float32)
        self.op_data["gegenbauer_gains"] = self.model.lam_norm

    def _build_resolvent(self):
        op = self.op_data
        rank = min(int(self.config["r_res"]), min(op["R_bar"].shape) - 2)
        if rank < 1:
            raise ValueError("The global ridge control requires a positive resolvent rank")
        q = min(rank + 16, min(op["R_bar"].shape) - 1)
        if self.backend == "numpy":
            singular, vt = fast_randomized_svd(op["R_bar"], rank, n_oversamples=16, n_iter=3, seed=self.seed)
        else:
            import torch
            device = torch.device(self.device)
            if device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("Requested CUDA resolvent backend is unavailable")
            coo = op["R_bar"].tocoo()
            operator = torch.sparse_coo_tensor(torch.as_tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device),
                       torch.as_tensor(coo.data, device=device), coo.shape, device=device).coalesce()
            devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                torch.manual_seed(self.seed)
                u, s, v = torch.svd_lowrank(operator, q=q, niter=3)
                singular = np.ascontiguousarray(s[:rank].cpu().numpy(), dtype=np.float32)
                vt = np.ascontiguousarray(v[:, :rank].T.cpu().numpy(), dtype=np.float32)
        lam = singular.astype(np.float64)**2 / float(op["s_morozov"])
        if self.intervention == "ridge_only":
            gain = lam / (lam + self.config["mu_res"])
            effective_gamma = 1.0
            a = max(float(self.config["gegenbauer_alpha"]), 1e-4)
            target = lam * ((2*a+1)/(2*(a+1)) - self.config["tau_gegen"]
                            * eval_gegenbauer(3, a, 2*lam-1) / eval_gegenbauer(3, a, 1.0))
            rms = float(np.sqrt(np.mean(gain**2)))
            target_rms = float(np.sqrt(np.mean(target**2)))
            ridge_scale = target_rms / rms if self.matched_gain and rms else 1.0
            gain *= ridge_scale
            self._ridge_match = {"scale": ridge_scale, "rms": float(np.sqrt(np.mean(gain**2))),
                                 "target_rms": target_rms,
                                 "scope": "Own randomized resolvent basis and linear sigma^2/s; not the ARPACK basis used by spectral_only"}
        else:
            gain = self.config["gamma_res"] * (lam / (lam + self.config["mu_res"]) - lam)
            effective_gamma = float(self.config["gamma_res"])
        op.update(vt_res=vt, dg_res=np.ascontiguousarray(gain, dtype=np.float32),
                  r_res=rank, gamma_res=effective_gamma)
        op.pop("vt_res_wout", None)
        self._res_svd = {"executed": True, "backend": self.backend, "device": self.device,
                         "seed": self.seed, "rank": rank, "q": q, "n_iter": 3,
                         "source": "Adapter decomposition; base svds remains fixed seed42"}

    def _propagate(self, history):
        """Return unnormalized first/second signals; no scores or test labels used."""
        op = self.op_data
        a, at = op["R_bar"], op["R_bar_T"]
        inputs = history
        win = self.model.w_in
        if self.intervention == "no_cavity":
            inputs = history.copy()
            inputs.data *= win[inputs.indices]
            win = np.ones(a.shape[1], dtype=np.float32)
        buffers = [np.empty((history.shape[0], a.shape[1]), dtype=np.float32) for _ in range(4)]
        lib.fast_cavity_1hop_and_2hop(history.shape[0], a.shape[0], a.shape[1], self.config["m_keep"],
            inputs.indptr, inputs.indices, inputs.data, win,
            at.indptr, at.indices, at.data, a.indptr, a.indices, a.data,
            op["d_I2"], op["d_U2"], *buffers)
        return (buffers[0], buffers[1]) if self.intervention == "no_cavity" else (buffers[2], buffers[3])

    def _compute_bases(self, history):
        op, model = self.op_data, self.model
        first, second = self._propagate(history)
        if self.intervention == "no_local":
            second.fill(0)
        gains = model.lam_norm
        if self.intervention == "no_spectral":
            gains = np.zeros_like(gains)
        diagonal = np.zeros_like(op["d_I2"]) if self.intervention == "no_cavity" else op["d_I2"]
        count, ni = history.shape
        b2, b3, b4 = [np.empty((count, ni), dtype=np.float32) for _ in range(3)]
        damping = np.empty(count, dtype=np.float32)
        degree = np.ascontiguousarray(np.asarray(history.sum(axis=1)).ravel(), dtype=np.float32)
        s = float(op["s_morozov"])
        lib.fast_cm_gegencf_bases_and_sure(count, ni, len(op["s_svd"]),
            history.indptr, history.indices, history.data, model.w_in, diagonal, op["s_svd"], first, second,
            ctypes.c_float(1/s), ctypes.c_float(1/(s*s)), op["vt_svd"], gains, model.w_out, degree,
            ctypes.c_float(op["mean_rho_fit"]), ctypes.c_float(op["mean_log_du_fit"]),
            ctypes.c_float(model.sure_clip_min), ctypes.c_float(model.sure_clip_max), b2, b3, b4, damping)
        return b2, b3, b4, damping

    def _recalibrate(self, fit):
        calibration = _csr(perturb_edge_dropout(fit[:min(256, fit.shape[0])], 0.2, seed=42))
        b2, b3, b4, _ = self._compute_bases(calibration)
        norm1 = np.linalg.norm(b2.astype(np.float64), axis=1) + 1e-10
        norm2 = np.linalg.norm((b3 + b4).astype(np.float64), axis=1) + 1e-10
        degree = np.asarray(calibration.sum(axis=1)).ravel()
        self.op_data["mean_rho_fit"] = float(np.mean(norm2 / norm1)) + 1e-10
        self.op_data["mean_log_du_fit"] = float(np.mean(np.log1p(np.maximum(degree, 1)))) + 1e-10
        self._anchor_policy = "Recalibrated on first min(256,n_fit) training users with 20% dropout seed42 using intervention signals; frozen during inference"

    def predict_batch(self, csr):
        if self.model is None:
            raise RuntimeError("Call fit before prediction")
        history = _csr(csr)
        if history.shape[1] != self._fit_shape[1]:
            raise ValueError("History item dimension differs from fitting graph")
        if history.shape[0] == 0:
            return np.empty(history.shape, dtype=np.float32)
        if self.intervention == "ridge_only":
            scores = np.zeros(history.shape, dtype=np.float32)
        elif self.intervention == "spectral_only":
            weighted = history.multiply(self.model.w_in).tocsr()
            projected = weighted @ self.op_data["vt_svd"].T
            scores = np.ascontiguousarray((projected * self.model.lam_norm) @ self.op_data["vt_svd"], dtype=np.float32)
            scores *= self.model.w_out
        elif self.intervention in ("full", "no_gauge", "no_adaptive", "no_resolvent"):
            # Native path guarantees original full behavior; custom factors/gains are already installed.
            scores = self.model.predict_batch(history)
            if not np.isfinite(scores).all():
                raise FloatingPointError("Nonfinite model output")
            return scores
        else:
            b2, b3, b4, damping = self._compute_bases(history)
            scores = np.ascontiguousarray(b2 - (self.config["w2_loc"] * damping[:, None]) * b3
                                        - (self.config["w2_spec"] * damping[:, None]) * b4, dtype=np.float32)
        if self.intervention != "spectral_only":
            apply_woodbury_resolvent_inplace(history, self.model.w_in, self.op_data, scores, self.model.w_out)
        if not np.isfinite(scores).all():
            raise FloatingPointError("Unclipped intervention generated nonfinite scores")
        return scores

    def score(self, csr):
        return self.predict_batch(csr)

    def metadata(self):
        c = self.config
        inactive = {}
        if c["gamma_res"] == 0 or c["r_res"] <= 0:
            inactive["resolvent"] = "Configured gamma_res=0 or r_res<=0"
        if c["sure_clip_min"] == c["sure_clip_max"]:
            inactive["adaptive_variation"] = "Clipping interval is a single constant"
        if c["w2_loc"] == 0:
            inactive["local_score_weight"] = "Configured w2_loc=0; it may still enter alpha in the original model"
        if c["w2_spec"] == 0:
            inactive["spectral_score_weight"] = "Configured w2_spec=0; it may still enter alpha in the original model"
        if c["eta_in"] == c["eta_out"] == 0:
            inactive["gauge"] = "Both gauge exponents are zero"
        intervention_active = not (
            (self.intervention == "no_resolvent" and "resolvent" in inactive)
            or (self.intervention == "no_adaptive" and c["sure_clip_min"] == c["sure_clip_max"] == 1)
            or (self.intervention == "no_gauge" and "gauge" in inactive))
        result = {"adapter": "PaperModel", "configuration": dict(c), "intervention": self.intervention,
                  "definition": INTERVENTIONS[self.intervention], "intervention_active": intervention_active,
                  "inactive_components": inactive, "anchor_policy": self._anchor_policy,
                  "seed": self.seed, "base_svds_seed": 42, "calibration_dropout_seed": 42,
                  "seed_scope": "Only randomized resolvent SVD varies; not an independent full-model stochastic refit",
                  "resolvent_svd": dict(self._res_svd), "requested_backend": self.backend,
                  "requested_device": self.device, "score_backend": "Native C/OpenMP and NumPy reconstruction",
                  "filter_family": self.filter_family, "filter_degree": 1 if self.filter_family == "linear" else 4,
                  "degree_note": "Linear is a degree1 control; other families use lambda times a normalized cubic with common passband",
                  "matched_gain": self.matched_gain, "gain_scale": self._gain_scale,
                  "gain_matching": "Training retained spectral modes RMS, target Gegenbauer on the same lambda values",
                  "ablation_estimand": "Total effect including recalibrated alpha dependency" if self.intervention in ("no_local", "no_spectral", "no_cavity", "no_gauge") else "As explicitly defined; no efficacy inferred",
                  "global_control_basis": "ridge_only uses randomized r_res basis; spectral_only uses fixed-seed ARPACK svd_rank basis; equal rank does not imply identical basis",
                  "claim_scope": "Intervention definitions and measured results; no automatic efficacy or novelty claim"}
        if self.model is not None:
            result.update(fit_shape=self._fit_shape, fit_nnz=self._fit_nnz, fit_seconds=self.fit_seconds,
                          s_morozov=float(self.op_data["s_morozov"]), original_s_morozov=self._original_s,
                          delta_morozov=float(self.op_data["delta_morozov"]), original_delta_morozov=self._original_delta,
                          spectral_argument_min=float(self._spectral_argument.min()),
                          spectral_argument_max=float(self._spectral_argument.max()),
                          spectral_clipping=self.intervention not in ("unit_radius", "raw_spectrum"),
                          spectral_mapping="linear sigma^2/s, no shrinkage" if self.intervention in ("unit_radius", "raw_spectrum")
                                           else "sigma^4/[sigma1^2*(sigma^2+delta)] with inherited [0,1] clipping",
                          gains_rms=float(np.sqrt(np.mean(self.model.lam_norm.astype(np.float64)**2))),
                          matched_target_rms=self._target_rms,
                          training_anchors={key: float(self.op_data[key]) for key in ("mean_rho_fit", "mean_log_du_fit")})
            if self.intervention == "ridge_only":
                result["ridge_gain_matching"] = dict(self._ridge_match)
        return result
