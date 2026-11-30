"""Explicit coefficient calibration around the unchanged complete CM components.

The support determines a local direction. ``norm`` scales that direction to
the query's B2 norm, without adding an epsilon to nonzero norms. Coefficients
must be selected by a separate validation protocol; this module never tunes.
The main score uses unit damping. Original query damping is an explicit
sensitivity control, and ``original_score`` retains the historical score.
No localization certificate from the original study is inherited here.
"""
from __future__ import annotations

import numbers
import numpy as np

from experiments.original_mechanism import OriginalMechanism


class CalibrationAdapter:
    POLICIES = {
        'topm_nb': ('topm', 'nb'),
        'degree_nb': ('degree', 'nb'),
        'random_nb': ('random', 'nb'),
        'full_nb': ('full', 'nb'),
        'topm_ordinary': ('topm', 'ordinary'),
    }
    MODES = ('raw', 'norm')
    DAMPING = ('unit', 'original')

    def __init__(self, config):
        self.mechanism = OriginalMechanism(config)
        self.config = self.mechanism.config
        self._generation = None

    @property
    def model(self):
        return self.mechanism.model

    @property
    def op_data(self):
        return self.mechanism.op_data

    def fit(self, fit, shared_model=None):
        self.mechanism.fit(fit, shared_model=shared_model)
        self._generation = object()
        self.fit_shape = self.mechanism.fit_shape
        self.fit_nnz = self.mechanism.fit_nnz
        return self

    def prepare_batch(self, history, user_ids=None):
        parts = self.mechanism.prepare_batch(history, user_ids=user_ids)
        parts['_calibration_owner'] = self
        parts['_calibration_generation'] = self._generation
        parts['_calibration_policy_cache'] = {}
        parts['_calibration_raw_cache'] = {}
        parts['_calibration_b2_norm'] = np.linalg.norm(parts['b2'].astype(np.float64), axis=1)
        return parts

    def _check_batch(self, parts):
        if (not isinstance(parts, dict) or parts.get('_calibration_owner') is not self
                or parts.get('_calibration_generation') is not self._generation
                or parts.get('owner') is not self.mechanism):
            raise ValueError('Batch components belong to another adapter or an earlier fit')

    def prepare_policy(self, parts, policy, mode='raw', m_keep=256, random_seed=20261128):
        """Return cached B2/B4, original alpha/residual and a chosen local signal.

        Arrays are borrowed batch components and must not be mutated by callers.
        ``raw`` retains output-weighted, Morozov-normalized B3. ``norm`` returns
        ||B2||_2 * B3 / ||B3||_2, with exactly zero output for a zero B3. Norms
        and scaling are computed in FP64 and the returned signal is FP32.
        Original alpha is retained for optional sensitivity scoring only.
        """
        self._check_batch(parts)
        if policy not in self.POLICIES:
            raise ValueError('Unknown calibration policy: ' + str(policy))
        if mode not in self.MODES:
            raise ValueError('mode must be raw or norm')
        support, kernel = self.POLICIES[policy]
        key = self.mechanism._key(parts, support, m_keep, random_seed)
        raw_key = (*key, kernel)
        cache_key = (*raw_key, mode)
        cache = parts['_calibration_policy_cache']
        if cache_key in cache:
            return cache[cache_key]

        raw_cache = parts['_calibration_raw_cache']
        if raw_key not in raw_cache:
            native = (support == 'topm' and kernel == 'nb'
                      and key[1] == min(self.config['m_keep'], self.fit_shape[1]))
            if native:
                raw = parts['b3']
            else:
                raw_local = self.mechanism.local_signal(parts, support, kernel, m_keep, random_seed)
                s = float(self.op_data['s_morozov'])
                # Match the native C kernel's ordered FP32 operations exactly:
                # float v3 = (x2c[i] * inv_s_mor_sq) * w_out[i].
                raw = np.ascontiguousarray(
                    (raw_local * np.float32(1 / (s * s))) * self.model.w_out,
                    dtype=np.float32)
            if not np.isfinite(raw).all():
                raise FloatingPointError('Nonfinite local calibration basis')
            raw_cache[raw_key] = raw
        raw = raw_cache[raw_key]
        raw_norm = np.linalg.norm(raw.astype(np.float64), axis=1)
        target_norm = parts['_calibration_b2_norm']
        positive = raw_norm > 0
        scale = np.ones(raw.shape[0], dtype=np.float64)
        local = raw
        if mode == 'norm':
            # Do not bias small nonzero directions with an additive epsilon.
            scale = np.divide(target_norm, raw_norm, out=np.zeros_like(raw_norm), where=positive)
            local = np.ascontiguousarray(raw.astype(np.float64) * scale[:, None], dtype=np.float32)
        if not np.isfinite(local).all():
            raise FloatingPointError('Nonfinite normalized local calibration basis')
        mask = self.mechanism.support_mask(parts, support, m_keep, random_seed)
        diagnostics = {
            'policy': policy, 'support': support, 'kernel': kernel, 'mode': mode,
            'm_keep': key[1], 'random_seed': int(random_seed),
            'b2_norm': target_norm, 'raw_local_norm': raw_norm,
            'local_norm': np.linalg.norm(local.astype(np.float64), axis=1),
            'normalization_scale': scale, 'zero_local': ~positive,
            'zero_local_with_nonzero_b2': ~positive & (target_norm > 0),
            'support_counts': np.diff(mask.indptr),
            'support_edge_work': np.asarray(mask @ self.mechanism._item_nnz).ravel().astype(np.int64),
            'anchor_policy': 'Original training anchors fixed; no refit',
            'default_damping': 'unit',
            'alpha_scope': 'Original TopM query multiplier, used only with explicit original damping',
        }
        prepared = {'_calibration_owner': self, '_calibration_generation': self._generation,
                    'local': local, 'b2': parts['b2'], 'b4': parts['b4'],
                    'alpha': parts['alpha'], 'residual': parts['residual'],
                    'diagnostics': diagnostics}
        cache[cache_key] = prepared
        return prepared

    @staticmethod
    def _coefficient(value, name):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise ValueError(name + ' must be a finite nonnegative real scalar')
        try:
            result = float(value)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(name + ' must be a finite nonnegative real scalar') from error
        if not np.isfinite(result) or result < 0:
            raise ValueError(name + ' must be a finite nonnegative real scalar')
        return result

    def score_policy(self, prepared, beta, gamma, damping='unit'):
        """B2 - a*(beta*local + gamma*B4) + residual, without parameter selection.

        Main calibration uses a=1. ``original`` explicitly restores the old
        TopM-dependent multiplier. Ordered FP32 subtractions preserve historical
        arithmetic when raw TopM and original coefficients/damping are supplied.
        """
        if (not isinstance(prepared, dict) or prepared.get('_calibration_owner') is not self
                or prepared.get('_calibration_generation') is not self._generation):
            raise ValueError('Prepared policy belongs to another adapter or an earlier fit')
        beta, gamma = self._coefficient(beta, 'beta'), self._coefficient(gamma, 'gamma')
        if damping not in self.DAMPING:
            raise ValueError('damping must be unit or original')
        local, b2, b4, residual = (prepared[k] for k in ('local', 'b2', 'b4', 'residual'))
        if (b2.ndim != 2 or any(v.shape != b2.shape for v in (local, b4, residual))
                or prepared['alpha'].shape != (b2.shape[0],)):
            raise ValueError('Prepared calibration components have inconsistent shapes')
        a = prepared['alpha'][:, None] if damping == 'original' else np.ones((b2.shape[0], 1), dtype=np.float32)
        with np.errstate(over='ignore', invalid='ignore'):
            scores = np.ascontiguousarray(b2 - (beta * a) * local - (gamma * a) * b4,
                                          dtype=np.float32)
            scores += residual
        if not np.isfinite(scores).all():
            raise FloatingPointError('Nonfinite calibrated score')
        return scores

    def original_score(self, parts):
        """Historical complete score, independently of calibration choices."""
        self._check_batch(parts)
        return self.mechanism.score_parts(parts, damping='frozen')

    def metadata(self):
        return {
            'adapter': 'CalibrationAdapter', 'base_model': self.mechanism.metadata(),
            'policies': list(self.POLICIES), 'modes': list(self.MODES),
            'normalization': 'local = ||B2||_2 B3 / ||B3||_2; zero B3 maps to zero',
            'score': 'B2 - a*(beta*local + gamma*B4) + original residual',
            'default_damping': 'unit', 'sensitivity_damping': 'original',
            'coefficient_selection': 'External validation protocol only; no automatic tuning',
            'inherited_localization_certificate': False,
        }
