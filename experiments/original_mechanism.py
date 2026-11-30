"""Same-fitted-model interventions on the historical CM middle-item support.

The default score retains the native recurrence and original arithmetic. Other
supports use factored graph products, not a dense item Gram. Query damping may
be frozen or recomputed; training calibration anchors ALWAYS remain fixed.
Neither policy is a refit of the complete counterfactual training pipeline.
"""
from __future__ import annotations

import ctypes
import inspect
import time
import numpy as np
import scipy.sparse as sp

from models.proposed_model import CMGegenCF
from models.mathematical_modules import lib, apply_woodbury_resolvent_inplace
from models.structural_correction import positive_top_m


def _csr(value):
    matrix = sp.csr_matrix(value, dtype=np.float32).copy()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    matrix.indptr = np.ascontiguousarray(matrix.indptr, dtype=np.int32)
    matrix.indices = np.ascontiguousarray(matrix.indices, dtype=np.int32)
    matrix.data = np.ascontiguousarray(matrix.data, dtype=np.float32)
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError('Interactions must be finite and nonnegative')
    return matrix


def _dense(value):
    return value.toarray() if sp.issparse(value) else np.asarray(value)


class OriginalMechanism:
    SUPPORTS = ('topm', 'full', 'degree', 'random')
    KERNELS = ('nb', 'ordinary')

    def __init__(self, config):
        defaults = {k: v.default for k, v in inspect.signature(CMGegenCF).parameters.items()}
        supplied = dict(config)
        supplied.pop('batch_size', None)
        if set(supplied) - set(defaults):
            raise ValueError('Unknown CM parameters: ' + str(sorted(set(supplied) - set(defaults))))
        self.config = {**defaults, **supplied}
        self._budget(self.config['m_keep'])
        if self.config['sure_clip_min'] > self.config['sure_clip_max']:
            raise ValueError('Invalid damping clipping interval')
        self.model = None

    @staticmethod
    def _budget(value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError('m_keep must be a positive integer')
        return int(value)

    @property
    def op_data(self):
        return None if self.model is None else self.model.op_data

    def fit(self, fit, shared_model=None):
        begin = time.perf_counter()
        matrix = _csr(fit)
        if min(matrix.shape) < 4 or matrix.nnz == 0:
            raise ValueError('Use a nonempty fitting graph with at least four users/items')
        if shared_model is None:
            self.model = CMGegenCF(**self.config).fit(matrix)
        else:
            if shared_model.op_data is None:
                raise ValueError('Shared model must be fitted')
            for key, value in self.config.items():
                if getattr(shared_model, key) != value:
                    raise ValueError('Shared model configuration differs: ' + key)
            ud = np.asarray(matrix.sum(axis=1)).ravel()
            di = np.asarray(matrix.sum(axis=0)).ravel()
            ud, di = np.where(ud == 0, 1e-12, ud), np.where(di == 0, 1e-12, di)
            expected = (sp.diags(ud ** -self.config['alpha']) @ matrix @
                        sp.diags(di ** (self.config['alpha'] - 1))).astype(np.float32).tocsr()
            expected.sort_indices()
            if self.config['power'] != 1:
                expected.data **= self.config['power']
            actual = shared_model.op_data['R_bar']
            if (actual.shape != expected.shape or not np.array_equal(actual.indptr, expected.indptr)
                    or not np.array_equal(actual.indices, expected.indices)
                    or not np.allclose(actual.data, expected.data, rtol=1e-6, atol=0)):
                raise ValueError('Shared model was fitted on another graph')
            self.model = shared_model
        self.fit_shape = matrix.shape
        self.fit_nnz = int(matrix.nnz)
        self.item_degree = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
        self._a = self.op_data['R_bar'].astype(np.float64)
        self._a2 = self._a.copy()
        self._a2.data **= 2
        self._a3 = self._a.copy()
        self._a3.data **= 3
        self._di = np.asarray(self._a2.sum(axis=0)).ravel()
        self._di4 = np.asarray(self._a2.power(2).sum(axis=0)).ravel()
        self._item_nnz = np.diff(self.op_data['R_bar_T'].indptr).astype(np.int64)
        self.fit_seconds = time.perf_counter() - begin
        return self

    def _bases(self, history, first, local, spectral_enabled=True):
        op, model = self.op_data, self.model
        count, ni = history.shape
        b2, b3, b4 = [np.empty((count, ni), dtype=np.float32) for _ in range(3)]
        alpha = np.empty(count, dtype=np.float32)
        if count:
            degree = np.ascontiguousarray(np.asarray(history.sum(axis=1)).ravel(), dtype=np.float32)
            s = float(op['s_morozov'])
            gains = model.lam_norm if spectral_enabled else np.zeros_like(model.lam_norm)
            lib.fast_cm_gegencf_bases_and_sure(count, ni, len(op['s_svd']),
                history.indptr, history.indices, history.data, model.w_in, op['d_I2'], op['s_svd'],
                first, local, ctypes.c_float(1 / s), ctypes.c_float(1 / (s * s)), op['vt_svd'],
                gains, model.w_out, degree, ctypes.c_float(op['mean_rho_fit']),
                ctypes.c_float(op['mean_log_du_fit']), ctypes.c_float(model.sure_clip_min),
                ctypes.c_float(model.sure_clip_max), b2, b3, b4, alpha)
        return b2, b3, b4, alpha

    def prepare_batch(self, history, user_ids=None):
        if self.model is None:
            raise RuntimeError('Call fit before scoring')
        history = _csr(history)
        if history.shape[1] != self.fit_shape[1]:
            raise ValueError('Query item dimension differs from the fitting graph')
        if user_ids is not None:
            user_ids = np.asarray(user_ids)
            if (user_ids.ndim != 1 or len(user_ids) != history.shape[0]
                    or user_ids.dtype.kind not in 'iu' or np.any(user_ids < 0)):
                raise ValueError('user_ids must be a nonnegative integer vector matching query rows')
            user_ids = user_ids.copy()
        op = self.op_data
        a, at = op['R_bar'], op['R_bar_T']
        count, ni = history.shape
        raw1, raw2, first, local = [np.empty((count, ni), dtype=np.float32) for _ in range(4)]
        if count:
            lib.fast_cavity_1hop_and_2hop(count, a.shape[0], ni, self.config['m_keep'],
                history.indptr, history.indices, history.data, self.model.w_in,
                at.indptr, at.indices, at.data, a.indptr, a.indices, a.data,
                op['d_I2'], op['d_U2'], raw1, raw2, first, local)
        del raw1, raw2
        b2, b3, b4, alpha = self._bases(history, first, local)
        residual = np.zeros(history.shape, dtype=np.float32)
        if count:
            apply_woodbury_resolvent_inplace(history, self.model.w_in, op, residual, self.model.w_out)
        x = history.astype(np.float64).multiply(self.model.w_in).tocsr()
        return {'owner': self, 'history': history, 'user_ids': user_ids, 'first': first,
                'native_local': local, 'b2': b2, 'b3': b3, 'b4': b4, 'alpha': alpha,
                'residual': residual, 'x': x, 'y': _dense(x @ self._a.T),
                'raw_cavity': first, 'raw_nb': local, 'Xweighted': x,
                '_support_cache': {}, '_local_cache': {}, '_basis_cache': {}}

    def _key(self, parts, support, m_keep, random_seed):
        if parts.get('owner') is not self:
            raise ValueError('Batch components belong to another fitted adapter')
        if support not in self.SUPPORTS:
            raise ValueError('Unknown support policy: ' + str(support))
        m = self._budget(self.config['m_keep'] if m_keep is None else m_keep)
        if (isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, (int, np.integer))
                or random_seed < 0):
            raise ValueError('random_seed must be a nonnegative integer')
        return support, min(m, self.fit_shape[1]), int(random_seed) if support == 'random' else 0

    def support_mask(self, parts, support='topm', m_keep=None, random_seed=20261124):
        """Binary CSR middle-item support, always restricted to positive cavity scores.

        Degree chooses the largest fitting-item degrees within this positive pool.
        It is therefore a static priority, not a globally identical item set.
        Random selection is keyed by explicit original user ID, never batch row.
        """
        key = self._key(parts, support, m_keep, random_seed)
        if key in parts['_support_cache']:
            return parts['_support_cache'][key]
        _, m, seed = key
        if support == 'random' and parts['user_ids'] is None:
            raise ValueError('Random support requires stable explicit user_ids')
        indices, indptr = [], [0]
        for row_id, row in enumerate(parts['first']):
            positive = np.flatnonzero(row > 0)
            if support == 'full' or len(positive) <= m:
                chosen = positive
            elif support == 'topm':
                chosen = positive_top_m(row, m)
            elif support == 'degree':
                order = np.lexsort((positive, -self.item_degree[positive]))
                chosen = np.sort(positive[order[:m]])
            else:
                rng = np.random.default_rng(np.random.SeedSequence([seed, int(parts['user_ids'][row_id])]))
                chosen = np.sort(rng.choice(positive, m, replace=False))
            indices.extend(chosen.tolist())
            indptr.append(len(indices))
        mask = sp.csr_matrix((np.ones(len(indices), dtype=np.float64), np.asarray(indices, dtype=np.int32),
                              np.asarray(indptr, dtype=np.int32)), shape=parts['first'].shape)
        parts['_support_cache'][key] = mask
        return mask

    def local_signal(self, parts, support='topm', kernel='nb', m_keep=None, random_seed=20261124):
        """Unnormalized selected four-edge signal (FP32 result, FP64 factored controls).

        With binary middle-item mask q and x=Win*h, y=A*x:
        z=A(q*c)-y*(A^2*q)+A^3*(q*x),
        L=A.T*z-q*(diag(A.T*A)*c-(A^3).T*y+diag((A^2).T*A^2)*x).
        Powers on A are entrywise. This is the exact NB path identity in real
        arithmetic; it does not form P=A.T*A and does not use native all-M loops.
        """
        key = self._key(parts, support, m_keep, random_seed)
        if kernel not in self.KERNELS:
            raise ValueError('Unknown local kernel: ' + str(kernel))
        cache_key = (*key, kernel)
        if support == 'topm' and kernel == 'nb' and key[1] == min(self.config['m_keep'], self.fit_shape[1]):
            return parts['native_local']
        if cache_key in parts['_local_cache']:
            return parts['_local_cache'][cache_key]
        q = self.support_mask(parts, support, m_keep, random_seed)
        c, x, y = parts['first'].astype(np.float64), parts['x'], parts['y']
        qc = q.multiply(c).tocsr()
        if kernel == 'ordinary':
            local = _dense((qc @ self._a.T) @ self._a) - _dense(qc.multiply(self._di))
        else:
            z = _dense(qc @ self._a.T) - y * _dense(q @ self._a2.T) + _dense(q.multiply(x) @ self._a3.T)
            diag_return = _dense(q.multiply(c * self._di - y @ self._a3 + _dense(x.multiply(self._di4))))
            local = z @ self._a - diag_return
        local = np.ascontiguousarray(local, dtype=np.float32)
        if not np.isfinite(local).all():
            raise FloatingPointError('Factored local control produced nonfinite values')
        parts['_local_cache'][cache_key] = local
        return local

    def score_parts(self, parts, support='topm', kernel='nb', m_keep=None, damping='recompute',
                    local_enabled=True, spectral_enabled=True, random_seed=20261124,
                    return_diagnostics=False, return_details=False, norm_match_original=False):
        """Reuse fitted spectral/residual factors; change support and explicit branches.

        frozen: preserve the original query alpha (direct score intervention).
        recompute: update query alpha using changed B3/B4, with original fitting
        anchors. This is a conditional inference effect, NOT a training refit.
        """
        key = self._key(parts, support, m_keep, random_seed)
        if damping not in ('frozen', 'recompute'):
            raise ValueError('damping must be frozen or recompute')
        if norm_match_original and damping != 'frozen':
            raise ValueError('Norm matching is scoped to frozen original query damping')
        if kernel not in self.KERNELS:
            raise ValueError('Unknown local kernel')
        native = (support == 'topm' and kernel == 'nb'
                  and key[1] == min(self.config['m_keep'], self.fit_shape[1])
                  and local_enabled and spectral_enabled)
        if native:
            b2, b3, b4, alpha_new = (parts[k] for k in ('b2', 'b3', 'b4', 'alpha'))
        else:
            basis_key = (*key, kernel, bool(local_enabled), bool(spectral_enabled))
            if basis_key not in parts['_basis_cache']:
                local = (self.local_signal(parts, support, kernel, m_keep, random_seed)
                         if local_enabled else np.zeros_like(parts['native_local']))
                parts['_basis_cache'][basis_key] = self._bases(parts['history'], parts['first'], local, spectral_enabled)
            b2, b3, b4, alpha_new = parts['_basis_cache'][basis_key]
        alpha = parts['alpha'] if damping == 'frozen' else alpha_new
        norm_scale = np.ones(len(alpha), dtype=np.float64)
        norm_failed = np.zeros(len(alpha), dtype=bool)
        if norm_match_original:
            original_norm = np.linalg.norm(parts['b3'].astype(np.float64), axis=1)
            alternate_norm = np.linalg.norm(b3.astype(np.float64), axis=1)
            positive = alternate_norm > 0
            norm_scale[positive] = original_norm[positive] / alternate_norm[positive]
            norm_failed = ~positive & (original_norm > 0)
            # A zero alternate remains zero, never replaced with original B3.
            # FP64 multiplication avoids overflow in a very large scale alone.
            b3 = np.ascontiguousarray(b3.astype(np.float64) * norm_scale[:, None], dtype=np.float32)
        a = alpha[:, None]
        scores = np.ascontiguousarray(b2 - (self.config['w2_loc'] * a) * b3
                                     - (self.config['w2_spec'] * a) * b4, dtype=np.float32)
        scores += parts['residual']
        if not np.isfinite(scores).all():
            raise FloatingPointError('Nonfinite mechanism scores')
        if not return_diagnostics and not return_details:
            return scores
        mask = self.support_mask(parts, support, m_keep, random_seed)
        details = {'alpha': alpha.copy(), 'original_alpha': parts['alpha'].copy(),
            'support_counts': np.diff(mask.indptr), 'support_policy': support, 'kernel': kernel,
            'support_edge_work': np.asarray(mask @ self._item_nnz).ravel().astype(np.int64),
            'local_norm': np.linalg.norm(b3.astype(np.float64), axis=1),
            'spectral_norm': np.linalg.norm(b4.astype(np.float64), axis=1),
            'norm_match_original': bool(norm_match_original), 'norm_match_scale': norm_scale,
            'norm_match_failed': norm_failed,
            'query_damping_policy': damping, 'local_enabled': bool(local_enabled),
            'spectral_enabled': bool(spectral_enabled), 'anchor_policy': 'Original fit anchors frozen; no refit'}
        if return_details:
            return {'scores': scores, **details}
        return scores, details

    def predict_batch(self, history):
        return self.score_parts(self.prepare_batch(history))

    def metadata(self):
        return {'adapter': 'OriginalMechanism', 'config': dict(self.config),
            'fit_shape': list(self.fit_shape), 'fit_nnz': self.fit_nnz,
            'default_score': 'Original native CM, including original damping and resolvent',
            'factorized_controls': 'FP64 A/A^2/A^3 products, no dense item Gram; results cast FP32',
            'support_pool': 'Strictly positive original first-cavity scores',
            'degree_priority': 'Fitting item degree, smaller item ID breaks ties',
            'random_support': 'SeedSequence([random_seed, original_user_id]); explicit IDs required',
            'damping_scope': 'Frozen original query alpha or recomputed query alpha with original training anchors',
            'training_anchors': {k: float(self.op_data[k]) for k in ('mean_rho_fit', 'mean_log_du_fit')},
            'resolvent_retained': bool(self.config['gamma_res'] != 0 and self.config['r_res'] > 0),
            'fit_seconds': self.fit_seconds}
