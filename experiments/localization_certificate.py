"""A posteriori diagnostics for the original nonnegative NB4 localization.

No original scoring code or fitted state is modified. The bounds are real-
arithmetic statements evaluated in FP64 here, NOT outward-rounded machine
certificates. Ranking flags are sufficient conditional on supplied intervals
being valid. Check native FP32 discrepancies separately before reporting them.

For x>=0, c=(A.T A-D)x, and omitted-middle-item indicator q, exact NB4 tail is
 A.T [A(q*c)-y*(A**2 q)+A**3(q*x)]
 -q*[D*c-(A**3).T y+diag((A**2).T A**2)*x].
Here ** denotes elementwise powers, y=A*x, and D=diag(A.T A).
It is nonnegative and bounded by (A.T A-D)(q*c), hence also by
max(q*c)*(A.T A-D)1. These statements do not invoke omitted eigenvalues.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _rows(value, n_items=None, nonnegative=False):
    values = value.toarray() if sp.issparse(value) else np.asarray(value)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or (n_items is not None and values.shape[1] != n_items):
        raise ValueError('Expected user-by-item rows in the fixed item space')
    if not np.isfinite(values).all() or (nonnegative and np.any(values < 0)):
        raise ValueError('Values must be finite' + (' and nonnegative' if nonnegative else ''))
    return values


def _per_user(value, count, name):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 0:
        a = np.full(count, a.item(), dtype=np.float64)
    if a.shape != (count,) or not np.isfinite(a).all():
        raise ValueError(name + ' must be finite scalar or per-user vector')
    return a


class LocalizationCertificate:
    """Exact sparse oracle and cheap row-sum bound for a fixed nonnegative A.

    prepare(x) expects already input-degree-weighted queries. analyze() expects
    a boolean middle-item support with the same shape as the prepared queries.
    Use batches: dense arrays have shape batch-by-items, never items-by-items.
    """
    def __init__(self, operator):
        a = sp.csr_matrix(operator, dtype=np.float64).copy()
        a.sum_duplicates()
        a.eliminate_zeros()
        a.sort_indices()
        if not np.isfinite(a.data).all() or np.any(a.data < 0):
            raise ValueError('The operator must be finite and nonnegative')
        if not a.shape[1]:
            raise ValueError('The item dimension must be nonempty')
        self.a, self.at = a, a.T.tocsr()
        self.a2, self.a3 = a.power(2), a.power(3)
        self.di = np.asarray(self.a2.sum(axis=0)).ravel()
        self.di4 = np.asarray(a.power(4).sum(axis=0)).ravel()
        self.row_sum_offdiag = np.maximum(np.asarray(self.at @ np.asarray(a.sum(axis=1)).ravel()) - self.di, 0.)

    def prepare(self, x):
        x = _rows(x, self.a.shape[1], nonnegative=True).copy()
        y = np.asarray(self.a @ x.T).T
        cavity_raw = np.asarray(self.at @ y.T).T - self.di * x
        # The mathematical cavity is nonnegative. Record cancellation before
        # removing tiny negative FP64 values; this is not interval arithmetic.
        cavity = np.maximum(cavity_raw, 0.)
        last_return = self.di * cavity - np.asarray(self.a3.T @ y.T).T + self.di4 * x
        prepared = {'x': x, 'y': y, 'cavity': cavity, 'last_return': last_return,
                    'cavity_negative_roundoff': float(max(0., -cavity_raw.min(initial=0.))),
                    'owner': self}
        prepared['full_nb'] = self._selected(prepared, np.ones(x.shape, dtype=bool))
        return prepared

    def _selected(self, prepared, support):
        t = support.astype(np.float64)
        z = (np.asarray(self.a @ (t * prepared['cavity']).T).T
             - prepared['y'] * np.asarray(self.a2 @ t.T).T
             + np.asarray(self.a3 @ (t * prepared['x']).T).T)
        return np.asarray(self.at @ z.T).T - t * prepared['last_return']

    def cheap_bound(self, cavity, support, *, cavity_source='caller_supplied_unverified'):
        """O(batch*items) threshold bound after the fit-side row-sum cache.

        No graph multiplication, NB oracle, or spectral decomposition is called.
        The theorem assumes cavity=(P-D)x exactly. Using native FP32 cavity or
        a reconstructed B2 does NOT silently bound its numerical input error.
        cavity_source documents provenance, not a claim of rigorous rounding.
        """
        cavity = _rows(cavity, len(self.di), nonnegative=True)
        support = np.asarray(support)
        if support.ndim == 1:
            support = support[None, :]
        if support.dtype != np.bool_ or support.shape != cavity.shape:
            raise ValueError('Support must be boolean and match the supplied cavity')
        if not isinstance(cavity_source, str) or not cavity_source:
            raise ValueError('Record a nonempty cavity provenance string')
        omitted_signal = cavity * ~support
        theta = omitted_signal.max(axis=1, initial=0.)
        return {'threshold': theta, 'omitted_cavity_mass': omitted_signal.sum(axis=1),
                'threshold_bound': theta[:, None] * self.row_sum_offdiag,
                'support_size': support.sum(axis=1), 'real_arithmetic_only': True,
                'input_cavity_provenance': cavity_source,
                'input_roundoff_included': False,
                'bound_scope': 'Localization tail for exact first-cavity input; not a machine certificate'}

    def analyze(self, prepared, support, *, exact=True, propagated=True):
        if prepared.get('owner') is not self:
            raise ValueError('Prepared queries belong to another operator')
        support = np.asarray(support)
        if support.ndim == 1:
            support = support[None, :]
        if support.dtype != np.bool_ or support.shape != prepared['x'].shape:
            raise ValueError('Support must be a boolean array matching query shape')
        omitted = ~support
        tail_signal = prepared['cavity'] * omitted
        result = self.cheap_bound(prepared['cavity'], support,
                                 cavity_source='FP64 sparse recomputation, not outward rounded')
        result['local_nb'] = self._selected(prepared, support)
        if propagated:
            raw = np.asarray(self.at @ (self.a @ tail_signal.T)).T - self.di * tail_signal
            result['propagated_bound'] = np.maximum(raw, 0.)
        if exact:
            result['exact_tail'] = self._selected(prepared, omitted)
            result['full_nb'] = prepared['full_nb']
            result['partition_roundoff'] = float(np.max(np.abs(
                result['local_nb'] + result['exact_tail'] - prepared['full_nb']), initial=0.))
        return result


def score_intervals(score_truncated, b2, b3, b4, alpha_truncated, tail_bound,
                    *, w_local, w_spectral, degrees=None, mean_rho=None,
                    mean_log_degree=None, clip_min=None, clip_max=None,
                    mean_rho_full=None, damping='recompute', epsilon=1e-10):
    """Enclose the full-support score with fixed graph/spectrum/residual.

    tail_bound must already include output-degree weights and division by s^2:
    it bounds B3_full-B3_selected coordinatewise. All B's use these same output
    coordinates. For damping='frozen', alpha stays equal to alpha_truncated.
    For 'recompute', only the query damping changes with B3; fitted anchors stay
    fixed unless mean_rho_full explicitly supplies a scalar or (lower,upper)
    anchor interval. This is not an automatic bound on refitting a new model.
    The native damping norm is ||B3+B4||, without local/spectral score weights.
    """
    score = _rows(score_truncated)
    count, items = score.shape
    bases = [_rows(v, items) for v in (b2, b3, b4)]
    upper_tail = _rows(tail_bound, items, nonnegative=True)
    if any(v.shape != score.shape for v in bases + [upper_tail]):
        raise ValueError('All score and basis arrays must have the same shape')
    b2, b3, b4 = bases
    alpha = _per_user(alpha_truncated, count, 'alpha_truncated')
    if not np.isfinite([w_local, w_spectral, epsilon]).all() or min(w_local, w_spectral) < 0 or epsilon <= 0:
        raise ValueError('Correction weights must be nonnegative and epsilon positive')
    if np.any(alpha < 0):
        raise ValueError('Damping must be nonnegative')
    if damping == 'frozen':
        a_low, a_high = alpha.copy(), alpha.copy()
    elif damping == 'recompute':
        values = [mean_rho, mean_log_degree, clip_min, clip_max]
        if any(v is None for v in values) or not np.isfinite(values).all():
            raise ValueError('Recomputed damping requires finite fit anchors and clips')
        if min(mean_rho, mean_log_degree) <= 0 or not 0 <= clip_min <= clip_max:
            raise ValueError('Fit anchors must be positive and damping clips ordered/nonnegative')
        degree = _per_user(degrees, count, 'degrees')
        if np.any(degree < 0):
            raise ValueError('Degrees must be nonnegative')
        anchor = mean_rho if mean_rho_full is None else mean_rho_full
        anchor = np.asarray(anchor, dtype=np.float64)
        if anchor.ndim == 0:
            anchor_low = anchor_high = float(anchor)
        elif anchor.shape == (2,):
            anchor_low, anchor_high = anchor
        else:
            raise ValueError('Full anchor must be a positive scalar or lower/upper pair')
        if not np.isfinite([anchor_low, anchor_high]).all() or not 0 < anchor_low <= anchor_high:
            raise ValueError('Invalid full-anchor interval')
        denominator = np.linalg.norm(b2, axis=1) + epsilon
        norm = np.linalg.norm(b3 + b4, axis=1)
        radius = np.linalg.norm(upper_tail, axis=1)
        norm_low = np.maximum(norm - radius, 0.) + epsilon
        norm_high = norm + radius + epsilon
        factor = np.power(np.log1p(np.maximum(degree, 1.)) / mean_log_degree, .15)
        a_low = np.clip(factor * np.sqrt(norm_low / denominator / anchor_high), clip_min, clip_max)
        a_high = np.clip(factor * np.sqrt(norm_high / denominator / anchor_low), clip_min, clip_max)
    else:
        raise ValueError("damping must be 'frozen' or 'recompute'")
    correction = w_local * b3 + w_spectral * b4
    # With nonnegative alpha and tail, minima use delta=upper_tail and maxima
    # delta=0. The remaining affine function takes extrema at alpha endpoints.
    lower_delta = np.minimum((alpha - a_low)[:, None] * correction - a_low[:, None] * w_local * upper_tail,
                             (alpha - a_high)[:, None] * correction - a_high[:, None] * w_local * upper_tail)
    upper_delta = np.maximum((alpha - a_low)[:, None] * correction,
                             (alpha - a_high)[:, None] * correction)
    return {'lower': score + lower_delta, 'upper': score + upper_delta,
            'alpha_lower': a_low, 'alpha_upper': a_high,
            'real_arithmetic_only': True, 'damping_policy': damping,
            'fitted_anchor_policy': 'fixed' if mean_rho_full is None else 'explicit_full_anchor_or_interval'}


def certify_topk(scores, lower, upper, *, k=20, eligible=None):
    """Sufficient set/order preservation for valid componentwise intervals.

    Ties use ascending item ID. A true flag guarantees that every score vector
    inside the supplied interval has the selected set/order. A false flag means
    inconclusive, not a ranking mismatch. No guarantee that FP64-computed
    theoretical bounds enclose FP32 native outputs is silently assumed.
    """
    scores = _rows(scores)
    lower, upper = _rows(lower, scores.shape[1]), _rows(upper, scores.shape[1])
    if lower.shape != scores.shape or upper.shape != scores.shape or np.any(lower > upper):
        raise ValueError('Invalid componentwise score intervals')
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError('k must be a positive integer')
    allowed = np.ones(scores.shape, dtype=bool) if eligible is None else np.asarray(eligible)
    if allowed.dtype != np.bool_ or allowed.shape != scores.shape:
        raise ValueError('Eligible mask must be boolean and match scores')
    selected = np.full((scores.shape[0], k), -1, dtype=np.int64)
    set_ok, order_ok = np.ones(scores.shape[0], dtype=bool), np.ones(scores.shape[0], dtype=bool)
    margins = np.full(scores.shape[0], np.inf)
    for row in range(scores.shape[0]):
        ids = np.flatnonzero(allowed[row])
        ranked = ids[np.lexsort((ids, -scores[row, ids]))]
        inside, outside = ranked[:k], ranked[k:]
        selected[row, :len(inside)] = inside
        if len(inside) and len(outside):
            worst = inside[np.lexsort((-inside, lower[row, inside]))[0]]
            best = outside[np.lexsort((outside, -upper[row, outside]))[0]]
            margins[row] = lower[row, worst] - upper[row, best]
            set_ok[row] = margins[row] > 0 or (margins[row] == 0 and worst < best)
        for first, second in zip(inside[:-1], inside[1:]):
            if not (lower[row, first] > upper[row, second] or
                    (lower[row, first] == upper[row, second] and first < second)):
                order_ok[row] = False
                break
        order_ok[row] &= set_ok[row]
    return {'topk': selected, 'set_preserved': set_ok, 'order_preserved': order_ok,
            'set_margin': margins, 'conditional_on_valid_intervals': True}
