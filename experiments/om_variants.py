"""Opponent model variants. Every class is the final agent (exponent 30, late window 0.99)
with only its opponent model changed, so each one can be compared with Final on the exact
same negotiations."""
from __future__ import annotations

import math

import numpy as np
from negmas.preferences import LinearAdditiveUtilityFunction
from negmas.preferences.value_fun import TableFun

from variants import C5Window, Tunable, Win99E30


class Final(Win99E30):
    pass


class FinalCopy(Win99E30):
    pass


# ---------------- how much each offer counts ----------------
class _Weighting(Win99E30):
    """Weight of an offer at time t, w(t). The original is 1 + 2(1 - t)."""

    def _offer_weight(self, t):
        return 1.0 + self.om_recency * (1.0 - t)

    def update_opponent_model(self, state):
        offer = state.current_offer
        if offer is None:
            return
        self._n_seen += 1
        w = self._offer_weight(state.relative_time)
        for idx, val in enumerate(offer):
            if self._issue_values[idx] is None:
                continue
            self._counts[idx][val] = self._counts[idx].get(val, 0.0) + w
        if self._prev_offer is not None:
            for idx in range(len(offer)):
                if self._issue_values[idx] is None:
                    continue
                if offer[idx] == self._prev_offer[idx]:
                    self._stable[idx] += 1.0
                else:
                    self._change[idx] += 1.0
        self._prev_offer = offer
        self._rebuild_opponent_ufun()


class Rec0(_Weighting): om_recency = 0.0       # every offer counts the same
class Rec1(_Weighting): om_recency = 1.0       # start 2, end 1
class Rec4(_Weighting): om_recency = 4.0       # start 5, end 1
class Rec10(_Weighting): om_recency = 10.0     # start 11, end 1


class RecLate(_Weighting):
    """Later offers count more, start 1, end 3."""

    def _offer_weight(self, t):
        return 1.0 + 2.0 * t


class RecExp(_Weighting):
    """Weight falls fast, e^(-5t), so the first fifth of the negotiation dominates."""

    def _offer_weight(self, t):
        return math.exp(-5.0 * t)


class FirstOnly(_Weighting):
    """Only offers in the first 20% of the negotiation count."""

    def _offer_weight(self, t):
        return 1.0 if t <= 0.2 else 0.0


# ---------------- issue weights and value scores ----------------
class WVariance30(Win99E30): om_weight_mode = "variance"
class WBlend30(Win99E30): om_weight_mode = "blend"


class ValSqrt(Win99E30):
    """Value score = sqrt of the count instead of the count, so rare values are not pushed
    all the way to 0."""

    def _rebuild_opponent_ufun(self):
        saved = self._counts
        self._counts = [{v: math.sqrt(c) for v, c in d.items()} for d in saved]
        try:
            super()._rebuild_opponent_ufun()
        finally:
            self._counts = saved


# ---------------- Tunali et al. 2017, windows of offers ----------------
class _C5Final(C5Window):
    e_concession = 30.0
    late_start = 0.99

    def acceptance_strategy(self, state):
        return Tunable.acceptance_strategy(self, state)

    def _accept_threshold(self, state):
        return self._base(state.relative_time) - self.accept_margin


class Tunali(_C5Final):
    pass


class TunaliW10(_C5Final):
    window = 10
    gamma = 0.5


# ---------------- Bayesian model, a particle filter over linear additive ufuns ----------------
class _Bayes(Win99E30):
    """Each particle is one guess of B's utility function, random issue weights and random
    value scores. After every offer of B, guesses that give that offer about the utility B
    should be asking for at that time become more likely. The estimate is the average of
    all guesses, weighted by how likely they are. Bidding and publishing can each use
    the frequency model or this one."""
    n_particles: int = 1000
    sigma: float = 0.15
    opp_concession: float = 0.4   # we expect B to ask for 1 - 0.4 t
    bid_with: str = "bayes"
    publish: str = "bayes"
    seed_with_frequency: bool = False

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        if self.ufun is None:
            return
        self._rng_np = np.random.default_rng()
        self._bk = [k for k, vals in enumerate(self._issue_values) if vals]
        n = self.n_particles
        self._pw = self._rng_np.dirichlet(np.ones(len(self._bk)), size=n)
        self._pe = [self._rng_np.random((n, len(self._issue_values[k]))) for k in self._bk]
        self._vidx = [{v: j for j, v in enumerate(self._issue_values[k])} for k in self._bk]
        self._logp = np.zeros(n)
        self._freq_est = self.private_info.get("opponent_ufun")
        self._bayes_est = None
        self._t_last = 0.0

    def update_opponent_model(self, state):
        super().update_opponent_model(state)
        self._freq_est = self.private_info.get("opponent_ufun")
        offer = state.current_offer
        if offer is None or not hasattr(self, "_pw"):
            return
        t = state.relative_time
        u = np.zeros(self.n_particles)
        for j, k in enumerate(self._bk):
            col = self._vidx[j].get(offer[k])
            if col is None:
                continue
            u += self._pw[:, j] * self._pe[j][:, col]
        target = 1.0 - self.opp_concession * t
        self._logp += -0.5 * ((u - target) / self.sigma) ** 2
        self._resample_if_needed()
        self._bayes_est = self._posterior()
        self._publish()

    def _resample_if_needed(self):
        p = np.exp(self._logp - self._logp.max())
        p /= p.sum()
        ess = 1.0 / np.sum(p ** 2)
        if ess >= self.n_particles / 2:
            return
        n = self.n_particles
        pos = (self._rng_np.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(np.cumsum(p), pos), n - 1)
        w = self._pw[idx] * np.exp(self._rng_np.normal(0, 0.1, self._pw.shape))
        self._pw = w / w.sum(axis=1, keepdims=True)
        self._pe = [np.clip(e[idx] + self._rng_np.normal(0, 0.05, e[idx].shape), 0, 1) for e in self._pe]
        self._logp = np.zeros(n)

    def _posterior(self):
        p = np.exp(self._logp - self._logp.max())
        p /= p.sum()
        values, weights = {}, {}
        for j, k in enumerate(self._bk):
            contrib = (p[:, None] * self._pw[:, j:j + 1] * self._pe[j]).sum(axis=0)
            mx = contrib.max()
            name = self._issues[k].name
            weights[name] = float(mx) if mx > 0 else 1e-9
            values[name] = TableFun({v: float(contrib[c] / mx) if mx > 0 else 1.0
                                     for v, c in self._vidx[j].items()})
        tot = sum(weights.values())
        weights = {k: w / tot for k, w in weights.items()}
        return LinearAdditiveUtilityFunction(values=values, weights=weights,
                                             outcome_space=self.nmi.outcome_space)

    def _blend(self):
        f, b = self._freq_est, self._bayes_est
        if f is None or b is None:
            return f or b
        values, weights = {}, {}
        for j, k in enumerate(self._bk):
            name = self._issues[k].name
            vals = self._issue_values[k]
            fc = {v: float(f.weights[j]) * float(f.values[j](v)) for v in vals}
            bc = {v: float(b.weights[j]) * float(b.values[j](v)) for v in vals}
            c = {v: 0.5 * fc[v] + 0.5 * bc[v] for v in vals}
            mx = max(c.values()) or 1e-9
            weights[name] = mx
            values[name] = TableFun({v: c[v] / mx for v in vals})
        tot = sum(weights.values())
        return LinearAdditiveUtilityFunction(values=values, weights={k: w / tot for k, w in weights.items()},
                                             outcome_space=self.nmi.outcome_space)

    def _pick(self, which):
        if which == "freq":
            return self._freq_est
        if which == "blend":
            return self._blend()
        return self._bayes_est or self._freq_est

    def _publish(self):
        self.private_info["opponent_ufun"] = self._pick(self.publish)

    def _select_concealing(self, outs):
        bid_model = self._pick(self.bid_with)
        saved = self.private_info.get("opponent_ufun")
        self.private_info["opponent_ufun"] = bid_model
        try:
            return super()._select_concealing(outs)
        finally:
            self.private_info["opponent_ufun"] = saved


class Bayes(_Bayes): pass
class BayesBlend(_Bayes):
    bid_with = "blend"
    publish = "blend"
class BayesPublishOnly(_Bayes):
    bid_with = "freq"
    publish = "bayes"
class BlendPublishOnly(_Bayes):
    bid_with = "freq"
    publish = "blend"


# ---------------- concealment ----------------
class ConcealTies30(Win99E30):
    """Among bids the opponent model rates within 0.05 of the best, send the one that
    repeats our earlier values least."""
    kappa: float = 0.05

    def _select_concealing(self, outs):
        import random
        ou = self.opponent_ufun
        ov = [float(ou(o)) for o in outs] if ou is not None else [0.0] * len(outs)
        lo, rng = min(ov), (max(ov) - min(ov)) or 1.0
        agree = [(v - lo) / rng for v in ov]
        top = max(agree)
        near = [i for i in range(len(outs)) if agree[i] >= top - self.kappa]
        expo = {i: sum(self._self_counts[k].get(outs[i][k], 0.0) for k in range(len(outs[i]))) for i in near}
        return outs[min(near, key=lambda i: (expo[i], -agree[i], random.random()))]


# ---------------- per issue and per signal timing ----------------
class _Split(Win99E30):
    """Value counts and the stable/change counts each get their own weight in time.
    _value_weight(idx, t) is the weight of the value B offered on issue idx,
    _stab_weight(t) the weight of one stable/change observation."""
    om_recency = 10.0

    def _value_weight(self, idx, t):
        return 1.0 + self.om_recency * (1.0 - t)

    def _stab_weight(self, t):
        return 1.0

    def update_opponent_model(self, state):
        offer = state.current_offer
        if offer is None:
            return
        self._n_seen += 1
        t = state.relative_time
        for idx, val in enumerate(offer):
            if self._issue_values[idx] is None:
                continue
            self._counts[idx][val] = self._counts[idx].get(val, 0.0) + self._value_weight(idx, t)
        if self._prev_offer is not None:
            ws = self._stab_weight(t)
            for idx in range(len(offer)):
                if self._issue_values[idx] is None:
                    continue
                if offer[idx] == self._prev_offer[idx]:
                    self._stable[idx] += ws
                else:
                    self._change[idx] += ws
        self._prev_offer = offer
        self._rebuild_opponent_ufun()


class SplitByIssue(_Split):
    """Petra's idea. Issues B keeps fixed count early offers more (11 to 1), issues B
    keeps changing count late offers more (1 to 3), mixed by how stable the issue is."""

    def _value_weight(self, idx, t):
        tot = self._stable[idx] + self._change[idx]
        r = self._stable[idx] / tot if tot > 0 else 1.0
        return r * (1.0 + 10.0 * (1.0 - t)) + (1.0 - r) * (1.0 + 2.0 * t)


class SplitByIssueRev(_Split):
    """The reverse, issues B keeps changing count early offers more (11 to 1), fixed
    issues count every offer the same."""

    def _value_weight(self, idx, t):
        tot = self._stable[idx] + self._change[idx]
        r = self._stable[idx] / tot if tot > 0 else 1.0
        return r * 1.0 + (1.0 - r) * (1.0 + 10.0 * (1.0 - t))


class ValEarlyStabLate(_Split):
    """Values from early offers (11 to 1), issue weights from late offers, a stable or
    changed issue counts t, so the start, where B repeats its best bid on every issue,
    says almost nothing about which issue matters."""

    def _stab_weight(self, t):
        return t


class ValEarlyStabRamp(_Split):
    """Same, gentler, a stable or changed issue counts 1 + 4t."""

    def _stab_weight(self, t):
        return 1.0 + 4.0 * t


class Rec10StabEarly(_Split):
    """Control for the two above, issue weights from early offers, 11 to 1."""

    def _stab_weight(self, t):
        return 1.0 + 10.0 * (1.0 - t)
