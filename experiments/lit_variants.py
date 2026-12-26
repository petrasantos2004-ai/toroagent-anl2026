"""Changes suggested by the papers we cite. Every class is C3 (the final agent with
om_recency 10) with one thing changed, so each one can be compared with C3 on the exact
same negotiations."""
from __future__ import annotations

import numpy as np

from om_variants import _Bayes
from variants import Win99E30, _OfferBackMixin


class C3(Win99E30):
    om_recency = 10.0


class C3Copy(C3):
    pass


# ---------------- Faratin et al. 1998, time dependent and behaviour dependent tactics ----------------
class E20(C3): e_concession = 20.0
class E40(C3): e_concession = 40.0


class _TFT(C3):
    """Relative tit for tat mixed with the Boulware curve. If B has moved toward us by g
    (our utility of its best offer minus its first offer), our target may drop to
    1 - k g, but never below what the curve gives at the end, and never above the curve."""
    tft_k: float = 1.0

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        self._first_u = None

    def update_opponent_model(self, state):
        super().update_opponent_model(state)
        if state.current_offer is not None and self._first_u is None:
            self._first_u = self._norm(float(self.ufun(state.current_offer)))

    def _target(self, t):
        base = super()._target(t)
        if self._first_u is None or self._best_seen == float("-inf"):
            return base
        g = max(0.0, self._best_seen - self._first_u)
        return min(base, max(self._rv_norm, 1.0 - self.tft_k * g))


class TFT50(_TFT): tft_k = 0.5
class TFT100(_TFT): tft_k = 1.0


# ---------------- HardHeaded, send B's best offer back ----------------
class OfferBack(_OfferBackMixin, C3):
    pass


# ---------------- Baarslag et al. 2014, acceptance conditions ----------------
class _Window(C3):
    """Late rule over a window of B's last `acc_w` offers instead of all of them."""
    acc_w: int = 10
    acc_stat: str = "max"

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        self._hist = []

    def acceptance_strategy(self, state):
        offer = state.current_offer
        if offer is None:
            return False
        u = self._norm(float(self.ufun(offer)))
        self._hist.append(u)
        self._best_seen = max(self._best_seen, u)
        if u <= self._rv_norm:
            return False
        t = state.relative_time
        if u >= self._accept_threshold(state):
            return True
        n_steps = self.nmi.n_steps or 100
        if state.step >= n_steps - 1:
            return True
        w = self._hist[-self.acc_w:]
        ref = max(w) if self.acc_stat == "max" else sum(w) / len(w)
        if t > self.late_start and u >= ref - self.late_tolerance:
            return True
        return False


class AccMaxW10(_Window): acc_stat = "max"
class AccAvgW10(_Window): acc_stat = "avg"


class ACNext(C3):
    """AC_next: accept if the offer is worth at least the bid we would send next."""

    def _plan(self, state):
        planned = getattr(self, "_planned", None)
        if planned is not None and planned[0] == state.step:
            return planned[1]
        bid = C3.concealing_bidding_strategy(self, state)
        self._planned = (state.step, bid)
        return bid

    def _accept_threshold(self, state):
        bid = self._plan(state)
        return self._norm(float(self.ufun(bid))) if bid is not None else self._base(state.relative_time)

    def concealing_bidding_strategy(self, state):
        planned = getattr(self, "_planned", None)
        if planned is not None and planned[0] == state.step:
            return planned[1]
        return super().concealing_bidding_strategy(state)


# ---------------- Williams et al. 2011, predict what B will offer ----------------
class FloorBest(C3):
    """Never bid below the best offer B already made, B has shown it accepts that much."""

    def _target(self, t):
        base = super()._target(t)
        if self._best_seen == float("-inf"):
            return base
        return max(base, min(1.0, self._best_seen))


class FloorPred(C3):
    """Fit a line to our utility of B's offers over time and expect B to reach its value
    at t = 1. Near the end we don't concede below that prediction."""
    pred_start: float = 0.9

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        self._ts, self._us = [], []

    def update_opponent_model(self, state):
        super().update_opponent_model(state)
        if state.current_offer is not None:
            self._ts.append(state.relative_time)
            self._us.append(self._norm(float(self.ufun(state.current_offer))))

    def _target(self, t):
        base = super()._target(t)
        if t < self.pred_start or len(self._ts) < 5:
            return base
        a, b = np.polyfit(self._ts, self._us, 1)
        pred = min(1.0, a + b)
        return max(base, min(pred, self._best_seen + 0.05))


# ---------------- Tunali et al. 2017, value score (1 + n)^0.25 ----------------
class ValGamma(C3):
    gamma: float = 0.25

    def _rebuild_opponent_ufun(self):
        saved = self._counts
        self._counts = [{v: (1.0 + c) ** self.gamma for v, c in d.items()} for d in saved]
        try:
            super()._rebuild_opponent_ufun()
        finally:
            self._counts = saved


# ---------------- Hindriks and Tykhonov 2008, Bayesian, now with a slow opponent ----------------
class BayesSlowBlend(_Bayes):
    om_recency = 10.0
    opp_concession = 0.1
    sigma = 0.3
    bid_with = "freq"
    publish = "blend"


# ---------------- Tunali et al. 2017, repeat offers to reveal less ----------------
class RepeatBid(C3):
    """Send the previous bid again while it is still in the band, so B sees fewer
    different bids from us."""

    def concealing_bidding_strategy(self, state):
        prev = getattr(self, "_last_bid", None)
        target = self._target(state.relative_time)
        if prev is not None:
            u = self._norm(float(self.ufun(prev)))
            if target - 1e-9 <= u <= target + self.band:
                self._record_offer(prev)
                return prev
        bid = super().concealing_bidding_strategy(state)
        self._last_bid = bid
        return bid


# ---------------- Renting et al. 2020 and Bergstra and Bengio 2012, random search ----------------
class _RS(C3):
    pass


class RS1(_RS): e_concession = 24.0; band = 0.12; late_tolerance = 0.026; om_recency = 18.0
class RS2(_RS): e_concession = 23.0; band = 0.08; late_tolerance = 0.030; om_recency = 13.0
class RS3(_RS): e_concession = 44.0; band = 0.13; late_tolerance = 0.037; om_recency = 17.0
class RS4(_RS): e_concession = 43.0; band = 0.13; late_tolerance = 0.012; om_recency = 14.0
class RS5(_RS): e_concession = 23.0; band = 0.17; late_tolerance = 0.022; om_recency = 17.0
class RS6(_RS): e_concession = 41.0; band = 0.15; late_tolerance = 0.011; om_recency = 9.0
class Band06(C3): band = 0.06
class Band20(C3): band = 0.20


# ---------------- follow ups: split RS3 into its parts, and combinations ----------------
class E44(C3): e_concession = 44.0
class E50(C3): e_concession = 50.0
class E60(C3): e_concession = 60.0
class Tol037(C3): late_tolerance = 0.037
class Rec17(C3): om_recency = 17.0


class RepeatE40(RepeatBid): e_concession = 40.0
class RepeatRS3(RepeatBid): e_concession = 44.0; band = 0.13; late_tolerance = 0.037; om_recency = 17.0
class RepeatFloorE40(RepeatBid):
    e_concession = 40.0

    def _target(self, t):
        base = super()._target(t)
        if self._best_seen == float("-inf"):
            return base
        return max(base, min(1.0, self._best_seen))


class FloorE40(FloorBest): e_concession = 40.0
class FloorE50(FloorBest): e_concession = 50.0


class E80(C3): e_concession = 80.0
class E100(C3): e_concession = 100.0
class RepeatE60(RepeatBid): e_concession = 60.0
class RepeatE80(RepeatBid): e_concession = 80.0


class RepeatFloorE60(RepeatBid):
    e_concession = 60.0

    def _target(self, t):
        base = super()._target(t)
        if self._best_seen == float("-inf"):
            return base
        return max(base, min(1.0, self._best_seen))


class OppE60(C3): e_concession = 60.0
class OppRepeatE60(RepeatBid): e_concession = 60.0


# ---------------- exponent proportional to the number of rounds, e = c N ----------------
class _RatioFinal(RepeatBid):
    """Repeat, floor at B's best offer, recency 10, and e = e_ratio * n_steps."""
    e_ratio: float = 0.6

    def _base(self, t):
        n = (self.nmi.n_steps if self.nmi is not None else None) or 100
        self.e_concession = self.e_ratio * n
        return super()._base(t)

    def _target(self, t):
        base = super()._target(t)
        if self._best_seen == float("-inf"):
            return base
        return max(base, min(1.0, self._best_seen))


class R02(_RatioFinal): e_ratio = 0.2
class R04(_RatioFinal): e_ratio = 0.4
class R06(_RatioFinal): e_ratio = 0.6
class R10(_RatioFinal): e_ratio = 1.0
class R15(_RatioFinal): e_ratio = 1.5
class R25(_RatioFinal): e_ratio = 2.5
class OppR06(_RatioFinal): e_ratio = 0.6


class _CapFinal(_RatioFinal):
    """e = number of rounds, but never more than e_cap."""
    e_cap: float = 150.0

    def _base(self, t):
        n = (self.nmi.n_steps if self.nmi is not None else None) or 100
        self.e_concession = min(float(n), self.e_cap)
        return RepeatBid._base(self, t)


class Cap100(_CapFinal): e_cap = 100.0
class Cap150(_CapFinal): e_cap = 150.0
class Cap250(_CapFinal): e_cap = 250.0


# ---------------- opposed preferences prior, as BetterCallAgent does ----------------
from negmas.preferences import LambdaMultiFun


class _Prior(Cap150):
    """Published model = (1 - z) * (1 - our utility) + z * frequency model. Before B has
    shown much, assuming B wants the opposite of what we want is a better guess than an
    empty frequency model. z grows with the number of offers seen."""
    prior_k: float = 4.27
    prior_cap: float = 0.92
    prior_time: bool = True
    prior_bid: bool = True

    def _z(self):
        n = getattr(self, "_n_seen", 0)
        if n <= 0:
            return 0.0
        x = n / (n + self.prior_k)
        t = getattr(self, "_t_now", 0.0)
        y = 0.25 + 0.75 * t if self.prior_time else 1.0
        return min(self.prior_cap, x * y)

    def update_opponent_model(self, state):
        self._t_now = state.relative_time
        super().update_opponent_model(state)

    def _rebuild_opponent_ufun(self):
        super()._rebuild_opponent_ufun()
        freq = self.private_info.get("opponent_ufun")
        self._freq_only = freq
        z = self._z()

        def f(o, freq=freq, z=z):
            p = 1.0 - self._norm(float(self.ufun(o)))
            q = float(freq(o)) if freq is not None else p
            return max(0.0, min(1.0, (1.0 - z) * p + z * q))

        self.private_info["opponent_ufun"] = LambdaMultiFun(f=f, min_value=0.0, max_value=1.0)

    def _select_concealing(self, outs):
        if self.prior_bid or getattr(self, "_freq_only", None) is None:
            return super()._select_concealing(outs)
        saved = self.private_info.get("opponent_ufun")
        self.private_info["opponent_ufun"] = self._freq_only
        try:
            return super()._select_concealing(outs)
        finally:
            self.private_info["opponent_ufun"] = saved


class PriorBCA(_Prior): pass
class PriorBCAPub(_Prior): prior_bid = False
class PriorNoTime(_Prior): prior_time = False
class PriorHalf(_Prior): prior_cap = 0.5
class PriorSlow(_Prior): prior_k = 15.0


# ---------------- last offer = their best offer ----------------
class _LastBack:
    """On our very last offer, send back the best offer B made (if it beats walking away).
    With e = N our curve still asks about 0.63 of the range at the last step, so against a
    stubborn B that offer is refused and the negotiation ends with no deal."""

    def acceptance_strategy(self, state):
        offer = state.current_offer
        if offer is not None:
            u = self._norm(float(self.ufun(offer)))
            if u > getattr(self, "_lb_u", float("-inf")):
                self._lb_u, self._lb_offer = u, offer
        return super().acceptance_strategy(state)

    def concealing_bidding_strategy(self, state):
        n = (self.nmi.n_steps if self.nmi is not None else None) or 100
        best = getattr(self, "_lb_offer", None)
        if best is not None and state.step >= n - 1 and self._lb_u > self._rv_norm:
            mine = super().concealing_bidding_strategy(state)
            if mine is None or self._norm(float(self.ufun(mine))) > self._lb_u:
                return best
            return mine
        return super().concealing_bidding_strategy(state)


class LastBack(_LastBack, Cap150): pass
class LastBackPrior(_LastBack, PriorBCA): pass


class PriorZero(_Prior): prior_cap = 0.0
class PriorQuarter(_Prior): prior_cap = 0.25
class PriorThreeQ(_Prior): prior_cap = 0.75
class PriorHalfPub(_Prior):
    prior_cap = 0.5
    prior_bid = False


class _AdaptPrior(_Prior):
    """Trust the mirror (1 - our utility) only while B's offers agree with it. B opens near
    its own best, so if the mirror is right B's offers should be bad for us. m is the mirror's
    score of B's offers, early ones weighted more. m >= m_hi trusts the mirror fully, m <= m_lo
    not at all, and in between we mix."""
    prior_cap: float = 0.25
    m_lo: float = 0.55
    m_hi: float = 0.85

    def update_opponent_model(self, state):
        offer = state.current_offer
        if offer is not None:
            w = 1.0 + 10.0 * (1.0 - state.relative_time)
            self._ms = getattr(self, "_ms", 0.0) + w * (1.0 - self._norm(float(self.ufun(offer))))
            self._mw = getattr(self, "_mw", 0.0) + w
        super().update_opponent_model(state)

    def _z(self):
        zb = super()._z()
        mw = getattr(self, "_mw", 0.0)
        if mw <= 0:
            return zb
        m = self._ms / mw
        trust = max(0.0, min(1.0, (m - self.m_lo) / (self.m_hi - self.m_lo)))
        return max(zb, 1.0 - trust * (1.0 - zb)) if trust < 1.0 else zb

    def on_preferences_changed(self, changes):
        self._ms, self._mw = 0.0, 0.0
        super().on_preferences_changed(changes)


class AdaptPrior(_AdaptPrior): pass
class AdaptPriorHalf(_AdaptPrior): prior_cap = 0.5


class _TauPrior(_Prior):
    """Trust the mirror only as far as the frequency model agrees with it. Every few offers
    we rank a sample of outcomes with both, and the Kendall tau between them sets the trust.
    On strongly opposed scenarios the two agree, on others they don't."""
    prior_cap: float = 0.25
    tau_lo: float = 0.2
    tau_hi: float = 0.6
    tau_every: int = 5

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        import random as _r
        outs = list(self.nmi.outcome_space.enumerate_or_sample(max_cardinality=2000)) if self.nmi else []
        self._tau_sample = _r.Random(7).sample(outs, min(200, len(outs))) if outs else []
        self._trust = 1.0

    def _rebuild_opponent_ufun(self):
        n = getattr(self, "_n_seen", 0)
        if n >= 3 and n % self.tau_every == 0 and getattr(self, "_tau_sample", None):
            SBD = super(_Prior, self)
            SBD._rebuild_opponent_ufun()
            freq = self.private_info.get("opponent_ufun")
            if freq is not None:
                from scipy.stats import kendalltau
                a = [float(freq(o)) for o in self._tau_sample]
                b = [1.0 - self._norm(float(self.ufun(o))) for o in self._tau_sample]
                tau = kendalltau(a, b)[0]
                tau = 0.0 if tau != tau else tau
                self._trust = max(0.0, min(1.0, (tau - self.tau_lo) / (self.tau_hi - self.tau_lo)))
        super()._rebuild_opponent_ufun()

    def _z(self):
        zb = super()._z()
        tr = getattr(self, "_trust", 1.0)
        return 1.0 - tr * (1.0 - zb)


class TauPrior(_TauPrior): pass
class TauPriorHalf(_TauPrior): prior_cap = 0.5
class TauPriorSharp(_TauPrior):
    tau_lo = 0.25
    tau_hi = 0.45


# ---------------- Petra's idea: before 80% B hasn't conceded, so every offer is worth ~1 to B ----------------
from negmas.preferences import LinearAdditiveUtilityFunction as _LAU
from negmas.preferences.value_fun import TableFun as _TF


class _Lock(Cap150):
    """Learn only from B's offers up to lock_t (and at least lock_min offers). If B is still
    asking for close to 1 there, an issue B cares about can't change, so any issue that
    changed gets almost no weight (weight_mode "hard"), or a sharply lower one ("sharp")."""
    lock_t: float = 0.8
    lock_min: int = 5
    weight_mode: str = "linear"
    hard_eps: float = 0.02
    sharp_p: float = 4.0

    def update_opponent_model(self, state):
        if state.relative_time > self.lock_t and getattr(self, "_n_seen", 0) >= self.lock_min:
            return
        super().update_opponent_model(state)

    def _rebuild_opponent_ufun(self):
        values, names, raw = {}, [], []
        for idx, issue in enumerate(self._issues):
            vals = self._issue_values[idx]
            if not vals:
                continue
            counts = self._counts[idx]
            mx = max((counts.get(v, 0.0) for v in vals), default=0.0)
            table = {v: 1.0 for v in vals} if mx <= 0 else {v: counts.get(v, 0.0) / mx for v in vals}
            values[issue.name] = _TF(table)
            names.append(issue.name)
            tot = self._stable[idx] + self._change[idx]
            s = self._stable[idx] / tot if tot > 0 else 1.0
            if self.weight_mode == "hard":
                raw.append(1.0 if self._change[idx] == 0 else self.hard_eps * s + 1e-4)
            elif self.weight_mode == "sharp":
                raw.append(s ** self.sharp_p + 1e-4)
            else:
                raw.append(s + 1e-4)
        if not values:
            return
        tot = sum(raw)
        self.private_info["opponent_ufun"] = _LAU(values=values,
                                                  weights={n: r / tot for n, r in zip(names, raw)},
                                                  outcome_space=self.nmi.outcome_space)


class Lock80(_Lock): pass
class Lock80Hard(_Lock): weight_mode = "hard"
class Lock80Sharp(_Lock): weight_mode = "sharp"
class AllHard(_Lock):
    lock_t = 1.1
    weight_mode = "hard"
class Lock80HardFlat(_Lock):
    weight_mode = "hard"
    om_recency = 0.0


# ---------------- Petra's idea 2: find when B starts conceding, and read the order it gives things up ----------------
class _Onset(Cap150):
    """Keep every offer of B with its time. d_i is the share of issues that changed from
    offer i-1 to offer i. B starts conceding (the onset) when that rate jumps: the mean of
    the last 3 is more than onset_jump above the mean before them (onset_rule "rate"), or
    when an issue B had always kept fixed changes (onset_rule "first").
    Before the onset every offer is worth about 1 to B, so an issue that changed then gets
    almost no weight. Issues B kept fixed are the important ones, and among them the later
    one starts to change after the onset, the more it matters. One that never changes gets
    the full weight. Values come from the offers before the onset."""
    onset_rule: str = "rate"
    onset_jump: float = 0.15
    min_before: int = 5
    hard_eps: float = 0.02
    low_fixed: float = 0.3

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        self._hist = []

    def update_opponent_model(self, state):
        if state.current_offer is not None:
            if not hasattr(self, "_hist"):
                self._hist = []
            self._hist.append((state.relative_time, state.current_offer))
        super().update_opponent_model(state)

    def _onset_index(self):
        h = self._hist
        n = len(h)
        if n <= self.min_before:
            return None
        k = len(h[0][1])
        d = [0.0] + [sum(h[i][1][j] != h[i - 1][1][j] for j in range(k)) / k for i in range(1, n)]
        if self.onset_rule == "first":
            changed = [False] * k
            for i in range(1, n):
                for j in range(k):
                    if h[i][1][j] != h[i - 1][1][j]:
                        if i > self.min_before and not changed[j]:
                            return i
                        changed[j] = True
            return None
        for i in range(self.min_before + 1, n):
            before = d[1:i - 2] or [0.0]
            if sum(d[i - 2:i + 1]) / 3.0 > sum(before) / len(before) + self.onset_jump:
                return i - 2
        return None

    def _rebuild_opponent_ufun(self):
        h = getattr(self, "_hist", [])
        if len(h) <= self.min_before:
            return super()._rebuild_opponent_ufun()
        on = self._onset_index()
        pre = h if on is None else h[:on]
        post = [] if on is None else h[on - 1:]
        t_on = 1.0 if on is None else h[on][0]
        values, names, raw = {}, [], []
        for idx, issue in enumerate(self._issues):
            vals = self._issue_values[idx]
            if not vals:
                continue
            counts = {}
            for t, o in pre:
                counts[o[idx]] = counts.get(o[idx], 0.0) + 1.0 + self.om_recency * (1.0 - t)
            mx = max(counts.values()) if counts else 0.0
            table = {v: 1.0 for v in vals} if mx <= 0 else {v: counts.get(v, 0.0) / mx for v in vals}
            values[issue.name] = _TF(table)
            names.append(issue.name)
            changed_pre = any(pre[i][1][idx] != pre[i - 1][1][idx] for i in range(1, len(pre)))
            if changed_pre:
                raw.append(self.hard_eps)
                continue
            first = next((post[i][0] for i in range(1, len(post)) if post[i][1][idx] != post[i - 1][1][idx]), None)
            if first is None:
                raw.append(1.0)
            else:
                late = (first - t_on) / max(1e-6, 1.0 - t_on)
                raw.append(self.low_fixed + (1.0 - self.low_fixed) * max(0.0, min(1.0, late)))
        if not values:
            return
        tot = sum(raw)
        self.private_info["opponent_ufun"] = _LAU(values=values,
                                                  weights={n: r / tot for n, r in zip(names, raw)},
                                                  outcome_space=self.nmi.outcome_space)


class OnsetRate(_Onset): pass
class OnsetFirst(_Onset): onset_rule = "first"


class _OnsetFreeze(_Onset):
    """Same onset as _Onset, but nothing after it is used. The model is built only from
    B's offers before B started conceding. An issue B kept fixed there gets full weight.
    One that changed gets hard_eps ("hard") or (share of offers it stayed the same)^4
    ("sharp")."""
    freeze_mode: str = "hard"

    def _rebuild_opponent_ufun(self):
        h = getattr(self, "_hist", [])
        if len(h) <= self.min_before:
            return Cap150._rebuild_opponent_ufun(self)
        on = self._onset_index()
        pre = h if on is None else h[:on]
        values, names, raw = {}, [], []
        for idx, issue in enumerate(self._issues):
            vals = self._issue_values[idx]
            if not vals:
                continue
            counts = {}
            for t, o in pre:
                counts[o[idx]] = counts.get(o[idx], 0.0) + 1.0 + self.om_recency * (1.0 - t)
            mx = max(counts.values()) if counts else 0.0
            table = {v: 1.0 for v in vals} if mx <= 0 else {v: counts.get(v, 0.0) / mx for v in vals}
            values[issue.name] = _TF(table)
            names.append(issue.name)
            moves = sum(pre[i][1][idx] != pre[i - 1][1][idx] for i in range(1, len(pre)))
            if moves == 0:
                raw.append(1.0)
            elif self.freeze_mode == "sharp":
                s = 1.0 - moves / max(1, len(pre) - 1)
                raw.append(s ** 4 + 1e-4)
            else:
                raw.append(self.hard_eps)
        if not values:
            return
        tot = sum(raw)
        self.private_info["opponent_ufun"] = _LAU(values=values,
                                                  weights={n: r / tot for n, r in zip(names, raw)},
                                                  outcome_space=self.nmi.outcome_space)


class OnsetFreeze(_OnsetFreeze): pass
class OnsetFreezeSharp(_OnsetFreeze): freeze_mode = "sharp"
class OnsetFreezeFirst(_OnsetFreeze): onset_rule = "first"


# ---------------- C4 adaptive: the exponent follows what B does ----------------
class _AdaptE(Cap150):
    """e = e_hi * min(N, 150) while B is moving toward us, e_lo * min(N, 150) while it isn't.
    Moving means the best offer B made us is at least move_thr above its first one
    (signal "gain"), or that B's concession onset was found from how many issues it changes
    per offer (signal "onset"). With e = c N our concession happens over the last ~1/c
    rounds, so e_lo < 1 starts giving ground earlier against a stubborn B, and e_hi > 1
    holds out longer against one that is already coming to us."""
    e_hi: float = 1.5
    e_lo: float = 0.5
    move_thr: float = 0.05
    signal: str = "gain"
    onset_rule: str = "rate"
    onset_jump: float = 0.15
    min_before: int = 5

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        self._hist, self._first_u = [], None

    def update_opponent_model(self, state):
        offer = state.current_offer
        if offer is not None:
            if not hasattr(self, "_hist"):
                self._hist, self._first_u = [], None
            self._hist.append((state.relative_time, offer))
            if self._first_u is None:
                self._first_u = self._norm(float(self.ufun(offer)))
        super().update_opponent_model(state)

    def _moving(self):
        if self.signal == "onset":
            return _Onset._onset_index(self) is not None
        if self._first_u is None or not self._hist:
            return False
        best = max(self._norm(float(self.ufun(o))) for _, o in self._hist[-20:])
        return max(best, getattr(self, "_best_u_hist", best)) - self._first_u >= self.move_thr

    def _base(self, t):
        n = (self.nmi.n_steps if self.nmi is not None else None) or 100
        e0 = min(float(n), self.e_cap)
        self.e_concession = e0 * (self.e_hi if self._moving() else self.e_lo)
        return RepeatBid._base(self, t)


class AdaptE(_AdaptE): pass
class AdaptELo(_AdaptE): e_hi = 1.0
class AdaptEHi(_AdaptE): e_lo = 1.0
class AdaptE2(_AdaptE):
    e_hi = 2.0
    e_lo = 0.33
class AdaptEOnset(_AdaptE): signal = "onset"


class TauLock(_TauPrior, Lock80Sharp):
    """TauPrior's mirror prior on top of Lock80Sharp's frequency model."""
    pass


# ---------------- late window in rounds, at least late_rounds rounds ----------------
class _WinR(Cap150):
    """The late rule (accept within late_tolerance of B's best) runs after late_start OR in
    the last late_rounds rounds, whichever starts first. With t = (step+1)/(N+1), t > 0.99
    never happens below 100 rounds, so without this the rule is off in short negotiations."""
    late_rounds: int = 1

    def acceptance_strategy(self, state):
        offer = state.current_offer
        if offer is None:
            return False
        u = self._norm(float(self.ufun(offer)))
        self._best_seen = max(getattr(self, "_best_seen", float("-inf")), u)
        if u <= self._rv_norm:
            return False
        if u >= self._accept_threshold(state):
            return True
        n = self.nmi.n_steps or 100
        if state.step >= n - 1:
            return True
        late = state.relative_time > self.late_start or state.step >= n - 1 - self.late_rounds
        return late and u >= self._best_seen - self.late_tolerance


class WinR1(_WinR): late_rounds = 1
class WinR2(_WinR): late_rounds = 2
class WinR3(_WinR): late_rounds = 3
class WinR1Tol05(_WinR):
    late_rounds = 1
    late_tolerance = 0.05


# ---------------- hide our preferences: pick the bid that leaves B's model of us worst ----------------
class _Hide(Cap150):
    """B most likely models us by counting the values we offer. For each candidate bid in the
    band we simulate that count with the bid added, and measure (Kendall tau over 200
    outcomes) how well it would rank outcomes the way we really do. We pick the bid with
    the best mix of hide_w * (low tau) + (1 - hide_w) * (B likes it)."""
    hide_w: float = 0.5
    hide_cands: int = 30
    repeat: bool = True

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        import random as _r
        outs = list(self.nmi.outcome_space.enumerate_or_sample(max_cardinality=2000)) if self.nmi else []
        self._hs = _r.Random(11).sample(outs, min(200, len(outs))) if outs else []
        self._hs_u = [float(self.ufun(o)) for o in self._hs] if self.ufun is not None else []
        self._hrng = _r.Random(13)

    def concealing_bidding_strategy(self, state):
        if self.repeat:
            return super().concealing_bidding_strategy(state)
        return super(RepeatBid, self).concealing_bidding_strategy(state)

    def _sim_tau(self, cand):
        from scipy.stats import kendalltau
        k = len(cand)
        tabs = []
        for i in range(k):
            c = dict(self._self_counts[i])
            c[cand[i]] = c.get(cand[i], 0.0) + 1.0
            mx = max(c.values()) or 1.0
            tabs.append((c, mx))
        est = [sum(tabs[i][0].get(o[i], 0.0) / tabs[i][1] for i in range(k)) for o in self._hs]
        tau = kendalltau(est, self._hs_u)[0]
        return 0.0 if tau != tau else tau

    def _select_concealing(self, outs):
        if len(outs) > self.hide_cands:
            outs = self._hrng.sample(outs, self.hide_cands)
        if len(outs) == 1 or not self._hs:
            return outs[0]
        taus = [self._sim_tau(o) for o in outs]
        ou = self.opponent_ufun
        ov = [float(ou(o)) for o in outs] if ou is not None else [0.0] * len(outs)
        t_lo, t_rng = min(taus), (max(taus) - min(taus)) or 1.0
        o_lo, o_rng = min(ov), (max(ov) - min(ov)) or 1.0
        best_i, best_s = 0, -1e18
        for i in range(len(outs)):
            s = self.hide_w * (1.0 - (taus[i] - t_lo) / t_rng) + (1.0 - self.hide_w) * (ov[i] - o_lo) / o_rng
            s += 1e-6 * self._hrng.random()
            if s > best_s:
                best_s, best_i = s, i
        return outs[best_i]


class Hide03(_Hide): hide_w = 0.3
class Hide05(_Hide): hide_w = 0.5
class Hide08(_Hide): hide_w = 0.8
class Hide05NoRep(_Hide):
    hide_w = 0.5
    repeat = False


# ---------------- the last offer, by seat ----------------
class _Ult(Cap150):
    """If we offered first, our offer on the last step is the last word of the whole
    negotiation (B's counter after it is never answered). So there, instead of accepting
    whatever B offers, we may send an ultimatum: the best outcome for us that our model
    says B values at least as much as B's own latest offer. We only do that when it beats
    B's offer by ult_premium. As second mover nothing changes, our last counter dies anyway."""
    ult_premium: float = 0.15
    ult_mode: str = "bar"

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        self._first_mover, self._ult = None, None

    def _is_last(self, state):
        n = self.nmi.n_steps or 100
        return state.step >= n - 1

    def _ultimatum(self, state):
        offer = state.current_offer
        if self.ult_mode == "best":
            return getattr(self, "_ult_best", None)
        ou = self.opponent_ufun
        if ou is None or offer is None:
            return None
        bar = float(ou(offer))
        for u, o in self._rational:
            if float(ou(o)) >= bar - 1e-9:
                return o
        return None

    def acceptance_strategy(self, state):
        if self._first_mover is None:
            self._first_mover = False
        offer = state.current_offer
        if offer is not None:
            u = self._norm(float(self.ufun(offer)))
            if u > getattr(self, "_ult_best_u", float("-inf")):
                self._ult_best_u, self._ult_best = u, offer
        if offer is not None and self._first_mover and self._is_last(state):
            ult = self._ultimatum(state)
            u = self._norm(float(self.ufun(offer)))
            if ult is not None and u > self._rv_norm:
                uu = self._norm(float(self.ufun(ult)))
                if uu >= u + self.ult_premium:
                    self._ult = ult
                    return False
        return super().acceptance_strategy(state)

    def concealing_bidding_strategy(self, state):
        if self._first_mover is None:
            self._first_mover = state.current_offer is None
        if self._ult is not None and self._is_last(state):
            o, self._ult = self._ult, None
            self._record_offer(o)
            return o
        return super().concealing_bidding_strategy(state)


class Ult15(_Ult): ult_premium = 0.15
class Ult05(_Ult): ult_premium = 0.05
class Ult30(_Ult): ult_premium = 0.30
class UltBest(_Ult):
    ult_mode = "best"
    ult_premium = 0.02


class FinalC7(UltBest, TauLock):
    """C1 to C5 (Cap150) + C6 (TauLock) + C7 (UltBest)."""
    pass


# ---------------- final agent (C1 to C5 + C7) with e = e_mult * min(N, e_cap) ----------------
class _FinalE(UltBest):
    e_mult: float = 1.0

    def _base(self, t):
        n = (self.nmi.n_steps if self.nmi is not None else None) or 100
        self.e_concession = self.e_mult * min(float(n), self.e_cap)
        return RepeatBid._base(self, t)


class FinalC7(_FinalE): pass
class FE080(_FinalE): e_mult = 0.8
class FE090(_FinalE): e_mult = 0.9
class FE115(_FinalE): e_mult = 1.15
class FE130(_FinalE): e_mult = 1.3
class FCap100(_FinalE): e_cap = 100.0
class FCap200(_FinalE): e_cap = 200.0
class FCap300(_FinalE): e_cap = 300.0


class FEPow(_FinalE):
    """e = N up to 100 rounds, then e = 100 (N/100)^(1/4): 119 at 200, 150 at 500, 178 at
    1000. The concession window N/e grows like (N/100)^(3/4) rounds instead of jumping."""

    def _base(self, t):
        n = float((self.nmi.n_steps if self.nmi is not None else None) or 100)
        self.e_concession = n if n <= 100 else 100.0 * (n / 100.0) ** 0.25
        return RepeatBid._base(self, t)


# ---------------- the chain of changes, for the paper setup ----------------
class C4Rule(C3):
    """C3 with e = min(N, 150)."""

    def _base(self, t):
        n = (self.nmi.n_steps if self.nmi is not None else None) or 100
        self.e_concession = min(float(n), 150.0)
        return super()._base(t)


class C6Copy(UltBest):
    pass
