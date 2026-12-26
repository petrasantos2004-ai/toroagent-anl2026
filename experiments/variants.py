"""Variants for the overnight screen. Every class is SBDANLPatient (our current agent, which plays the
same as MyNegotiator) with one thing changed, so each one can be compared with SBDANLPatient on the
exact same negotiations. The Opp classes are copies used as opponents, with different names so they
don't clash with our agents in the tables."""
from __future__ import annotations

import random

from negmas.preferences import LinearAdditiveUtilityFunction
from negmas.preferences.value_fun import TableFun
from scipy.stats import chi2_contingency

from sbdanl_patient import SBDANLPatient
from team_22290.sbdanl import SBDANL


class Tunable(SBDANLPatient):
    """Same as SBDANLPatient, but the late window start is a setting."""
    late_start: float = 0.97

    def acceptance_strategy(self, state):
        offer = state.current_offer
        if offer is None:
            return False
        u = self._norm(float(self.ufun(offer)))
        self._best_seen = max(getattr(self, "_best_seen", float("-inf")), u)
        if u <= self._rv_norm:
            return False
        t = state.relative_time
        if u >= self._accept_threshold(state):
            return True
        n_steps = self.nmi.n_steps or 100
        if state.step >= n_steps - 1:
            return True
        if t > self.late_start and u >= self._best_seen - self.late_tolerance:
            return True
        return False

    def _accept_threshold(self, state):
        return self._base(state.relative_time) - self.accept_margin


# noise check: an exact copy of the current agent under another name
class Baseline2(SBDANLPatient):
    pass


# ---------------- parameter sweeps ----------------
class Tol0(SBDANLPatient): late_tolerance = 0.0
class Tol05(SBDANLPatient): late_tolerance = 0.05
class Tol10(SBDANLPatient): late_tolerance = 0.10
class Win90(Tunable): late_start = 0.90
class Win95(Tunable): late_start = 0.95
class Win99(Tunable): late_start = 0.99
class E10(SBDANLPatient): e_concession = 10.0
class E30(SBDANLPatient): e_concession = 30.0
class E40(SBDANLPatient): e_concession = 40.0
class Band06(SBDANLPatient): band = 0.06
class Band20(SBDANLPatient): band = 0.20
class Rec0(SBDANLPatient): om_recency = 0.0
class Rec4(SBDANLPatient): om_recency = 4.0
class WVariance(SBDANLPatient): om_weight_mode = "variance"
class WBlend(SBDANLPatient): om_weight_mode = "blend"


# ---------------- C1, compromise at the end ----------------
class C1Endgame(SBDANLPatient):
    endgame_offer_time: float = 0.97

    def concealing_bidding_strategy(self, state):
        if state.relative_time <= self.endgame_offer_time:
            return super().concealing_bidding_strategy(state)
        model = self.opponent_ufun

        def appeal(item):
            my_u, outcome = item
            their_u = float(model(outcome)) if model is not None else 0.0
            return (their_u, -my_u)

        _, chosen = max(self._rational, key=appeal)
        self._record_offer(chosen)
        return chosen


# ---------------- C2, concession that reacts ----------------
class C2Reactive(SBDANLPatient):
    """If by mid negotiation the opponent's offers have not improved for us by at least
    `moved`, concede faster (exponent e_slow instead of e_concession)."""
    check_time: float = 0.5
    moved: float = 0.05
    e_slow: float = 10.0

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        self._first_u = None
        self._e_now = self.e_concession

    def update_opponent_model(self, state):
        super().update_opponent_model(state)
        if state.current_offer is None:
            return
        u = self._norm(float(self.ufun(state.current_offer)))
        if getattr(self, "_first_u", None) is None:
            self._first_u = u
        self._best_u = max(getattr(self, "_best_u", u), u)
        if state.relative_time >= self.check_time:
            stubborn = (self._best_u - self._first_u) < self.moved
            self._e_now = self.e_slow if stubborn else self.e_concession

    def _base(self, t):
        e = getattr(self, "_e_now", self.e_concession)
        return 1.0 - (1.0 - self._rv_norm) * (t ** e)


# ---------------- C4, accept against our next bid ----------------
class C4ACNext(Tunable):
    """Normal rule becomes: accept if the offer is at least as good as the bid we would send."""

    def _plan(self, state):
        planned = getattr(self, "_planned", None)
        if planned is not None and planned[0] == state.step:
            return planned[1]
        bid = SBDANLPatient.concealing_bidding_strategy(self, state)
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


# ---------------- C5, windows of offers (after Tunali et al. 2017) ----------------
class C5Window(SBDANLPatient):
    window: int = 5
    gamma: float = 0.25      # value score ((1 + n) ** gamma) / max
    alpha: float = 1.0       # weight bonus, shrinks with time as 1 - t ** beta
    beta: float = 5.0
    p_same: float = 0.05     # chi squared p above this = issue did not change

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        self._raw_w = [1.0] * len(self._issues)
        self._win_offers = []
        self._prev_window = None
        self._rebuild_opponent_ufun()

    def update_opponent_model(self, state):
        offer = state.current_offer
        if offer is None:
            return
        for idx, val in enumerate(offer):
            if self._issue_values[idx] is None:
                continue
            self._counts[idx][val] = self._counts[idx].get(val, 0.0) + 1.0
        self._win_offers.append(offer)
        if len(self._win_offers) >= self.window:
            cur = self._win_offers
            if self._prev_window is not None:
                self._compare(self._prev_window, cur, state.relative_time)
            self._prev_window = cur
            self._win_offers = []
        self._rebuild_opponent_ufun()

    def _compare(self, prev, cur, t):
        est = self.private_info.get("opponent_ufun")
        if est is None:
            return
        u_prev = sum(float(est(o)) for o in prev) / len(prev)
        u_cur = sum(float(est(o)) for o in cur) / len(cur)
        conceded = u_cur < u_prev
        same = []
        for idx, vals in enumerate(self._issue_values):
            if not vals:
                same.append(False)
                continue
            a = [sum(1 for o in prev if o[idx] == v) for v in vals]
            b = [sum(1 for o in cur if o[idx] == v) for v in vals]
            cols = [i for i in range(len(vals)) if a[i] + b[i] > 0]
            if len(cols) <= 1:
                same.append(True)
                continue
            try:
                p = chi2_contingency([[a[i] for i in cols], [b[i] for i in cols]])[1]
            except ValueError:
                p = 1.0
            same.append(p > self.p_same)
        if conceded and any(same) and not all(same):
            bonus = self.alpha * (1.0 - t ** self.beta)
            for idx, s in enumerate(same):
                if s:
                    self._raw_w[idx] += bonus

    def _rebuild_opponent_ufun(self):
        if not hasattr(self, "_raw_w"):
            return super()._rebuild_opponent_ufun()
        values, names, raw = {}, [], []
        for idx, issue in enumerate(self._issues):
            vals = self._issue_values[idx]
            if not vals:
                continue
            counts = self._counts[idx]
            sc = {v: (1.0 + counts.get(v, 0.0)) ** self.gamma for v in vals}
            mx = max(sc.values())
            values[issue.name] = TableFun({v: sc[v] / mx for v in vals})
            names.append(issue.name)
            raw.append(self._raw_w[idx])
        if not values:
            return
        tot = sum(raw)
        weights = {n: r / tot for n, r in zip(names, raw)}
        self.private_info["opponent_ufun"] = LinearAdditiveUtilityFunction(
            values=values, weights=weights, outcome_space=self.nmi.outcome_space)


# ---------------- C6, conceal only on ties ----------------
class C6ConcealTies(SBDANLPatient):
    kappa: float = 0.05

    def _select_concealing(self, outs):
        ou = self.opponent_ufun
        ov = [float(ou(o)) for o in outs] if ou is not None else [0.0] * len(outs)
        lo, rng = min(ov), (max(ov) - min(ov)) or 1.0
        agree = [(v - lo) / rng for v in ov]
        top = max(agree)
        near = [i for i in range(len(outs)) if agree[i] >= top - self.kappa]
        expo = {i: sum(self._self_counts[k].get(outs[i][k], 0.0) for k in range(len(outs[i]))) for i in near}
        i_best = min(near, key=lambda i: (expo[i], -agree[i], random.random()))
        return outs[i_best]


# ---------------- combinations and follow ups ----------------
class E50(SBDANLPatient): e_concession = 50.0
class Win99E40(Tunable):
    late_start = 0.99
    e_concession = 40.0
class Win99E40C5(C5Window):
    e_concession = 40.0
    late_start = 0.99

    def acceptance_strategy(self, state):
        return Tunable.acceptance_strategy(self, state)

    def _accept_threshold(self, state):
        return self._base(state.relative_time) - self.accept_margin
class Win99E30(Tunable):
    late_start = 0.99
    e_concession = 30.0


# copies used as opponents (different names so they don't clash with our agents)
class OppPatient(SBDANLPatient): pass
class OppWin99E30(Win99E30): pass
class OppWin99E40(Win99E40): pass
class OppSBDANL(SBDANL): pass


# ---------------- offer the opponent's best offer back near the end ----------------
class _OfferBackMixin:
    """Remember the opponent's best offer itself. After offer_back_start, if that offer is
    worth more to us than the bid we were about to send (and more than walking away),
    send it back to them instead."""
    offer_back_start: float = 0.97

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        self._best_offer = None
        self._best_offer_u = float("-inf")

    def acceptance_strategy(self, state):
        offer = state.current_offer
        if offer is not None:
            u = self._norm(float(self.ufun(offer)))
            if u > getattr(self, "_best_offer_u", float("-inf")):
                self._best_offer_u = u
                self._best_offer = offer
        return super().acceptance_strategy(state)

    def concealing_bidding_strategy(self, state):
        bid = super().concealing_bidding_strategy(state)
        best = getattr(self, "_best_offer", None)
        if best is None or state.relative_time <= self.offer_back_start:
            return bid
        bid_u = self._norm(float(self.ufun(bid))) if bid is not None else float("-inf")
        if self._best_offer_u > max(bid_u, self._rv_norm):
            return best
        return bid


class OfferBackC1(_OfferBackMixin, SBDANLPatient):
    pass


class OfferBackE30W99(_OfferBackMixin, Win99E30):
    pass


class OppOfferBackE30W99(OfferBackE30W99):
    pass
