"""SBDANL with just one change, its last moment acceptance is stricter.

before, after t > 0.97 it would take any offer above its reservation value.
now, after t > 0.97 it only takes offers about as good as the best one this opponent has
already made, give or take a small tolerance. and on its very last chance to answer it still
takes anything above the reservation value, like before.
everything else stays the same. same bidding, same opponent model, same normal acceptance rule.
"""
from team_22290.sbdanl import SBDANL


class SBDANLPatient(SBDANL):
    late_tolerance: float = 0.02   # how far below the best offer we've seen a late offer can be and still get accepted (normalized utility)

    def on_preferences_changed(self, changes):
        super().on_preferences_changed(changes)
        self._best_seen = float("-inf")

    def acceptance_strategy(self, state):
        offer = state.current_offer
        if offer is None:
            return False
        u = self._norm(float(self.ufun(offer)))
        self._best_seen = max(getattr(self, "_best_seen", float("-inf")), u)
        if u <= self._rv_norm:
            return False
        t = state.relative_time
        if u >= self._base(t) - self.accept_margin:                       # same as before
            return True
        n_steps = self.nmi.n_steps or 100
        if state.step >= n_steps - 1:                                     # very last chance, works like before
            return True
        if t > 0.97 and u >= self._best_seen - self.late_tolerance:       # this is the change
            return True
        return False
