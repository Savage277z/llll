from __future__ import annotations
import math
from orderbook_pm_challenge.strategy import BaseStrategy
from orderbook_pm_challenge.types import CancelAll, PlaceOrder, Side, StepState

_S2PI = 2.5066282746310002
_INV_SQRT2 = 0.7071067811865476

def _phi(x):
    return math.exp(-0.5 * x * x) / _S2PI

def _Phi(x):
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT2))

def _Phi_inv(p):
    if p <= 1e-10:
        return -6.0
    if p >= 1 - 1e-10:
        return 6.0
    if p < 0.5:
        return -_Phi_inv(1.0 - p)
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    return t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / \
               (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t)


class Strategy(BaseStrategy):
    def __init__(self):
        self.prev_cb = None
        self.prev_ca = None
        self.vol_ewma = 0.0
        self.total_steps = None
        self.cooldown = 0
        self.p_position = 0.5
        self.arb_streak = 0
        self.step_count = 0
        self.jump_sq_sum = 0.0
        self.jump_count = 0
        self.consec_buy_only = 0
        self.consec_sell_only = 0

    def on_step(self, state: StepState):
        actions = [CancelAll()]
        cb = state.competitor_best_bid_ticks
        ca = state.competitor_best_ask_ticks
        H = state.steps_remaining

        if self.total_steps is None:
            self.total_steps = H

        if cb is None or ca is None or H < 5:
            return actions

        spread = ca - cb
        self.step_count += 1

        if spread < 2:
            self.prev_cb = cb
            self.prev_ca = ca
            return actions

        mid = (cb + ca) / 2.0

        if self.prev_cb is not None and self.prev_ca is not None:
            prev_mid = (self.prev_cb + self.prev_ca) / 2.0
            mid_move = abs(mid - prev_mid)
            self.vol_ewma = 0.85 * self.vol_ewma + 0.15 * mid_move

            ca_d = ca - self.prev_ca
            cb_d = cb - self.prev_cb

            if mid_move >= 1.5:
                self.jump_count += 1
                self.jump_sq_sum += (mid_move / 100.0) ** 2

            if ca_d > 0:
                self.p_position = min(0.93, self.p_position + 0.14 * ca_d)
            if cb_d < 0:
                self.p_position = max(0.07, self.p_position + 0.14 * cb_d)
            if ca_d <= 0 and cb_d >= 0:
                self.p_position = 0.6 * self.p_position + 0.4 * 0.5

            if mid_move >= 3.0:
                self.cooldown = min(8, max(2, int(mid_move * 0.7)))
                self.p_position = 0.5

        self.prev_cb = cb
        self.prev_ca = ca

        if self.cooldown > 0:
            self.cooldown -= 1
            return actions

        bf = state.buy_filled_quantity
        sf = state.sell_filled_quantity
        if bf > 0 and sf == 0:
            self.p_position = max(0.07, self.p_position - 0.07)
            self.consec_buy_only += 1
            self.consec_sell_only = 0
            self.arb_streak += 1
        elif sf > 0 and bf == 0:
            self.p_position = min(0.93, self.p_position + 0.07)
            self.consec_sell_only += 1
            self.consec_buy_only = 0
            self.arb_streak += 1
        elif bf > 0 and sf > 0:
            self.arb_streak = 0
            self.consec_buy_only = 0
            self.consec_sell_only = 0
        else:
            self.arb_streak = max(0, self.arb_streak - 1)
            self.consec_buy_only = max(0, self.consec_buy_only - 1)
            self.consec_sell_only = max(0, self.consec_sell_only - 1)

        if self.arb_streak >= 4:
            self.arb_streak = 0
            self.cooldown = 2
            return actions

        self.p_position = max(0.07, min(0.93, self.p_position))

        p_est = (cb + self.p_position * spread) / 100.0
        p_est = max(0.02, min(0.98, p_est))

        sigma = 0.02
        if self.step_count > 80 and self.jump_count > 0:
            est_ji = self.jump_count / self.step_count
            est_js2 = self.jump_sq_sum / self.jump_count
        else:
            est_ji = 0.0015
            est_js2 = 0.16

        rv = max(1e-8, H * (sigma * sigma + est_ji * est_js2))
        z_p = _Phi_inv(p_est)
        sigma_step = math.sqrt(sigma * sigma + est_ji * est_js2)
        sigma_p = _phi(z_p) / max(1e-8, math.sqrt(rv)) * sigma_step
        sigma_ticks = sigma_p * 100.0

        ni = state.yes_inventory - state.no_inventory
        frac = H / max(1, self.total_steps)

        if frac < 0.012:
            return actions

        bid1 = cb + 1
        ask1 = ca - 1
        if bid1 >= ask1:
            return actions

        bid_price = bid1 / 100.0
        ask_price = ask1 / 100.0
        bid_edge = p_est - bid_price
        ask_edge = ask_price - p_est

        sp = max(1e-8, sigma_p)
        bid_arb = _Phi((bid_price - p_est) / sp)
        ask_arb = _Phi((p_est - ask_price) / sp)

        bid_edge_s = bid_edge / sp if bid_edge > 0 else -1.0
        ask_edge_s = ask_edge / sp if ask_edge > 0 else -1.0

        bid_arb_cost = max(abs(bid_edge), sp * 0.25) + sp * 0.2
        ask_arb_cost = max(abs(ask_edge), sp * 0.25) + sp * 0.2

        retail_rate = 0.10
        bid_ev = max(0, bid_edge) * (1 - bid_arb) * retail_rate - bid_arb * bid_arb_cost
        ask_ev = max(0, ask_edge) * (1 - ask_arb) * retail_rate - ask_arb * ask_arb_cost

        quote_bid = bid_edge > 0.002 and bid_ev > -0.0005
        quote_ask = ask_edge > 0.002 and ask_ev > -0.0005

        if not quote_bid and not quote_ask:
            return actions

        def edge_sigma_size(es):
            if es > 3.0:
                return 80.0
            if es > 2.5:
                return 65.0
            if es > 2.0:
                return 50.0
            if es > 1.5:
                return 35.0
            if es > 1.0:
                return 22.0
            if es > 0.5:
                return 12.0
            if es > 0.2:
                return 6.0
            return 2.0

        qty_bid = edge_sigma_size(bid_edge_s) if quote_bid else 0.0
        qty_ask = edge_sigma_size(ask_edge_s) if quote_ask else 0.0

        if spread >= 6:
            qty_bid *= 1.3
            qty_ask *= 1.3
        elif spread >= 4:
            qty_bid *= 1.15
            qty_ask *= 1.15

        if frac < 0.03:
            qty_bid *= 0.1
            qty_ask *= 0.1
        elif frac < 0.06:
            qty_bid *= 0.25
            qty_ask *= 0.25
        elif frac < 0.10:
            qty_bid *= 0.45
            qty_ask *= 0.45

        if abs(ni) > 35:
            inv_pen = max(0.08, 1.0 - (abs(ni) - 35) / 120.0)
            qty_bid *= inv_pen
            qty_ask *= inv_pen

        if self.vol_ewma > 1.2:
            qty_bid *= 0.2
            qty_ask *= 0.2
        elif self.vol_ewma > 0.8:
            qty_bid *= 0.5
            qty_ask *= 0.5

        if bid_arb > 0.35:
            qty_bid *= 0.08
        elif bid_arb > 0.20:
            qty_bid *= 0.25
        elif bid_arb > 0.10:
            qty_bid *= 0.5

        if ask_arb > 0.35:
            qty_ask *= 0.08
        elif ask_arb > 0.20:
            qty_ask *= 0.25
        elif ask_arb > 0.10:
            qty_ask *= 0.5

        if self.consec_buy_only >= 3:
            qty_bid *= 0.3
        if self.consec_sell_only >= 3:
            qty_ask *= 0.3

        if ni > 20:
            qty_bid *= max(0.12, 1.0 - ni / 80.0)
            qty_ask *= min(2.2, 1.0 + ni / 160.0)
        elif ni < -20:
            qty_ask *= max(0.12, 1.0 + ni / 80.0)
            qty_bid *= min(2.2, 1.0 - ni / 160.0)

        if abs(ni) > 25:
            inv_adj = int(round(-ni * 0.005))
            bt = max(cb + 1, min(int(mid), bid1 + inv_adj))
            at = min(ca - 1, max(int(mid) + 1, ask1 + inv_adj))
            if bt < at:
                bid1 = bt
                ask1 = at

        can_bid = ni < 85
        can_ask = ni > -85
        free = state.free_cash

        if can_bid and qty_bid >= 0.01:
            cost = (bid1 / 100.0) * qty_bid
            if cost > free * 0.45:
                qty_bid = (free * 0.45) / max(0.01, bid1 / 100.0)
            qty_bid = int(qty_bid * 100) / 100.0
            if qty_bid >= 0.01 and 1 <= bid1 <= 99:
                actions.append(PlaceOrder(side=Side.BUY, price_ticks=bid1, quantity=qty_bid))
                free -= (bid1 / 100.0) * qty_bid

        if can_ask and qty_ask >= 0.01:
            ap = ask1 / 100.0
            covered = max(0.0, state.yes_inventory)
            uncov = max(0.0, qty_ask - covered)
            cost = (1.0 - ap) * uncov
            if cost > free * 0.45:
                qty_ask = covered + (free * 0.45) / max(0.01, 1.0 - ap)
            qty_ask = int(qty_ask * 100) / 100.0
            if qty_ask >= 0.01 and 1 <= ask1 <= 99:
                actions.append(PlaceOrder(side=Side.SELL, price_ticks=ask1, quantity=qty_ask))

        return actions
