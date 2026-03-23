"""
Market participants — closure-based, no classes at all.

Paradigm difference vs original:
  Original:  Class inheritance hierarchy (NoiseAgent, ExecutionAgent, RLAgent, ...)
             with 8 separate classes and implicit duck-typed interface.
  rewrite/:  Identical to original.
  Here:      ZERO CLASSES. Each participant is a NamedTuple of closures.
             State is captured in mutable dicts inside the closure scope.
"""
from __future__ import annotations
from typing import NamedTuple, Callable
import numpy as np

from rewrite_v2.core.types import (
    BID, ASK, LIMIT, MARKET, CANCEL_LEVEL,
    ORDER_DTYPE, FILL_DTYPE, FILL_PASSIVE, FILL_MARKET,
)
from rewrite_v2.core import orderbook as ob


# ==============================================================
# Agent "type" — a NamedTuple of closures, NOT a class
# ==============================================================

class Agent(NamedTuple):
    """A market participant is just a bundle of functions."""
    id: str
    wake_times: Callable[[float, float, np.random.Generator], np.ndarray]
    act: Callable[[np.ndarray, float, np.random.Generator], np.ndarray]
    on_fill: Callable[[list], None]
    reset: Callable[[], None]


# ==============================================================
# Execution tracker — a plain dict + helper functions
# ==============================================================

def make_tracker(target_volume: float) -> dict:
    return {
        'target': target_volume,
        'filled': 0.0,
        'cash': 0.0,
        'ref_price': 0.0,
    }


def tracker_remaining(t: dict) -> float:
    return t['target'] - t['filled']


def tracker_is_done(t: dict) -> bool:
    return tracker_remaining(t) <= 1e-9


def tracker_reward(t: dict) -> float:
    if t['target'] == 0:
        return 0.0
    return (t['cash'] - t['target'] * t['ref_price']) / t['target']


def tracker_record(t: dict, price: float, volume: float):
    t['filled'] += volume
    t['cash'] += price * volume


def tracker_reset(t: dict, ref_price: float):
    t['filled'] = 0.0
    t['cash'] = 0.0
    t['ref_price'] = ref_price


# ==============================================================
# Noise trader
# ==============================================================

def make_noise_trader(intensity: float, n_levels: int,
                      terminal_time: float,
                      limit_prob: float = 0.6,
                      market_prob: float = 0.15,
                      volume_mean: float = 5.0,
                      volume_std: float = 2.0,
                      volume_min: float = 1.0,
                      volume_max: float = 200.0) -> Agent:
    """Create a noise trader via closures."""
    _cfg = {
        'intensity': intensity, 'n_levels': n_levels,
        'limit_prob': limit_prob, 'market_prob': market_prob,
        'cancel_prob': 1.0 - limit_prob - market_prob,
        'volume_mean': volume_mean, 'volume_std': volume_std,
        'volume_min': volume_min, 'volume_max': volume_max,
    }

    def wake_times(t_start: float, t_end: float, rng: np.random.Generator) -> np.ndarray:
        n_expected = _cfg['intensity'] * (t_end - t_start)
        n_events = rng.poisson(n_expected)
        if n_events == 0:
            return np.array([], dtype=np.float64)
        times = rng.uniform(t_start, t_end, size=n_events)
        times.sort()
        return times

    def _sample_volume(rng: np.random.Generator) -> float:
        v = rng.lognormal(mean=np.log(_cfg['volume_mean']), sigma=_cfg['volume_std'] / _cfg['volume_mean'])
        return float(np.clip(v, _cfg['volume_min'], _cfg['volume_max']))

    def act(book_snap: np.ndarray, time: float, rng: np.random.Generator) -> np.ndarray:
        # Extract mid price from snapshot (second to last element)
        mid = book_snap[-2] if len(book_snap) > 2 else 50.0
        if mid <= 0:
            mid = 50.0

        roll = rng.random()
        order = np.zeros(1, dtype=ORDER_DTYPE)
        order[0]['agent_id'] = 'noise'
        order[0]['time'] = time

        if roll < _cfg['limit_prob']:
            # Limit order
            side = BID if rng.random() < 0.5 else ASK
            level_offset = rng.integers(0, _cfg['n_levels'])
            if side == BID:
                price = mid - level_offset - 1
            else:
                price = mid + level_offset + 1
            volume = _sample_volume(rng)
            order[0]['kind'] = LIMIT
            order[0]['side'] = side
            order[0]['price'] = price
            order[0]['volume'] = volume
            order[0]['order_id'] = -1
        elif roll < _cfg['limit_prob'] + _cfg['market_prob']:
            # Market order
            side = BID if rng.random() < 0.5 else ASK
            volume = _sample_volume(rng)
            order[0]['kind'] = MARKET
            order[0]['side'] = side
            order[0]['price'] = 0.0
            order[0]['volume'] = volume
            order[0]['order_id'] = -1
        else:
            # Cancel at level
            side = BID if rng.random() < 0.5 else ASK
            level_offset = rng.integers(0, _cfg['n_levels'])
            if side == BID:
                price = mid - level_offset - 1
            else:
                price = mid + level_offset + 1
            volume = _sample_volume(rng) * 0.5
            order[0]['kind'] = CANCEL_LEVEL
            order[0]['side'] = side
            order[0]['price'] = price
            order[0]['volume'] = volume
            order[0]['order_id'] = -1

        return order

    def on_fill(fills: list) -> None:
        pass

    def reset() -> None:
        pass

    return Agent(id="noise", wake_times=wake_times, act=act,
                 on_fill=on_fill, reset=reset)


# ==============================================================
# Informed trader
# ==============================================================

def make_informed_trader(direction: int, aggression: float,
                         time_delta: float, volume: float = 2.0) -> Agent:
    _cfg = {'direction': direction, 'aggression': aggression,
            'time_delta': time_delta, 'volume': volume}

    def wake_times(t_start: float, t_end: float, rng: np.random.Generator) -> np.ndarray:
        times = np.arange(t_start + _cfg['time_delta'], t_end, _cfg['time_delta'])
        return times

    def act(book_snap: np.ndarray, time: float, rng: np.random.Generator) -> np.ndarray:
        mid = book_snap[-2] if len(book_snap) > 2 else 50.0
        if mid <= 0:
            mid = 50.0

        order = np.zeros(1, dtype=ORDER_DTYPE)
        order[0]['agent_id'] = 'informed'
        order[0]['time'] = time
        order[0]['volume'] = _cfg['volume']

        side = BID if _cfg['direction'] > 0 else ASK

        if rng.random() < _cfg['aggression']:
            order[0]['kind'] = MARKET
            order[0]['side'] = side
        else:
            order[0]['kind'] = LIMIT
            order[0]['side'] = side
            if side == BID:
                order[0]['price'] = mid - 1
            else:
                order[0]['price'] = mid + 1
        order[0]['order_id'] = -1
        return order

    def on_fill(fills: list) -> None:
        pass

    def reset() -> None:
        pass

    return Agent(id="informed", wake_times=wake_times, act=act,
                 on_fill=on_fill, reset=reset)


# ==============================================================
# Benchmark: Market executor (all-at-once market order)
# ==============================================================

def make_market_executor(target_volume: float, execute_time: float = 0.0) -> Agent:
    """Immediately execute entire volume as a market order.

    This is the MarketAgent benchmark from the original.
    """
    _tracker = make_tracker(target_volume)
    _cfg = {'execute_time': execute_time, 'executed': False}

    def wake_times(t_start: float, t_end: float, rng: np.random.Generator) -> np.ndarray:
        return np.array([t_start + _cfg['execute_time'] + 1e-6])

    def act(book_snap: np.ndarray, time: float, rng: np.random.Generator) -> np.ndarray:
        if _cfg['executed'] or tracker_is_done(_tracker):
            return np.zeros(0, dtype=ORDER_DTYPE)
        _cfg['executed'] = True
        order = np.zeros(1, dtype=ORDER_DTYPE)
        order[0]['kind'] = MARKET
        order[0]['side'] = BID  # buying
        order[0]['agent_id'] = 'market_exec'
        order[0]['time'] = time
        order[0]['volume'] = tracker_remaining(_tracker)
        order[0]['order_id'] = -1
        return order

    def on_fill(fills: list) -> None:
        for f in fills:
            if f.get('agent_id') == 'market_exec' and f.get('kind') == FILL_MARKET:
                tracker_record(_tracker, f.get('price', 0), f.get('filled_vol', 0))

    def reset() -> None:
        tracker_reset(_tracker, ref_price=0.0)
        _cfg['executed'] = False

    return Agent(id="market_exec", wake_times=wake_times, act=act,
                 on_fill=on_fill, reset=reset)


# ==============================================================
# Benchmark: Submit-and-Leave (post limit order at best, wait)
# ==============================================================

def make_submit_leave_executor(target_volume: float,
                               submit_time: float = 0.0) -> Agent:
    """Post a limit order at best bid, leave until terminal time.

    This is the SubmitAndLeaveAgent benchmark from the original.
    """
    _tracker = make_tracker(target_volume)
    _state = {'submitted': False, 'order_id': -1}

    def wake_times(t_start: float, t_end: float, rng: np.random.Generator) -> np.ndarray:
        return np.array([t_start + submit_time + 1e-6])

    def act(book_snap: np.ndarray, time: float, rng: np.random.Generator) -> np.ndarray:
        if _state['submitted'] or tracker_is_done(_tracker):
            return np.zeros(0, dtype=ORDER_DTYPE)
        _state['submitted'] = True

        # Place limit at best bid price (from snapshot: first element)
        best_bid_price = book_snap[0] if len(book_snap) > 0 and book_snap[0] > 0 else 49.0

        order = np.zeros(1, dtype=ORDER_DTYPE)
        order[0]['kind'] = LIMIT
        order[0]['side'] = BID
        order[0]['agent_id'] = 'sl_exec'
        order[0]['time'] = time
        order[0]['price'] = best_bid_price
        order[0]['volume'] = tracker_remaining(_tracker)
        order[0]['order_id'] = -1
        return order

    def on_fill(fills: list) -> None:
        for f in fills:
            aid = f.get('agent_id', '')
            if aid == 'sl_exec' and f.get('kind') == FILL_PASSIVE:
                tracker_record(_tracker, f.get('price', 0), f.get('filled_vol', 0))

    def reset() -> None:
        tracker_reset(_tracker, ref_price=0.0)
        _state['submitted'] = False
        _state['order_id'] = -1

    return Agent(id="sl_exec", wake_times=wake_times, act=act,
                 on_fill=on_fill, reset=reset)


# ==============================================================
# TWAP executor
# ==============================================================

def make_twap_executor(target_volume: float, time_delta: float,
                       terminal_time: float,
                       use_limits: bool = False) -> Agent:
    """Time-Weighted Average Price — splits volume evenly over time."""
    _tracker = make_tracker(target_volume)
    _cfg = {'time_delta': time_delta, 'use_limits': use_limits,
            'terminal_time': terminal_time}

    def wake_times(t_start: float, t_end: float, rng: np.random.Generator) -> np.ndarray:
        return np.arange(t_start + _cfg['time_delta'], t_end, _cfg['time_delta'])

    def act(book_snap: np.ndarray, time: float, rng: np.random.Generator) -> np.ndarray:
        if tracker_is_done(_tracker):
            return np.zeros(0, dtype=ORDER_DTYPE)

        remaining_time = _cfg['terminal_time'] - time
        n_remaining_slices = max(1, int(remaining_time / _cfg['time_delta']))
        slice_vol = tracker_remaining(_tracker) / n_remaining_slices
        slice_vol = max(slice_vol, 0.01)

        order = np.zeros(1, dtype=ORDER_DTYPE)
        order[0]['agent_id'] = 'twap'
        order[0]['time'] = time
        order[0]['volume'] = slice_vol

        if _cfg['use_limits']:
            best_bid_price = book_snap[0] if len(book_snap) > 0 and book_snap[0] > 0 else 49.0
            order[0]['kind'] = LIMIT
            order[0]['side'] = BID
            order[0]['price'] = best_bid_price
        else:
            order[0]['kind'] = MARKET
            order[0]['side'] = BID
        order[0]['order_id'] = -1
        return order

    def on_fill(fills: list) -> None:
        for f in fills:
            aid = f.get('agent_id', '')
            if aid == 'twap':
                kind = f.get('kind')
                if kind == FILL_MARKET:
                    tracker_record(_tracker, f.get('price', 0), f.get('filled_vol', 0))
                elif kind == FILL_PASSIVE:
                    tracker_record(_tracker, f.get('price', 0), f.get('filled_vol', 0))

    def reset() -> None:
        tracker_reset(_tracker, ref_price=0.0)

    return Agent(id="twap", wake_times=wake_times, act=act,
                 on_fill=on_fill, reset=reset)


# ==============================================================
# RL executor
# ==============================================================

def make_rl_executor(target_volume: float, time_delta: float,
                     n_levels: int = 5) -> tuple[Agent, dict]:
    """RL-controlled executor. Returns (Agent, shared_state).

    shared_state['action']   — set by env before each step
    shared_state['tracker']  — read by env for reward/done
    shared_state['n_levels'] — read by env for action space size
    shared_state['open_orders'] — track order ids for queue position obs
    """
    _tracker = make_tracker(target_volume)
    _shared = {
        'action': None,
        'tracker': _tracker,
        'n_levels': n_levels,
        'time_delta': time_delta,
        'open_orders': [],  # list of order_ids currently on book
    }

    def wake_times(t_start: float, t_end: float, rng: np.random.Generator) -> np.ndarray:
        return np.arange(t_start + time_delta, t_end, time_delta)

    def act(book_snap: np.ndarray, time: float, rng: np.random.Generator) -> np.ndarray:
        a = _shared['action']
        if a is None or tracker_is_done(_tracker):
            return np.zeros(0, dtype=ORDER_DTYPE)

        remaining = tracker_remaining(_tracker)
        if remaining <= 1e-9:
            return np.zeros(0, dtype=ORDER_DTYPE)

        # Determine slice volume (distribute remaining evenly)
        vol = min(remaining, remaining * 0.2)  # at most 20% per step
        vol = max(vol, 0.01)

        order = np.zeros(1, dtype=ORDER_DTYPE)
        order[0]['agent_id'] = 'rl'
        order[0]['time'] = time
        order[0]['volume'] = vol
        order[0]['order_id'] = -1

        n = n_levels
        if a == 0:
            # Market order
            order[0]['kind'] = MARKET
            order[0]['side'] = BID
        elif 1 <= a <= n:
            # Limit at level `a` from best ask
            # best ask is at index n_levels*2 in snapshot
            mid = book_snap[-2] if len(book_snap) > 2 else 50.0
            if mid <= 0:
                mid = 50.0
            price = mid - a  # place below mid (buy side)
            order[0]['kind'] = LIMIT
            order[0]['side'] = BID
            order[0]['price'] = price
        else:
            # Hold — no order
            return np.zeros(0, dtype=ORDER_DTYPE)

        return order

    def on_fill(fills: list) -> None:
        for f in fills:
            aid = f.get('agent_id', '')
            if aid == 'rl':
                kind = f.get('kind')
                if kind == FILL_MARKET:
                    tracker_record(_tracker, f.get('price', 0), f.get('filled_vol', 0))
                elif kind == FILL_PASSIVE:
                    tracker_record(_tracker, f.get('price', 0), f.get('filled_vol', 0))

    def reset() -> None:
        tracker_reset(_tracker, ref_price=0.0)
        _shared['action'] = None
        _shared['open_orders'] = []

    agent = Agent(id="rl", wake_times=wake_times, act=act,
                  on_fill=on_fill, reset=reset)
    return agent, _shared
