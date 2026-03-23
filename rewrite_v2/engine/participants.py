"""
Market participants — closure-based, no classes at all.

Paradigm difference vs original:
  Original:  Class inheritance hierarchy (NoiseAgent, ExecutionAgent, RLAgent, ...)
             with 8 separate classes and implicit duck-typed interface.
  rewrite/:  Identical to original.
  Here:      ZERO CLASSES. Each participant is a NamedTuple of closures.
             State is captured in mutable dicts inside the closure scope.
             This is a functional / closure-oriented design.

  A participant is:
    Agent = NamedTuple('Agent', id, wake_times, act, on_fill, reset)
  where each field is a plain function (closure).
"""
from __future__ import annotations
from typing import NamedTuple, Callable
import numpy as np

from rewrite_v2.core.types import (
    BID, ASK, LIMIT, MARKET, CANCEL_LEVEL,
    ORDER_DTYPE, FILL_DTYPE,
)


# ==============================================================
# Agent "type" — a NamedTuple of closures, NOT a class
# ==============================================================

class Agent(NamedTuple):
    """A market participant is just a bundle of functions.

    Paradigm difference: original defines behavior via methods on a class.
    Here behavior is in closures that close over a mutable state dict.
    """
    id: str
    wake_times: Callable[[float, float, np.random.Generator], np.ndarray]
    # wake_times(t_start, t_end, rng) -> sorted 1D array of wake times

    act: Callable[[np.ndarray, float, np.random.Generator], np.ndarray]
    # act(book_snapshot, time, rng) -> structured array of Order rows

    on_fill: Callable[[list], None]
    # on_fill(fills) -> None, update internal state

    reset: Callable[[], None]
    # reset() -> None


# ==============================================================
# Execution tracker — a plain dict + helper functions, NOT a class
# ==============================================================

def make_tracker(target_volume: float) -> dict:
    """Create an execution progress tracker as a mutable dict."""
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
    """Per-lot cost vs reference."""
    if t['target'] == 0:
        return 0.0
    # TODO: (cash - target * ref_price) / target
    raise NotImplementedError("TODO")


def tracker_record(t: dict, price: float, volume: float):
    """Record a fill."""
    # TODO: t['filled'] += volume; t['cash'] += price * volume
    raise NotImplementedError("TODO")


def tracker_reset(t: dict, ref_price: float):
    """Reset for a new episode."""
    # TODO: zero out filled/cash, set ref_price
    raise NotImplementedError("TODO")


# ==============================================================
# Factory functions — each returns an Agent (NamedTuple of closures)
# ==============================================================

def make_noise_trader(intensity: float, n_levels: int,
                      terminal_time: float,
                      limit_prob: float = 0.6,
                      market_prob: float = 0.15) -> Agent:
    """Create a noise trader via closures.

    Internal state is captured in `_state` dict inside this function scope.
    The returned Agent's closures read/write `_state` — no class needed.
    """
    _state = {
        'intensity': intensity,
        'n_levels': n_levels,
        'limit_prob': limit_prob,
        'market_prob': market_prob,
        'cancel_prob': 1.0 - limit_prob - market_prob,
    }

    def wake_times(t_start: float, t_end: float, rng: np.random.Generator) -> np.ndarray:
        """Generate Poisson arrival times as a sorted numpy array.

        Paradigm difference: original generates one event at a time via
        initial_event() + new_event() chain. Here we batch-generate ALL
        wake times up front as a numpy array — vectorized, no Python loop.
        """
        # TODO:
        #   n_expected = intensity * (t_end - t_start)
        #   n_events = rng.poisson(n_expected)
        #   times = rng.uniform(t_start, t_end, size=n_events)
        #   times.sort()
        #   return times
        raise NotImplementedError("TODO")

    def act(book_snap: np.ndarray, time: float, rng: np.random.Generator) -> np.ndarray:
        """Sample one order: limit, market, or cancel.

        Returns a 1-row structured array of ORDER_DTYPE.

        Paradigm difference: original returns a list of Order objects.
        Here we return a numpy structured array — stays in array-land.
        """
        # TODO:
        #   roll = rng.random()
        #   if roll < _state['limit_prob']:    -> make limit order row
        #   elif roll < limit_prob + market_prob: -> make market order row
        #   else:                                 -> make cancel_level order row
        #   return np.array([row], dtype=ORDER_DTYPE)
        raise NotImplementedError("TODO")

    def on_fill(fills: list) -> None:
        pass  # noise trader ignores fills

    def reset() -> None:
        pass  # stateless

    return Agent(id="noise", wake_times=wake_times, act=act,
                 on_fill=on_fill, reset=reset)


def make_informed_trader(direction: int, aggression: float,
                         time_delta: float, volume: float = 2.0) -> Agent:
    """Directional informed trader — closure-based."""

    _state = {'direction': direction, 'aggression': aggression,
              'time_delta': time_delta, 'volume': volume}

    def wake_times(t_start: float, t_end: float, rng: np.random.Generator) -> np.ndarray:
        """Fixed interval."""
        # TODO: np.arange(t_start + time_delta, t_end, time_delta)
        raise NotImplementedError("TODO")

    def act(book_snap: np.ndarray, time: float, rng: np.random.Generator) -> np.ndarray:
        """Place directional order."""
        # TODO: if direction > 0, buy (BID); if aggressive, market order else limit
        raise NotImplementedError("TODO")

    def on_fill(fills: list) -> None:
        pass

    def reset() -> None:
        pass

    return Agent(id="informed", wake_times=wake_times, act=act,
                 on_fill=on_fill, reset=reset)


def make_twap_executor(target_volume: float, time_delta: float,
                       use_limits: bool = False) -> Agent:
    """TWAP execution agent — closure capturing an execution tracker dict."""

    _tracker = make_tracker(target_volume)
    _cfg = {'time_delta': time_delta, 'use_limits': use_limits}

    def wake_times(t_start: float, t_end: float, rng: np.random.Generator) -> np.ndarray:
        # TODO: evenly spaced
        raise NotImplementedError("TODO")

    def act(book_snap: np.ndarray, time: float, rng: np.random.Generator) -> np.ndarray:
        """Submit a TWAP slice."""
        # TODO: compute slice_vol = remaining / n_remaining_slices
        #       if use_limits: limit order at best bid
        #       else: market order
        raise NotImplementedError("TODO")

    def on_fill(fills: list) -> None:
        # TODO: for each fill, tracker_record(_tracker, price, vol)
        raise NotImplementedError("TODO")

    def reset() -> None:
        tracker_reset(_tracker, ref_price=0.0)

    return Agent(id="twap", wake_times=wake_times, act=act,
                 on_fill=on_fill, reset=reset)


def make_rl_executor(target_volume: float, time_delta: float,
                     n_levels: int = 5) -> tuple[Agent, dict]:
    """RL-controlled executor. Returns (Agent, shared_state).

    shared_state is a mutable dict that the Gym env reads/writes:
      shared_state['action']   — set by env before each step
      shared_state['tracker']  — read by env for reward/done
      shared_state['n_levels'] — read by env for action space size

    Paradigm difference: original RLAgent is a class with get_observation(),
    generate_order(), etc. Here the RL agent is a closure, and the gym env
    communicates with it through a shared mutable dict (explicit state pipe).
    """
    _tracker = make_tracker(target_volume)
    _shared = {
        'action': None,     # int: set by env
        'tracker': _tracker,
        'n_levels': n_levels,
        'time_delta': time_delta,
    }

    def wake_times(t_start: float, t_end: float, rng: np.random.Generator) -> np.ndarray:
        # TODO: np.arange(t_start + time_delta, t_end, time_delta)
        raise NotImplementedError("TODO")

    def act(book_snap: np.ndarray, time: float, rng: np.random.Generator) -> np.ndarray:
        """Convert discrete action integer to an order.

        0           -> market order
        1..n_levels -> limit at level i from best
        n_levels+1  -> hold (return empty array)
        """
        # TODO:
        #   a = _shared['action']
        #   if a is None or tracker_is_done(_tracker): return empty
        #   if a == 0: market order
        #   elif a <= n_levels: limit order at level a
        #   else: empty (hold)
        raise NotImplementedError("TODO")

    def on_fill(fills: list) -> None:
        # TODO: tracker_record(_tracker, ...)
        raise NotImplementedError("TODO")

    def reset() -> None:
        tracker_reset(_tracker, ref_price=0.0)
        _shared['action'] = None

    agent = Agent(id="rl", wake_times=wake_times, act=act,
                  on_fill=on_fill, reset=reset)
    return agent, _shared
