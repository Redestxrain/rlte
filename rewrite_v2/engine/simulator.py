"""
Generator-based simulation — coroutine pattern, no class.

Paradigm difference vs original:
  Original:  Market class with event-driven heapq priority queue.
  Here:      NO CLASS. The simulator is a Python generator function.
             yield pauses, .send(action) feeds the RL action back.
"""
from __future__ import annotations
from typing import Generator, NamedTuple, Optional
import numpy as np

from rewrite_v2.core import orderbook as ob
from rewrite_v2.core.types import ORDER_DTYPE, FILL_PASSIVE, FILL_MARKET
from .participants import Agent, tracker_is_done, tracker_remaining, tracker_reset


class StepResult(NamedTuple):
    snapshot: np.ndarray
    reward: float
    done: bool
    info: dict


def run_simulation(
    agents: list[Agent],
    rl_shared: Optional[dict],
    book_cfg: dict,
    dt: float,
    t_end: float,
    n_levels: int = 5,
    warmup_steps: int = 50,
    seed: int = 0,
) -> Generator[StepResult, Optional[int], None]:
    """A generator that runs the market simulation.

    Usage:
        gen = run_simulation(agents, rl_shared, ...)
        result = next(gen)              # first observation
        while not result.done:
            result = gen.send(action)   # feed action, get next obs
    """
    rng = np.random.default_rng(seed)

    # 1. Allocate book
    book = ob.create_book(**book_cfg)

    # 2. Reset agents, pre-generate wake times
    for a in agents:
        a.reset()

    schedules = {}
    for a in agents:
        schedules[a.id] = a.wake_times(0.0, t_end, rng)
    pointers = {a.id: 0 for a in agents}

    agents_by_id = {a.id: a for a in agents}

    # 3. Warmup: process noise events only to build initial book
    if 'noise' in agents_by_id:
        noise_agent = agents_by_id['noise']
        noise_sched = schedules.get('noise', np.array([]))
        warmup_count = min(warmup_steps, len(noise_sched))
        for i in range(warmup_count):
            t_warm = float(noise_sched[i])
            snap = ob.snapshot(book, n_levels)
            orders = noise_agent.act(snap, t_warm, rng)
            fills = ob.process_batch(book, orders)
            noise_agent.on_fill(fills)
            pointers['noise'] += 1

    # Set reference price for RL tracker
    if rl_shared is not None:
        bb = ob.best_bid(book)
        if bb is not None:
            tracker_reset(rl_shared['tracker'], ref_price=bb)

    # 4. Main simulation loop
    t = 0.0
    action = None
    prev_reward = 0.0

    # Yield initial observation
    snap = ob.snapshot(book, n_levels)
    done = False
    action = yield StepResult(snap, 0.0, False, {'time': t})

    while t < t_end and not done:
        t += dt

        # Process all agent events in (t-dt, t]
        for a in agents:
            sched = schedules.get(a.id, np.array([]))
            ptr = pointers.get(a.id, 0)

            while ptr < len(sched) and sched[ptr] <= t:
                snap = ob.snapshot(book, n_levels)

                # Set RL action before rl agent acts
                if a.id == 'rl' and rl_shared is not None:
                    rl_shared['action'] = action

                orders = a.act(snap, float(sched[ptr]), rng)
                fills = ob.process_batch(book, orders)

                # Route fills to all agents
                _route_fills(fills, agents_by_id)

                ptr += 1
            pointers[a.id] = ptr

        # Compute reward and done
        snap = ob.snapshot(book, n_levels)
        reward = 0.0
        if rl_shared is not None:
            tracker = rl_shared['tracker']
            # Incremental reward: change in filled cash
            current_reward = 0.0
            if tracker['filled'] > 1e-9:
                current_reward = -(tracker['cash'] / tracker['filled'] - tracker['ref_price'])
            reward = current_reward - prev_reward
            prev_reward = current_reward
            done = tracker_is_done(tracker)
        else:
            done = t >= t_end

        if t >= t_end:
            done = True

        info = {
            'time': t,
            'mid': ob.mid_price(book),
            'spread': ob.spread(book),
            'imbalance': ob.imbalance(book, n_levels),
        }

        if done:
            # Final reward: total execution cost
            if rl_shared is not None:
                tracker = rl_shared['tracker']
                if tracker['filled'] > 1e-9:
                    info['avg_price'] = tracker['cash'] / tracker['filled']
                info['total_filled'] = tracker['filled']
                info['total_reward'] = -(tracker['cash'] - tracker['target'] * tracker['ref_price']) / max(tracker['target'], 1e-9)
            yield StepResult(snap, reward, True, info)
            return

        action = yield StepResult(snap, reward, False, info)


def _route_fills(fills: list, agents_by_id: dict):
    """Send fills to the participant that originated each order."""
    # Group fills by agent_id
    by_agent: dict[str, list] = {}
    for f in fills:
        aid = f.get('agent_id', '')
        if aid not in by_agent:
            by_agent[aid] = []
        by_agent[aid].append(f)

    for aid, agent_fills in by_agent.items():
        if aid in agents_by_id:
            agents_by_id[aid].on_fill(agent_fills)


def run_benchmark(agents: list[Agent], book_cfg: dict,
                  dt: float, t_end: float, seed: int = 0) -> list[StepResult]:
    """Run a complete episode for non-RL agents (TWAP, etc.)."""
    gen = run_simulation(agents, rl_shared=None, book_cfg=book_cfg,
                         dt=dt, t_end=t_end, seed=seed)
    results = []
    try:
        result = next(gen)
        results.append(result)
        while not result.done:
            result = gen.send(None)
            results.append(result)
    except StopIteration:
        pass
    return results
