"""
Generator-based simulation — coroutine pattern, no class.

Paradigm difference vs original:
  Original:  Market class with event-driven heapq priority queue.
             Each agent lazily generates its next event time.
             ObservationAgent breaks the loop for RL steps.
  rewrite/:  Identical to original.
  Here:      NO CLASS. The simulator is a Python generator function.
             `yield` pauses the simulation and emits a snapshot.
             The caller `.send(action)` feeds back the RL action.
             All state lives in the generator's local variables.

  This is the coroutine / cooperative-multitasking paradigm — the
  simulation and the RL agent take turns via yield/send.
"""
from __future__ import annotations
from typing import Generator, NamedTuple, Optional
import numpy as np

from rewrite_v2.core import orderbook as ob
from rewrite_v2.core.types import ORDER_DTYPE
from .participants import Agent, tracker_is_done, tracker_remaining


# ==============================================================
# Step result — NamedTuple, not a class
# ==============================================================

class StepResult(NamedTuple):
    """What the generator yields at each RL decision point."""
    snapshot: np.ndarray    # flat book snapshot array
    reward: float
    done: bool
    info: dict


# ==============================================================
# The simulator IS a generator function
# ==============================================================

def run_simulation(
    agents: list[Agent],
    rl_shared: Optional[dict],     # shared state dict from make_rl_executor
    book_cfg: dict,                # kwargs for ob.create_book()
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

    Paradigm difference:
      Original: caller creates Market object, calls reset(), then step() in a loop.
      Here:     caller creates a generator. The generator's local variables ARE
                the simulation state. yield/send replaces the step() interface.
                No object, no stored self.* attributes.

    Internal flow:
      1. Allocate book, reset agents
      2. Pre-generate all wake times (sorted numpy array per agent)
      3. Merge into a global timeline
      4. Warmup: process first `warmup_steps` events (noise only)
      5. Main loop:
         - Advance to next RL decision time (every dt)
         - Process all agent events that fall within this interval
         - yield StepResult (pauses here)
         - Receive action via .send()
         - Process RL agent's action
         - Check termination
    """
    rng = np.random.default_rng(seed)

    # --- 1. Allocate book ---
    # TODO: book = ob.create_book(**book_cfg)

    # --- 2. Reset agents, pre-generate wake times ---
    # TODO:
    #   for a in agents: a.reset()
    #   schedules = {}
    #   for a in agents:
    #       schedules[a.id] = a.wake_times(0.0, t_end, rng)
    #   pointers = {a.id: 0 for a in agents}   # current index in each schedule

    # --- 3. Warmup: process noise events only ---
    # TODO:
    #   noise_agent = next(a for a in agents if a.id == 'noise')
    #   for i in range(warmup_steps):
    #       t_warm = schedules['noise'][pointers['noise']]
    #       orders = noise_agent.act(ob.snapshot(book, n_levels), t_warm, rng)
    #       ob.process_batch(book, orders)
    #       pointers['noise'] += 1

    # --- 4. Main simulation loop ---
    # TODO:
    #   t = 0.0
    #   action = None
    #   while t < t_end:
    #       t += dt
    #
    #       # process all agent events in (t-dt, t]
    #       for a in agents:
    #           sched = schedules[a.id]
    #           ptr = pointers[a.id]
    #           while ptr < len(sched) and sched[ptr] <= t:
    #               snap = ob.snapshot(book, n_levels)
    #               if a.id == 'rl' and rl_shared:
    #                   rl_shared['action'] = action
    #               orders = a.act(snap, sched[ptr], rng)
    #               fills = ob.process_batch(book, orders)
    #               a.on_fill(fills)
    #               ptr += 1
    #           pointers[a.id] = ptr
    #
    #       # yield observation to caller, receive next action
    #       snap = ob.snapshot(book, n_levels)
    #       reward = ... (from rl_shared tracker)
    #       done = tracker_is_done(rl_shared['tracker']) if rl_shared else (t >= t_end)
    #       action = yield StepResult(snap, reward, done, {'time': t})
    #
    #       if done:
    #           return

    raise NotImplementedError("TODO: implement generator body")


# ==============================================================
# Helper: run a full episode without RL (for benchmarking)
# ==============================================================

def run_benchmark(agents: list[Agent], book_cfg: dict,
                  dt: float, t_end: float, seed: int = 0) -> list[StepResult]:
    """Run a complete episode for non-RL agents (TWAP, etc.).

    Just drives the generator without sending RL actions.
    """
    # TODO:
    #   gen = run_simulation(agents, rl_shared=None, book_cfg=book_cfg,
    #                        dt=dt, t_end=t_end, seed=seed)
    #   results = []
    #   result = next(gen)
    #   results.append(result)
    #   while not result.done:
    #       result = gen.send(None)
    #       results.append(result)
    #   return results
    raise NotImplementedError("TODO")
