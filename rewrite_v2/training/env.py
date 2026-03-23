"""
Gym environment — thin adapter over the generator-based simulator.

Paradigm difference vs original:
  Original:  Market(gym.Env) IS the simulator — a 500-line god class that
             manages the LOB, agents, event queue, AND the Gym interface.
  rewrite/:  Identical to original.
  Here:      The env is a ~40-line adapter. reset() creates a generator,
             step() calls gen.send(action). All simulation logic lives in
             the generator — the env just translates between Gym API and
             the yield/send protocol.
"""
from __future__ import annotations
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rewrite_v2.engine.simulator import run_simulation, StepResult
from rewrite_v2.engine.participants import (
    make_noise_trader, make_informed_trader,
    make_twap_executor, make_rl_executor,
    tracker_remaining,
)


class TradingEnv(gym.Env):
    """Minimal Gym adapter over the generator simulator.

    Action space:  Discrete(n_levels + 2)
        0           = market order
        1..n_levels = limit order at level i
        n_levels+1  = hold

    Observation space: Box (flat snapshot + execution state)

    The actual simulation runs inside a Python generator.
    reset() -> creates a new generator, calls next() for first obs.
    step()  -> calls gen.send(action) for next obs.
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: dict):
        """
        cfg: a plain dict (loaded from TOML). Expected keys:
            cfg['sim']['dt'], cfg['sim']['t_end'], cfg['sim']['n_levels'], ...
            cfg['noise']['intensity'], ...
            cfg['execution']['target_volume'], cfg['execution']['n_action_levels'], ...
            cfg['market_env']  ('noise', 'flow', 'strategic')
        """
        super().__init__()
        self._cfg = cfg

        # TODO:
        #   n_levels = cfg['execution']['n_action_levels']
        #   obs_n_levels = cfg['sim']['n_levels']
        #   self.action_space = spaces.Discrete(n_levels + 2)
        #   obs_dim = obs_n_levels * 4 + 2 + 3  # snapshot + remaining + filled_frac + time_frac
        #   self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        #   self._gen = None
        #   self._rl_shared = None
        #   self._last_result = None
        raise NotImplementedError("TODO: __init__")

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        """Create a fresh generator, advance to the first observation.

        Paradigm difference: original reset() re-creates the LOB, re-queues
        all agents into the priority queue, then runs until the first
        ObservationAgent event. Here we just do:
            self._gen = run_simulation(...)
            first_result = next(self._gen)
        """
        super().reset(seed=seed)
        # TODO:
        #   agents, self._rl_shared = self._build_agents()
        #   self._gen = run_simulation(
        #       agents=agents, rl_shared=self._rl_shared,
        #       book_cfg={'tick_size': 1.0, 'base_price': 50.0},
        #       dt=self._cfg['sim']['dt'],
        #       t_end=self._cfg['sim']['t_end'],
        #       n_levels=self._cfg['sim']['n_levels'],
        #       seed=seed or 0,
        #   )
        #   self._last_result = next(self._gen)
        #   obs = self._build_obs(self._last_result)
        #   return obs, {}
        raise NotImplementedError("TODO: reset")

    def step(self, action: int):
        """Send action to generator, receive next result.

        This is the entire step() — just gen.send() + obs extraction.
        """
        # TODO:
        #   try:
        #       self._last_result = self._gen.send(action)
        #   except StopIteration:
        #       # generator finished
        #       return self._build_obs(self._last_result), 0.0, True, False, {}
        #   obs = self._build_obs(self._last_result)
        #   return obs, self._last_result.reward, self._last_result.done, False, self._last_result.info
        raise NotImplementedError("TODO: step")

    def _build_obs(self, result: StepResult) -> np.ndarray:
        """Concatenate snapshot with execution state.

        obs = [snapshot..., remaining_frac, filled_frac, time_frac]

        Paradigm difference: original RLAgent.get_observation() builds
        140+ features by reading LOB internals. Here we just concatenate
        the snapshot array (already flat) with 3 scalars.
        """
        # TODO:
        #   tracker = self._rl_shared['tracker']
        #   extra = np.array([
        #       tracker_remaining(tracker) / tracker['target'],
        #       tracker['filled'] / max(tracker['target'], 1e-9),
        #       result.info.get('time', 0) / self._cfg['sim']['t_end'],
        #   ], dtype=np.float32)
        #   return np.concatenate([result.snapshot, extra])
        raise NotImplementedError("TODO")

    def _build_agents(self):
        """Construct agents from config. Return (agents_list, rl_shared).

        Paradigm difference: original does this in Market.__init__ with
        a long if/elif chain creating class instances. Here we call
        closure factory functions.
        """
        # TODO:
        #   noise = make_noise_trader(intensity=cfg['noise']['intensity'], ...)
        #   rl_agent, rl_shared = make_rl_executor(target_volume=..., time_delta=..., n_levels=...)
        #   agents = [noise, rl_agent]
        #   if cfg['market_env'] in ('flow', 'strategic'):
        #       agents.append(make_informed_trader(direction=1, aggression=0.5, time_delta=0.5))
        #   return agents, rl_shared
        raise NotImplementedError("TODO")
