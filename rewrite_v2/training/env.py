"""
Gymnasium environment — thin adapter over the generator-based simulator.

Paradigm difference vs original:
  Original:  Market(gym.Env) IS the simulator — a 500-line god class.
  Here:      The env is a thin adapter. reset() creates a generator,
             step() calls gen.send(action). All simulation logic lives
             in the generator.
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
    tracker_remaining, tracker_is_done,
)
from rewrite_v2.core import orderbook as ob
from rewrite_v2.settings import default_config


class TradingEnv(gym.Env):
    """Minimal Gym adapter over the generator simulator.

    Action space:  Discrete(n_levels + 2)
        0           = market order
        1..n_levels = limit order at level i
        n_levels+1  = hold

    Observation:
        [bid_p1, bid_v1, ..., ask_p1, ask_v1, ..., mid, spread,
         imbalance, remaining_frac, filled_frac, time_frac,
         queue_pos_1, ..., queue_pos_K, price_drift]
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: Optional[dict] = None):
        super().__init__()
        self._cfg = dict(cfg) if cfg else default_config()

        n_levels = self._cfg['execution']['n_action_levels']
        obs_n_levels = self._cfg['sim']['n_levels']

        self.action_space = spaces.Discrete(n_levels + 2)

        # Observation: snapshot (n_levels*4+2) + execution state (6) + queue positions (n_levels)
        snap_dim = obs_n_levels * 4 + 2
        exec_dim = 6  # imbalance, remaining_frac, filled_frac, time_frac, price_drift, avg_fill_vs_mid
        queue_dim = n_levels  # queue position for open orders at each level
        obs_dim = snap_dim + exec_dim + queue_dim
        self._obs_dim = obs_dim
        self._snap_dim = snap_dim
        self._n_action_levels = n_levels

        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._gen = None
        self._rl_shared = None
        self._last_result = None
        self._mid_history = []

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        agents, self._rl_shared = self._build_agents()
        actual_seed = seed if seed is not None else self._cfg['sim']['seed']

        self._gen = run_simulation(
            agents=agents,
            rl_shared=self._rl_shared,
            book_cfg=self._cfg['book'],
            dt=self._cfg['execution']['time_delta'],
            t_end=self._cfg['sim']['t_end'],
            n_levels=self._cfg['sim']['n_levels'],
            warmup_steps=self._cfg['sim']['warmup_steps'],
            seed=actual_seed,
        )

        self._last_result = next(self._gen)
        self._mid_history = []
        mid = self._last_result.info.get('mid')
        if mid is not None:
            self._mid_history.append(mid)

        obs = self._build_obs(self._last_result)
        return obs, {}

    def step(self, action: int):
        try:
            self._last_result = self._gen.send(action)
        except StopIteration:
            obs = self._build_obs(self._last_result)
            return obs, 0.0, True, False, {}

        mid = self._last_result.info.get('mid')
        if mid is not None:
            self._mid_history.append(mid)

        obs = self._build_obs(self._last_result)
        return (obs, self._last_result.reward, self._last_result.done,
                False, self._last_result.info)

    def _build_obs(self, result: StepResult) -> np.ndarray:
        """Build enriched observation vector."""
        obs = np.zeros(self._obs_dim, dtype=np.float32)

        # 1. Book snapshot
        snap = result.snapshot
        obs[:self._snap_dim] = snap[:self._snap_dim]

        idx = self._snap_dim

        # 2. Imbalance
        obs[idx] = result.info.get('imbalance', 0.0)
        idx += 1

        # 3. Execution state
        tracker = self._rl_shared['tracker'] if self._rl_shared else None
        if tracker:
            target = max(tracker['target'], 1e-9)
            obs[idx] = tracker_remaining(tracker) / target        # remaining_frac
            obs[idx + 1] = tracker['filled'] / target              # filled_frac
        idx += 2

        # 4. Time fraction
        t_end = self._cfg['sim']['t_end']
        obs[idx] = result.info.get('time', 0) / max(t_end, 1e-9)
        idx += 1

        # 5. Price drift (change in mid since start)
        if len(self._mid_history) >= 2:
            obs[idx] = self._mid_history[-1] - self._mid_history[0]
        idx += 1

        # 6. Avg fill price vs current mid
        if tracker and tracker['filled'] > 1e-9:
            avg_fill = tracker['cash'] / tracker['filled']
            current_mid = result.info.get('mid', 0) or 0
            obs[idx] = avg_fill - current_mid
        idx += 1

        # 7. Queue position estimates (placeholder — filled from book in real impl)
        # For now: zeros (would need book access for real queue positions)
        # idx += self._n_action_levels

        return obs

    def _build_agents(self):
        """Construct agents from config."""
        cfg = self._cfg
        noise = make_noise_trader(
            intensity=cfg['noise']['intensity'],
            n_levels=cfg['noise']['n_levels'],
            terminal_time=cfg['sim']['t_end'],
            limit_prob=cfg['noise']['limit_prob'],
            market_prob=cfg['noise']['market_prob'],
            volume_mean=cfg['noise']['volume_mean'],
            volume_std=cfg['noise']['volume_std'],
            volume_min=cfg['noise']['volume_min'],
            volume_max=cfg['noise']['volume_max'],
        )

        rl_agent, rl_shared = make_rl_executor(
            target_volume=cfg['execution']['target_volume'],
            time_delta=cfg['execution']['time_delta'],
            n_levels=cfg['execution']['n_action_levels'],
        )

        agents = [noise, rl_agent]

        if cfg['market_env'] in ('flow', 'strategic'):
            informed = make_informed_trader(
                direction=cfg['informed']['direction'],
                aggression=cfg['informed']['aggression'],
                time_delta=cfg['informed']['time_delta'],
                volume=cfg['informed']['volume'],
            )
            agents.append(informed)

        return agents, rl_shared
