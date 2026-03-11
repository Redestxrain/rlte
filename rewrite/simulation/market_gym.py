"""
Market Gym Environment — Rewrite Scaffold

Original: simulation/market_gym.py
Contract test: notebooks/contract_test_env.ipynb
"""
import os
import sys
import numpy as np
from queue import PriorityQueue
from multiprocessing import Pool
import itertools
import gymnasium as gym
import torch

from rewrite.simulation.agents import (
    NoiseAgent, LinearSubmitLeaveAgent, StrategicAgent,
    SubmitAndLeaveAgent, MarketAgent, InitialAgent, ObservationAgent, RLAgent
)
from rewrite.limit_order_book.limit_order_book import LimitOrderBook
from rewrite.config.config import (
    noise_agent_config, strategic_agent_config, sl_agent_config,
    linear_sl_agent_config, market_agent_config, initial_agent_config,
    observation_agent_config, rl_agent_config
)


class Market(gym.Env):
    """Gym environment that simulates an event-driven limit order book market.

    Architecture:
        - PriorityQueue of events: (time, priority, agent_id)
        - Lower priority number = processed first at same time
        - Priority order: initial(-2) → observation(-1) → execution(0) → noise(1) → strategic(2)

    Event loop (transition):
        1. Pop (t, priority, agent_id) from PQ
        2. Call agent.generate_order(lob, t, [action])
        3. lob.process_order_list(orders)
        4. execution_agent.update_position_from_message_list(msgs)
        5. agent.new_event(t, agent_id) → put back in PQ
        6. Break if: terminated OR agent_id == 'observation_agent'

    Config keys:
        market_env (str): 'noise' | 'flow' | 'strategic'
        execution_agent (str): 'market_agent' | 'sl_agent' | 'linear_sl_agent' | 'rl_agent'
        volume (int): lots to trade
        seed (int): RNG seed
        terminal_time (float): end time
        time_delta (float): RL observation interval
        drop_feature (str|None): 'volume' | 'order_info' | 'drift' | None

    Info dict:
        reward, passive_fill_rate, time, drift, n_events, terminated, volume
    """
    def __init__(self, config):
        """Initialize the market with agents based on config.

        Contract:
            - Sets up agents dict with all required agents
            - Sets observation_space and action_space
            - transform_action flag for softmax conversion
        """
        assert 'market_env' in config
        assert 'execution_agent' in config
        assert 'volume' in config
        assert 'seed' in config
        assert 'terminal_time' in config
        assert 'time_delta' in config
        assert 'drop_feature' in config
        assert config['drop_feature'] in [None, 'volume', 'order_info', 'drift']
        assert config['market_env'] in ['noise', 'flow', 'strategic']
        assert config['execution_agent'] in ['market_agent', 'sl_agent', 'linear_sl_agent', 'rl_agent']

        self.agents = {}
        self.execution_agent_id = None
        self.lob = None
        self.pq = None

        # TODO:
        # === 0. parent_dir path construction ===
        # current_path = os.path.dirname(os.path.realpath(__file__))
        # parent_dir = os.path.dirname(os.path.dirname(current_path))  # → project root (rlte/)
        #
        # === 1. InitialAgent ===
        # a. initial_shape_file:
        #    noise → f'{parent_dir}/initial_shape/noise_65.npz'
        #    flow/strategic → f'{parent_dir}/initial_shape/noise_flow_65.npz'
        # b. initial_agent_config['start_time'] = -config['time_delta']
        # c. agent = InitialAgent(**initial_agent_config)
        # d. self.agents[agent.agent_id] = agent
        #
        # === 2. NoiseAgent ===
        # a. noise_agent_config['rng'] = np.random.default_rng(config['seed'])
        # b. noise_agent_config['unit_volume'] = False
        # c. noise_agent_config['terminal_time'] = config['terminal_time']
        # d. noise_agent_config['start_time'] = -config['time_delta']
        # e. if noise: noise_agent_config['imbalance_reaction'] = False
        #    else (flow/strategic): noise_agent_config['imbalance_reaction'] = True
        # f. agent = NoiseAgent(**noise_agent_config)
        # g. if flow/strategic: manually scale intensities:
        #       agent.limit_intensities *= agent.intensity_scaling
        #       agent.market_intensity *= agent.intensity_scaling
        #       agent.cancel_intensities *= agent.intensity_scaling
        # h. self.agents[agent.agent_id] = agent
        #
        # === 3. StrategicAgent (only if market_env == 'strategic') ===
        # a. strategic_agent_config['terminal_time'] = config['terminal_time']
        # b. strategic_agent_config['start_time'] = -config['time_delta']
        # c. strategic_agent_config['rng'] = np.random.default_rng(config['seed'])
        # d. agent = StrategicAgent(**strategic_agent_config)
        # e. self.agents[agent.agent_id] = agent
        #
        # === 4. ExecutionAgent (first mutate config dict, then **unpack) ===
        # Based on config['execution_agent']:
        # - 'market_agent':
        #     market_agent_config['volume'] = config['volume']
        #     agent = MarketAgent(**market_agent_config)
        # - 'sl_agent':
        #     sl_agent_config['volume'] = config['volume']
        #     sl_agent_config['terminal_time'] = config['terminal_time']
        #     agent = SubmitAndLeaveAgent(**sl_agent_config)
        # - 'linear_sl_agent':
        #     linear_sl_agent_config['volume'] = config['volume']
        #     linear_sl_agent_config['terminal_time'] = config['terminal_time']
        #     linear_sl_agent_config['time_delta'] = config['time_delta']
        #     agent = LinearSubmitLeaveAgent(**linear_sl_agent_config)
        # - 'rl_agent':
        #     rl_agent_config['terminal_time'] = config['terminal_time']
        #     rl_agent_config['time_delta'] = config['time_delta']
        #     rl_agent_config['volume'] = config['volume']
        #     rl_agent_config['drop_feature'] = config['drop_feature']
        #     rl_agent_config['initial_shape_file'] = initial_shape_file  (computed in step 1 above)
        #     agent = RLAgent(**rl_agent_config)
        # self.agents[agent.agent_id] = agent
        # self.execution_agent_id = agent.agent_id
        #
        # === 5. Spaces ===
        # if rl_agent:
        #   self.observation_space = Box(low=-inf, high=inf, shape=(agent.observation_space_length,), dtype=np.float32)
        #   self.action_space = Box(low=-10, high=10, shape=(agent.action_space_length,), dtype=np.float32)
        #   + add ObservationAgent(**observation_agent_config)
        # else:
        #   self.observation_space = Box(0, 1, shape=(1,), dtype=np.float32)  (dummy)
        #   self.action_space = Box(0, 1, shape=(1,), dtype=np.float32)
        #
        # === 6. transform_action ===
        # if 'transform_action' in config:
        #   assert config['transform_action'] == True
        #   self.transform_action = True
        # else:
        #   self.transform_action = False
        raise NotImplementedError("TODO: implement __init__")

    def reset(self, seed=None, options=None):
        """Reset the environment for a new episode.

        Contract:
            1. Create fresh LimitOrderBook with all agent IDs
            2. Reset all agents
            3. Initialize PriorityQueue with initial_event() from each agent
            4. Call transition() — runs until first observation or termination
            5. For benchmark agents: episode completes within reset()

        Returns:
            tuple: (observation: np.ndarray, info: dict)
        """
        # TODO:
        # 1. self.lob = LimitOrderBook(list_of_agents=list(self.agents.keys()), level=30, only_volumes=False)
        # 2. for agent_id in self.agents: self.agents[agent_id].reset()
        # 3. self.pq = PriorityQueue()
        # 4. for agent_id in self.agents: self.pq.put(self.agents[agent_id].initial_event())
        # 5. observation, reward, terminated, info = self.transition()
        # 6. return (observation, info)
        raise NotImplementedError("TODO: implement")

    def step(self, action=None):
        """Advance the simulation by one RL step.

        Contract:
            - Calls transition(action)
            - Returns 5-tuple for gym compatibility (truncated=False always)
            - When terminated: asserts execution_agent.volume == 0

        Returns:
            tuple: (observation, reward, terminated, truncated=False, info)
        """
        # TODO:
        # 1. observation, reward, terminated, info = self.transition(action)
        # 2. if terminated: assert self.agents[self.execution_agent_id].volume == 0
        # 3. return (observation, reward, terminated, False, info)
        raise NotImplementedError("TODO: implement")

    def transition(self, action=None):
        """Core event loop.

        Contract:
            - If transform_action and action is not None: action = softmax(action)
            - Loop: pop event from PQ, dispatch, process orders, check termination
            - Break on: terminated OR observation_agent event
            - Accumulates step reward across all events in this transition

        Info dict keys:
            reward: execution_agent.cummulative_reward
            passive_fill_rate: limit_sells / initial_volume
            time: current event time
            drift: mid_price - initial_mid_price
            n_events: noise_agent.n_events
            terminated: bool
            volume: remaining volume

        Returns:
            tuple: (observation, transition_reward, terminated, info)
        """
        # TODO:
        # 1. terminated = False, transition_reward = 0
        # 2. if action is not None and self.transform_action:
        #    action = softmax(action)  → np.exp(action) / np.sum(np.exp(action))
        #
        # 3. while not self.pq.empty():
        #    a. t, priority, agent_id = self.pq.get()
        #    b. if t > execution_agent.terminal_time: raise ValueError
        #
        #    c. Generate orders:
        #       - agent_id == 'rl_agent' → orders = agent.generate_order(lob, t, action)
        #       - else → orders = agent.generate_order(lob, t)
        #
        #    d. if orders is not None:  (note: original code has bug: `orders is not None or orders == []`, but it is effectively equivalent to is not None)
        #       msgs = lob.process_order_list(orders)
        #       reward, terminated = execution_agent.update_position_from_message_list(msgs)
        #       transition_reward += reward
        #       if terminated: break
        #
        #    e. out = agent.new_event(t, agent_id)
        #       if out is not None: self.pq.put(out)
        #
        #    f. if agent_id == 'observation_agent': break
        #
        # 4. if terminated: assert execution_agent.volume == 0
        #
        # 5. Compute info:
        #    mid_price = (best_bid[-1] + best_ask[-1]) / 2
        #    initial_mid = (initial_agent.initial_ask + initial_agent.initial_bid) / 2
        #    info = {
        #      'reward': execution_agent.cummulative_reward,
        #      'passive_fill_rate': limit_sells / initial_volume,
        #      'time': t,
        #      'drift': mid_price - initial_mid,
        #      'n_events': noise_agent.n_events,
        #      'terminated': terminated,
        #      'volume': execution_agent.volume
        #    }
        #
        # 6. observation:
        #    - if rl_agent: observation = execution_agent.get_observation(t, lob)
        #    - else: observation = np.array([None], dtype=np.float32)
        #
        # 7. return (observation, transition_reward, terminated, info)
        raise NotImplementedError("TODO: implement")


# ============================================================
# Free Functions
# ============================================================

def make_env(config):
    """Create a thunk that instantiates Market(config).

    Usage: env_fns = [make_env(c) for c in configs]

    Returns:
        callable: () -> Market
    """
    def thunk():
        return Market(config)
    return thunk


def rollout(seed, n_episodes, execution_agent, market_type, volume, terminal_time, time_delta):
    """Roll out episodes for a single execution agent.

    Contract:
        - Creates Market with given config
        - For benchmark agents: episode completes in reset()
        - For rl_agent: loops step() with fixed action until terminated

    Returns:
        tuple: (rewards: list, times: list, n_events: list)
    """
    # TODO:
    # 1. config = {seed, market_env, execution_agent, volume, terminal_time, time_delta, drop_feature: None}
    # 2. M = Market(config)
    # 3. total_rewards, times, n_events = [], [], []
    # 4. for _ in range(n_episodes):
    #    a. observation, info = M.reset()
    #    b. if execution_agent == 'rl_agent':
    #       terminated = False
    #       while not terminated:
    #         action = np.array([0,0,1,0,0,0,0], dtype=np.float32)  (fixed action)
    #         observation, reward, terminated, truncated, info = M.step(action)
    #    c. total_rewards.append(info['reward'])
    #    d. times.append(info['time'])
    #    e. n_events.append(info['n_events'])
    # 5. return (total_rewards, times, n_events)
    raise NotImplementedError("TODO: implement")


def mp_rollout(n_samples, n_cpus, execution_agent, market_type, volume, seed, terminal_time, time_delta):
    """Parallel rollout using multiprocessing Pool.

    Contract:
        - Splits n_samples across n_cpus workers
        - Each worker runs rollout() with offset seed

    Returns:
        tuple: (all_rewards: list, times: list, n_events: list)
    """
    # TODO:
    # 1. samples_per_env = int(n_samples / n_cpus)
    # 2. with Pool(n_cpus) as p:
    #    out = p.starmap(rollout, [(seed+s, samples_per_env, execution_agent, market_type, volume, terminal_time, time_delta) for s in range(n_cpus)])
    # 3. all_rewards, times, n_events = zip(*out)
    # 4. Use itertools.chain.from_iterable to flatten each list
    # 5. return (all_rewards, times, n_events)
    raise NotImplementedError("TODO: implement")


def rollout_vectorized_rl(n_episodes, env_fns, Model, model_path, device):
    """Vectorized rollout for RL policy evaluation.

    Contract:
        - Uses AsyncVectorEnv
        - Loads model from model_path
        - Runs in eval mode (deterministic)
        - Collects rewards from final_info

    Returns:
        list: episode rewards
    """
    # TODO:
    # 1. env = gym.vector.AsyncVectorEnv(env_fns)
    # 2. agent = Model(env).to(device)
    # 3. agent.load_state_dict(torch.load(model_path, map_location=device))
    # 4. agent.eval()
    # 5. rewards = []
    # 6. observation, info = env.reset()
    # 7. while len(rewards) < n_episodes:
    #    a. action, _, _, _ = agent.get_action_and_value(torch.Tensor(observation).to(device))
    #    b. observation, reward, terminated, truncated, infos = env.step(action.cpu().numpy())
    #    c. if "final_info" in infos:
    #       for info in infos["final_info"]:
    #         if info is not None: rewards.append(info['reward'])
    # 8. return rewards
    raise NotImplementedError("TODO: implement")


def rollout_vectorized_benchmarks(seed, n_episodes, n_envs, execution_agent, market_type, volume):
    """Vectorized rollout for benchmark agents.

    Returns:
        tuple: (total_rewards, times, n_events)
    """
    # TODO:
    # 1. assert execution_agent != 'rl_agent'
    # 2. samples_per_env = int(n_episodes / n_envs)
    # 3. configs = [{'seed': seed+s, 'market_env': market_type, 'execution_agent': execution_agent, 'volume': volume} for s in range(n_envs)]
    # 4. env_fns = [make_env(c) for c in configs]
    # 5. M = gym.vector.AsyncVectorEnv(env_fns)
    # 6. total_rewards, times, n_events = [], [], []
    # 7. for _ in range(samples_per_env):
    #    _, info = M.reset()
    #    total_rewards.extend(info['reward'])
    #    times.append(info['time'])
    #    n_events.append(info['n_events'])
    # 8. return (total_rewards, times, n_events)
    raise NotImplementedError("TODO: implement")
