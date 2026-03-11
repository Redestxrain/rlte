"""
Agents — Rewrite Scaffold

Original: simulation/agents.py
Contract test: notebooks/contract_test_env.ipynb

All class/method signatures match the original exactly.
"""
import sys
import os
import numpy as np
import bisect

from rewrite.limit_order_book.limit_order_book import (
    LimitOrder, MarketOrder, CancellationByPriceVolume, Cancellation, Modification
)


# ============================================================
# NoiseAgent — background liquidity provider
# ============================================================

class NoiseAgent():
    """Generates random limit orders, market orders, and cancellations.

    Key behaviors:
        - Order types: limit, market, cancellation_by_price_volume
        - Arrival times: exponential inter-arrival based on intensities
        - Volume distribution: half_normal or log_normal, clipped to [volume_min, volume_max]
        - Imbalance reaction: adjusts intensities based on bid/ask volume imbalance
        - Damping factor: controls mean reversion strength for the book shape

    Event protocol:
        initial_event() -> (start_time, priority=1, 'noise_agent')
        generate_order(lob, time) -> list of orders
        new_event(t, agent_id) -> (next_time, priority, agent_id) or None
    """
    def __init__(self, rng,
                 level,
                 limit_intensities, market_intensity, cancel_intensities,
                 intensity_scaling,
                 initial_shape_file,
                 initial_shape,
                 volume_distribution,
                 market_mean, market_std,
                 cancel_mean, cancel_std,
                 limit_mean, limit_std,
                 volume_min, volume_max,
                 unit_volume,
                 damping_factor, imbalance_reaction, imbalance_factor,
                 initial_bid,
                 initial_ask,
                 start_time,
                 terminal_time,
                 priority,
                 fall_back_volume,
                 default_waiting_time=1e-6
                 ):
        self.agent_id = 'noise_agent'
        self.np_random = rng
        self.level = level
        self.limit_intensities = limit_intensities
        self.market_intensity = market_intensity
        self.cancel_intensities = cancel_intensities
        self.intensity_scaling = intensity_scaling
        self.volume_distribution = volume_distribution
        self.market_mean = market_mean
        self.market_std = market_std
        self.cancel_mean = cancel_mean
        self.cancel_std = cancel_std
        self.limit_mean = limit_mean
        self.limit_std = limit_std
        self.volume_min = volume_min
        self.volume_max = volume_max
        self.unit_volume = unit_volume
        self.damping_factor = damping_factor
        self.imbalance_reaction = imbalance_reaction
        self.imbalance_factor = imbalance_factor
        self.initial_bid = initial_bid
        self.initial_ask = initial_ask
        self.start_time = start_time
        self.terminal_time = terminal_time
        self.priority = priority
        self.fall_back_volume = fall_back_volume
        self.default_waiting_time = default_waiting_time
        self.n_events = 0

        # Load initial shape from file or use integer
        if initial_shape_file is not None:
            # TODO: np.load(initial_shape_file), retrieve shape data
            self.initial_shape = None
        else:
            self.initial_shape = initial_shape

        # TODO: additionally needed in __init__:
        # 1. self.damping_weights = np.exp(-damping_factor * np.arange(level))
        # 2. self.start_imbalance_at_best = True
        # 3. self.initial_level = level
        # 4. pad limit_intensities and cancel_intensities to length level (np.pad)
        # 5. self.current_order = None, self.waiting_time = None

    def reset(self):
        """Reset internal state (n_events counter, etc.)."""
        # TODO: self.n_events = 0
        raise NotImplementedError("TODO: implement")

    def reset_random_seet(self, rng):
        """Reset the random number generator."""
        # TODO: self.np_random = rng
        raise NotImplementedError("TODO: implement")

    def volume(self, action):
        """Sample a volume from the configured distribution.

        Contract:
            - If unit_volume=True: return 1
            - If 'half_normal': 1 + abs(normal(mean, std)), clipped to [volume_min, volume_max], rounded
            - If 'log_normal': 1 + abs(lognormal(mean, std)), clipped, rounded
            - action is one of: 'market', 'limit', 'cancel' (selects mean/std pair)

        Returns:
            float: sampled volume (integer-valued)
        """
        # TODO:
        # 1. if self.unit_volume: return 1
        # 2. based on self.volume_distribution:
        #    a. 'half_normal': select mean/std pair based on action (limit→limit_mean/std, market→market_mean/std, cancellation→cancel_mean/std)
        #       volume = self.np_random.normal(mean, std)
        #    b. 'log_normal': volume = self.np_random.lognormal(mean, std)
        # 3. volume = np.rint(np.clip(1 + np.abs(volume), self.volume_min, self.volume_max))
        # 4. return volume
        raise NotImplementedError("TODO: implement")

    def generate_order(self, lob, time):
        """Generate orders based on Poisson process intensities.

        Contract:
            - Samples order type (limit/market/cancel) from intensity distribution
            - Limit orders: price relative to best_opposite + level
            - Market orders: random side
            - Cancellations: CancellationByPriceVolume at random level
            - If imbalance_reaction=True: adjusts intensities based on bid/ask imbalance

        Returns:
            list of Order objects
        """
        # TODO:
        # 1. get best_bid, best_ask, bid_volumes, ask_volumes from lob.data
        # 2. handle NaN:
        #    - both NaN → LimitOrder(bid, initial_bid, fall_back_volume)
        #    - bid NaN only → LimitOrder(bid, best_ask-1, ask-side volume)
        #    - ask NaN only → LimitOrder(ask, best_bid+1, bid-side volume)
        #    - set self.waiting_time = default_waiting_time, return [order]
        #
        # 3. compute cancel intensities: bid_cancel = cancel_intensities * bid_volumes, likewise for ask
        #
        # 4. if self.imbalance_reaction:
        #    a. compute weighted volumes (damping_weights, start_imbalance_at_best → spread offset)
        #    b. imbalance = (w_bid - w_ask) / (w_bid + w_ask), handle division by zero
        #    c. pos = imbalance_factor * max(0, imbalance), neg = imbalance_factor * max(0, -imbalance)
        #    d. adjust: market_buy_intensity = market_intensity*(1+pos), market_sell = *(1+neg)
        #    e. bid_cancel *= (1+neg), ask_cancel *= (1+pos)
        #    f. bid_limit = limit_intensities.copy()*(1+pos), ask_limit = *(1+neg)
        # 5. else: market_buy = market_sell = market_intensity, bid/ask_limit = limit_intensities
        #
        # 6. probability = [market_sell, market_buy, sum(bid_limit), sum(ask_limit), sum(bid_cancel), sum(ask_cancel)]
        # 7. self.waiting_time = np_random.exponential(1/sum(probability))
        # 8. probability /= sum(probability)
        # 9. np_random.choice to select one from 6 (action, side) combinations
        # 10. volume = self.volume(action)
        #
        # 11. based on action:
        #    a. 'limit': use corresponding limit_intensities as probability to select level, price = best_opposite ∓ level
        #       → LimitOrder(agent_id, side, price, volume, time)
        #    b. 'market': → MarketOrder(agent_id, side, volume, time)
        #    c. 'cancellation': use cancel_intensity as probability to select level, price = best_opposite ∓ level
        #       → CancellationByPriceVolume(agent_id, side, price, volume, time)
        # 12. return [order]
        raise NotImplementedError("TODO: implement")

    def cancel_far_out_orders(self, lob, time):
        """Cancel all orders beyond self.level from best price.

        Returns:
            list of Cancellation orders
        """
        # TODO:
        # 1. order_list = []
        # 2. iterate over prices in lob.price_map['bid']:
        #    - if price < best_ask - self.level:
        #      - iterate over order_ids at that price
        #      - if order's agent_id == self.agent_id → append Cancellation
        # 3. likewise iterate over lob.price_map['ask']:
        #    - if price > best_bid + self.level → same as above
        # 4. return order_list
        raise NotImplementedError("TODO: implement")

    def new_event(self, time, event):
        """Generate next event time from exponential distribution.

        Contract:
            - If next_time > terminal_time: return None
            - Otherwise: return (next_time, self.priority, self.agent_id)

        Returns:
            tuple (time, priority, agent_id) or None
        """
        # TODO:
        # 1. assert self.waiting_time is not None
        # 2. assert event == self.agent_id
        # 3. if time >= self.terminal_time: return None
        # 4. waiting_time = self.waiting_time
        # 5. self.waiting_time = None  (reset, safety measure)
        # 6. self.n_events += 1
        # 7. return (time + waiting_time, self.priority, self.agent_id)
        raise NotImplementedError("TODO: implement")

    def initial_event(self):
        """Return the first event.

        Returns:
            tuple: (self.start_time, self.priority, self.agent_id)
        """
        # TODO: return (self.start_time, self.priority, self.agent_id)
        raise NotImplementedError("TODO: implement")


# ============================================================
# InitialAgent — populates the book with initial shape
# ============================================================

class InitialAgent():
    """One-shot agent that populates the LOB from a saved shape (.npz).

    Key behaviors:
        - Loads initial shape from .npz file or uses fixed integer
        - Places limit orders on both sides to create the initial book
        - Stores initial_bid and initial_ask for mid-price reference
        - new_event() always returns None (one-shot)

    Event protocol:
        initial_event() -> (start_time, priority=-2, 'initial_agent')
        generate_order(lob, time) -> list of LimitOrder
        new_event(t, agent_id) -> None
    """
    def __init__(self, start_time, initial_bid, initial_ask, initial_shape,
                 n_initial_levels, initial_shape_file=None, priority=-1):
        self.agent_id = 'initial_agent'
        self.start_time = start_time
        self.initial_bid = initial_bid
        self.initial_ask = initial_ask
        self.initial_shape = initial_shape
        self.n_initial_levels = n_initial_levels
        self.initial_shape_file = initial_shape_file
        self.priority = priority

        # TODO: load shape in __init__ (consistent with original code, do not defer to generate_order):
        # if initial_shape_file is not None:
        #     data = np.load(initial_shape_file)
        #     bidv, askv = data['bidv'], data['askv']
        #     shape = np.clip(np.rint(np.mean([bidv, askv], axis=0)), 1, np.inf)
        #     self.initial_shape = shape[:n_initial_levels]
        # else:
        #     self.initial_shape = [initial_shape] * n_initial_levels

    def generate_order(self, lob, time):
        """Populate the book with initial orders from the shape.

        Contract:
            - Creates limit orders on both bid and ask sides
            - Volumes come from initial_shape (loaded from .npz or integer)
            - bid prices: [initial_bid, initial_bid-1, ..., initial_bid-n_levels+1]
            - ask prices: [initial_ask, initial_ask+1, ..., initial_ask+n_levels-1]

        Returns:
            list of LimitOrder
        """
        # TODO:
        # 1. assert time == self.start_time
        # 2. self.initial_shape was already loaded in __init__, use it directly here
        # 3. orders = []
        # 4. bid side: for idx, price in enumerate(arange(initial_ask-1, initial_ask-1-n_levels, -1)):
        #    → LimitOrder('initial_agent', 'bid', price, initial_shape[idx], time)
        # 5. ask side: for idx, price in enumerate(arange(initial_bid+1, initial_bid+1+n_levels, +1)):
        #    → LimitOrder('initial_agent', 'ask', price, initial_shape[idx], time)
        # 6. return orders
        raise NotImplementedError("TODO: implement")

    def new_event(self, time, event):
        """Always returns None (one-shot agent)."""
        return None

    def initial_event(self):
        """Returns: (start_time, priority, 'initial_agent')"""
        return (self.start_time, self.priority, self.agent_id)

    def reset(self):
        """Reset state."""
        # TODO: return None (InitialAgent has no state that needs resetting)
        raise NotImplementedError("TODO: implement")


# ============================================================
# ObservationAgent — breaks the event loop for RL observations
# ============================================================

class ObservationAgent():
    """Generates no orders. Its sole purpose is to break the event loop
    in Market.transition() so the RL agent can observe and act.

    Event protocol:
        initial_event() -> (start_time, priority=-1, 'observation_agent')
        generate_order(lob, time) -> None
        new_event(t, agent_id) -> (t+time_delta, priority, agent_id) or None
    """
    def __init__(self, start_time, time_delta, terminal_time, priority, agent_id):
        self.agent_id = agent_id
        self.start_time = start_time
        self.time_delta = time_delta
        self.terminal_time = terminal_time
        self.priority = priority

    def reset(self):
        """Reset state."""
        pass

    def generate_order(self, lob, time):
        """Returns None (no orders)."""
        return None

    def initial_event(self):
        """Returns: (start_time, priority, agent_id)"""
        return (self.start_time, self.priority, self.agent_id)

    def new_event(self, time, event):
        """Return next observation time or None if past terminal.

        Contract:
            - next_time = time + time_delta
            - If next_time > terminal_time: return None
        """
        # TODO:
        # 1. assert time >= self.start_time, time <= self.terminal_time, event == self.agent_id
        # 2. if time < self.terminal_time: return (time + self.time_delta, self.priority, self.agent_id)
        # 3. else: return None
        raise NotImplementedError("TODO: implement")


# ============================================================
# StrategicAgent — directional informed trader
# ============================================================

class StrategicAgent():
    """Places market + limit orders in a chosen direction.

    Key behaviors:
        - At reset(), randomly picks direction ('buy' or 'sell')
        - If direction='sell': market BUY + limit SELL at best_bid+1
        - If direction='buy': market SELL + limit BUY at best_ask-1
        - Events at fixed time_delta intervals

    Event protocol:
        initial_event() -> (start_time, priority=2, 'strategic_agent')
        generate_order(lob, time) -> [MarketOrder, LimitOrder] or None
        new_event(t, agent_id) -> (t+time_delta, priority, agent_id) or None
    """
    def __init__(self, start_time, time_delta, market_volume, limit_volume,
                 terminal_time, rng, priority=-1):
        self.agent_id = 'strategic_agent'
        self.start_time = start_time
        self.time_delta = time_delta
        self.market_order_volume = market_volume
        self.limit_order_volume = limit_volume
        self.terminal_time = terminal_time
        self.rng = rng
        self.priority = priority
        self.direction = None  # set in reset()

    def generate_order(self, lob, time):
        """Generate market + limit order pair based on direction.

        Returns:
            list of [MarketOrder, LimitOrder] or None
        """
        # TODO:
        # 1. if (time - self.start_time) % self.time_delta != 0: return None
        # 2. if self.direction == 'sell':
        #    a. limit_price = best_bid + 1
        #    b. return [MarketOrder(agent_id, 'bid', market_order_volume, time),
        #              LimitOrder(agent_id, 'ask', limit_price, limit_order_volume, time)]
        # 3. elif self.direction == 'buy':
        #    a. limit_price = best_ask - 1
        #    b. return [MarketOrder(agent_id, 'ask', market_order_volume, time),
        #              LimitOrder(agent_id, 'bid', limit_price, limit_order_volume, time)]
        # 4. else: raise ValueError
        raise NotImplementedError("TODO: implement")

    def reset(self):
        """Reset state and randomize direction."""
        # TODO: self.direction = self.rng.choice(['buy', 'sell'])
        raise NotImplementedError("TODO: implement")

    def new_event(self, time, event):
        """Return next event at time + time_delta, or None if past terminal.

        Returns:
            tuple (time, priority, agent_id) or None
        """
        # TODO:
        # 1. assert self.start_time <= time, event == self.agent_id
        # 2. if time < self.terminal_time: return (time + self.time_delta, self.priority, self.agent_id)
        # 3. else: return None
        raise NotImplementedError("TODO: implement")

    def initial_event(self):
        """Returns: (start_time, priority, 'strategic_agent')"""
        return (self.start_time, self.priority, self.agent_id)


# ============================================================
# ExecutionAgent — base class for all execution agents
# ============================================================

class ExecutionAgent():
    """Base class for agents that sell a fixed inventory.

    Key behaviors:
        - Tracks: volume (remaining), initial_volume, active_volume (on book),
                  cummulative_reward, limit_sells, market_sells, market_buys
        - Reward formula: (cash - reference_bid_price * volume) / initial_volume
        - reference_bid_price: set from LOB best_bid when first order is placed
        - terminated when volume == 0

    Methods:
        update_position_from_message_list(msgs) -> (reward, terminated)
        sell_remaining_position(lob, time) -> list of orders
    """
    def __init__(self, volume, agent_id, priority=0):
        self.initial_volume = volume
        self.volume = volume
        self.agent_id = agent_id
        self.priority = priority
        self.active_volume = 0
        self.cummulative_reward = 0
        self.reference_bid_price = None
        self.limit_sells = 0
        self.limit_buys = 0
        self.market_sells = 0
        self.market_buys = 0

    def reset(self):
        """Reset all tracking state to initial values."""
        # TODO:
        # self.volume = self.initial_volume
        # self.active_volume = 0
        # self.cummulative_reward = 0
        # self.reference_bid_price = None
        # self.market_buys = 0
        # self.market_sells = 0
        # self.limit_buys = 0   (note: the original code also has limit_buys)
        # self.limit_sells = 0
        raise NotImplementedError("TODO: implement")

    def get_reward(self, cash, volume):
        """Compute normalized reward.

        Formula: (cash - volume * reference_bid_price) / initial_volume

        Args:
            cash: execution cash received (positive for sells)
            volume: number of lots involved

        Returns:
            float: normalized reward
        """
        # TODO:
        # 1. assert self.reference_bid_price is not None
        # 2. return (cash - volume * self.reference_bid_price) / self.initial_volume
        raise NotImplementedError("TODO: implement")

    def update_position_from_message_list(self, message_list):
        """Process all messages and update position.

        Contract:
            - Handles: LimitOrderFill, MarketOrderFill, PassiveFill,
                       CancellationMessage, CancellationByPriceVolumeMessage, ModificationConfirmation
            - For market fills where agent is the aggressor: updates market_sells/buys
            - For passive fills (agent's limit order hit): updates limit_sells
            - For cancellations: updates active_volume only (no reward)
            - terminated = True when self.volume == 0

        Returns:
            tuple: (total_reward: float, terminated: bool)
        """
        # TODO:
        # 1. rewards = [self.update_position(m) for m in message_list]
        # 2. assert self.volume >= 0
        # 3. terminated = (self.volume == 0)
        # 4. return (sum(rewards), terminated)
        raise NotImplementedError("TODO: implement")

    def update_position(self, fill_message):
        """Process a single fill message. Called by update_position_from_message_list.

        Returns:
            float: reward from this fill
        """
        # TODO:
        # 0. assert active_volume >= 0, volume >= 0, etc.
        # 1. if type == 'modification': pass (print warning)
        # 2. elif type == 'cancellation_by_price_volume':
        #    - if order.agent_id == self.agent_id: self.active_volume -= filled_volume
        # 3. elif type == 'limit':
        #    - if agent_id == self.agent_id: self.active_volume += volume
        # 4. elif type == 'cancellation':
        #    - if order.agent_id == self.agent_id: self.active_volume -= volume
        # 5. elif type == 'market':
        #    a. active fill (order.agent_id == self.agent_id):
        #       - assert side == 'bid' (this agent only sells)
        #       - side=='bid': volume -= filled_volume, market_sells += filled_volume
        #         reward = get_reward(execution_price, filled_volume)
        #         cummulative_reward += reward
        #    b. passive fill (self.agent_id in passive_fills):
        #       - assert side == 'ask'
        #       - compute cash = sum(m.filled_volume * m.order.price), vol = sum(m.filled_volume)
        #       - side=='ask': active_volume -= vol, volume -= vol, limit_sells += vol
        #         reward = get_reward(cash, vol), cummulative_reward += reward
        #    c. return reward
        # 6. else: raise ValueError
        # 7. (for non-market types) return 0
        raise NotImplementedError("TODO: implement")

    def sell_remaining_position(self, lob, time):
        """Cancel all active orders and market-sell remaining volume.

        Contract:
            - First: Cancellation for each order in lob.order_map_by_agent[agent_id]
            - Then: MarketOrder(side='bid', volume=self.volume)

        Returns:
            list of [Cancellation, ..., MarketOrder]
        """
        # TODO:
        # 1. assert self.agent_id, self.volume > 0
        # 2. order_list = []
        # 3. for order_id in lob.order_map_by_agent[self.agent_id]:
        #    → order_list.append(Cancellation(self.agent_id, order_id, time))
        # 4. order_list.append(MarketOrder(self.agent_id, 'bid', self.volume, time))
        # 5. return order_list
        raise NotImplementedError("TODO: implement")


# ============================================================
# MarketAgent — immediate market sell
# ============================================================

class MarketAgent(ExecutionAgent):
    """Sells entire volume with a single market order immediately.

    Event protocol:
        initial_event() -> (start_time, 0, 'market_agent')
        generate_order(lob, time) -> [MarketOrder] on first call, None after
        new_event(t, agent_id) -> None
    """
    def __init__(self, volume, start_time, priority):
        super().__init__(volume, 'market_agent', priority)
        self.start_time = start_time
        self.terminal_time = start_time  # terminates immediately

    def generate_order(self, lob, time):
        """Generate a market sell order for entire volume (once).

        Contract:
            - Sets reference_bid_price from lob.get_best_price('bid')
            - Returns [MarketOrder(side='bid', volume=self.volume)]
            - Returns None on subsequent calls

        Returns:
            list of [MarketOrder] or None
        """
        # TODO:
        # 1. if time == self.start_time:
        #    a. self.reference_bid_price = lob.get_best_price('bid')
        #    b. return [MarketOrder(self.agent_id, 'bid', self.volume, time)]
        # 2. else: return None
        raise NotImplementedError("TODO: implement")

    def get_observation(self, time, lob):
        return None

    def new_event(self, time, event):
        return None

    def initial_event(self):
        return (self.start_time, 0, self.agent_id)


# ============================================================
# SubmitAndLeaveAgent (sl_agent)
# ============================================================

class SubmitAndLeaveAgent(ExecutionAgent):
    """Places a limit sell at best_ask at start, waits, then market-sells remaining at terminal.

    Event protocol:
        initial_event() -> (start_time, priority, 'sl_agent')
        generate_order(lob, time) -> limit order at start, sell_remaining at terminal
        new_event(t, agent_id) -> (terminal_time, priority, agent_id)
    """
    def __init__(self, volume, start_time, terminal_time, priority):
        super().__init__(volume, 'sl_agent', priority)
        self.start_time = start_time
        self.terminal_time = terminal_time

    def generate_order(self, lob, time):
        """At start: place limit sell at best_ask. At terminal: sell remaining.

        Returns:
            list of orders
        """
        # TODO:
        # 1. assert self.volume >= 0, self.active_volume >= 0, 0 <= time <= terminal_time
        # 2. if time == self.start_time:
        #    a. self.reference_bid_price = lob.get_best_price('bid')
        #    b. limit_price = lob.get_best_price('ask')  (place_at_best_ask=True)
        #    c. return [LimitOrder(agent_id, 'ask', limit_price, self.initial_volume, time)]
        # 3. elif time == self.terminal_time:
        #    → return self.sell_remaining_position(lob, time)
        # 4. else: raise ValueError
        raise NotImplementedError("TODO: implement")

    def get_observation(self, time, lob):
        return None

    def new_event(self, time, event):
        """Returns (terminal_time, priority, agent_id) after first event.

        Returns:
            tuple or None
        """
        # TODO:
        # 1. assert event == self.agent_id, time == self.start_time, self.volume > 0
        # 2. return (self.terminal_time, self.priority, self.agent_id)
        raise NotImplementedError("TODO: implement")

    def initial_event(self):
        return (self.start_time, self.priority, self.agent_id)


# ============================================================
# LinearSubmitLeaveAgent (linear_sl_agent)
# ============================================================

class LinearSubmitLeaveAgent(ExecutionAgent):
    """Splits volume evenly across time intervals, limit-selling each slice.

    Key behaviors:
        - volume_per_interval = volume / (terminal_time / time_delta)
        - Each interval: cancel old limit + place new at best_ask (or best_bid+1)
        - At terminal_time: sell_remaining_position
        - Reward accumulates as fills happen

    Event protocol:
        initial_event() -> (start_time, priority, 'linear_sl_agent')
        generate_order(lob, time) -> limit/cancel orders per interval
        new_event(t, agent_id) -> (t+time_delta, priority, agent_id) or (terminal_time, ...)
    """
    def __init__(self, volume, start_time, time_delta, terminal_time, priority):
        super().__init__(volume, 'linear_sl_agent', priority)
        self.start_time = start_time
        self.time_delta = time_delta
        self.terminal_time = terminal_time
        # TODO: compute in __init__:
        # 1. time_steps = (terminal_time - start_time) / time_delta
        # 2. self.place_at_best_ask = True
        # 3. if volume >= time_steps:
        #      self.volume_slice = int(volume / time_steps)
        #      self.submit_and_leave = False
        #    else:
        #      self.submit_and_leave = True

    def generate_order(self, lob, time):
        """Generate limit/cancel orders for current time step.

        Contract:
            - At start_time: place limit sell for volume_per_interval at best_bid+1
            - At each subsequent time_delta: cancel previous + place new
            - At terminal_time: sell_remaining_position

        Returns:
            list of orders or None
        """
        # TODO:
        # 1. assert self.volume > 0, time >= self.start_time
        # 2. if (time - self.start_time) % self.time_delta != 0: return None
        # 3. if time == self.start_time:
        #    a. self.reference_bid_price = lob.get_best_price('bid')
        #    b. limit_price = best_ask (if place_at_best_ask and not NaN) else best_bid+1
        #    c. if self.submit_and_leave:
        #       return [LimitOrder(agent_id, 'ask', limit_price, self.initial_volume, time)]
        #    d. else:
        #       return [LimitOrder(agent_id, 'ask', limit_price, self.volume_slice, time)]
        # 4. elif time < self.terminal_time:
        #    a. if self.submit_and_leave: pass (no action needed)
        #    b. else: limit_price = best_bid+1
        #       return [LimitOrder(agent_id, 'ask', limit_price, self.volume_slice, time)]
        # 5. elif time == self.terminal_time:
        #    → return self.sell_remaining_position(lob, time)
        raise NotImplementedError("TODO: implement")

    def get_observation(self, time, lob):
        return None

    def new_event(self, time, event):
        """Return next event at time+time_delta, or terminal_time.

        Returns:
            tuple (time, priority, agent_id) or None
        """
        # TODO:
        # 1. assert event == self.agent_id, time <= terminal_time, time >= start_time
        # 2. assert (time - start_time) % time_delta == 0, self.volume > 0
        # 3. if self.submit_and_leave:
        #    return (self.terminal_time, self.priority, self.agent_id)
        # 4. else:
        #    return (time + self.time_delta, self.priority, self.agent_id)
        raise NotImplementedError("TODO: implement")

    def initial_event(self):
        return (self.start_time, self.priority, self.agent_id)


# ============================================================
# RLAgent — RL-controlled execution agent
# ============================================================

class RLAgent(ExecutionAgent):
    """RL-controlled agent that distributes sell volume across price levels.

    Key behaviors:
        - Action is a simplex (sum=1, all>=0) over action_book_levels + 2 dimensions
        - Last 2 action dims: market order volume and inactive (hold) volume
        - generate_order: converts action probabilities to integer volumes via rounding
        - Leftover volume (from rounding) goes to inactive level
        - MUST cancel outside-range orders BEFORE placing new ones (budget constraint)
        - get_observation: returns feature vector for the neural network
        - At terminal_time: sell_remaining_position

    Action space:
        [level_1, level_2, ..., level_n, market, inactive]
        - level_i: fraction of volume to place at best_bid + i
        - market: fraction to sell immediately via market order
        - inactive: fraction to hold (not place)

    Observation features (when drop_feature=None):
        - Time features: time_left, volume_left
        - Price features: bid_price_drift, mid_price_drift, spread
        - Volume features: bid_volumes, ask_volumes (observation_book_levels each), imbalance
        - Order features: order_distribution, queue levels, queue positions
        - Flow features: market/limit/cancellation imbalances

    Event protocol:
        initial_event() -> (start_time, priority=0, 'rl_agent')
        generate_order(lob, time, action) -> list of orders
        new_event(t, agent_id) -> (t+time_delta, priority, agent_id) or None
    """
    def __init__(self, action_book_levels, observation_book_levels, volume,
                 terminal_time, start_time, time_delta, priority,
                 initial_shape_file=None, drop_feature=None):
        super().__init__(volume, 'rl_agent', priority)
        self.action_book_levels = action_book_levels
        self.observation_book_levels = observation_book_levels
        self.start_time = start_time
        self.terminal_time = terminal_time
        self.time_delta = time_delta
        self.drop_feature = drop_feature

        # Action space: [level_1, ..., level_n, market, inactive]
        self.action_space_length = action_book_levels + 2

        # TODO: observation_space_length calculation:
        # base = 6 + 4 + 6 + 5 + 5 + 2*int(volume) + 1
        #   6: time/terminal, volume/initial, bid_drift, mid_drift, spread, imbalance (but imbalance is in the volume group)
        #   actual breakdown: 6(time,vol,bid_drift,mid_drift,spread) + 4(mo_imb, lo_imb, cancel_imb, delta_drift) + 6(order_dist: obs_levels+1+1) + 5(bid_vols) + 5(ask_vols) + 2*volume(levels+queues) + 1(imbalance)
        # base = 6 + 4 + 6 + 5 + 5 + 2*int(volume) + 1
        # if drop_feature == 'volume': base = base - 10 - 1  (remove bid/ask volumes 5 each + imbalance 1 = 11)
        # if drop_feature == 'order_info': base = base - 2*int(volume) - observation_book_levels - 2
        # if drop_feature == 'drift': base -= 3; base -= 2; base -= 1  (remove mo_imb+lo_imb+delta_drift=3, bid_drift+mid_drift=2, cancel_imb=1, total 6)
        self.observation_space_length = None  # TODO: compute using the formula above

        # Load initial shape for normalization
        if initial_shape_file is not None:
            # TODO: self.initial_shape = (np.load(file)['bidv'] + np.load(file)['askv']) / 2
            self.initial_shape = None
        else:
            self.initial_shape = 20  # default

        self.orders_within_range = set()
        self.reference_bid_price = None
        self.reference_mid_price = None
        # TODO: self.start_at_best_price = True

    def generate_order(self, lob, time, action):
        """Convert action probabilities into LOB orders.

        Contract:
            - action must sum to ~1 and all >= 0
            - Computes target volumes: np.round(action[i] * self.volume) for each level
            - Leftover from rounding goes to inactive (last level)
            - Step 1: Cancel orders OUTSIDE the action range
            - Step 2: For each level, compute diff = target - current
            - Step 3: Place new limit orders or cancel excess
            - Budget constraint: limit_vol + market_vol <= free_budget
            - At terminal_time: sell_remaining_position
            - Price for level i: best_bid + i

        Args:
            lob: LimitOrderBook
            time: float
            action: np.array of shape (action_space_length,), simplex

        Returns:
            list of orders or None
        """
        # TODO:
        # 1. assert start_time <= time <= terminal_time
        # 2. assert (time - start_time) % time_delta == 0
        # 3. assert len(action) == action_space_length
        #
        # --- if start_time <= time < terminal_time ---
        # 4. assert action >= 0, sum(action) ≈ 1
        # 5. best_bid = lob.get_best_price('bid')
        #
        # 6. compute target_volumes (length = action_space_length):
        #    for l in range(action_space_length):
        #       vol = min(round(action[l] * self.volume), available_volume)
        #       target_volumes.append(vol); available_volume -= vol
        #    target_volumes[-1] += available_volume  (remainder goes to inactive)
        #    assert sum(target_volumes) == self.volume
        #
        # 7. volume_per_level, orders_within_range = self.get_order_allocation(lob, action_book_levels)
        #
        # 8. cancel orders outside the range:
        #    orders_to_cancel = order_map_by_agent[agent_id] - orders_within_range
        #    for order_id in orders_to_cancel:
        #       order_list.append(Cancellation(...)); cancelled_volume += vol
        #    assert cancelled_volume == volume_per_level[-1]
        #
        # 9. volume_per_level.insert(0, 0)  (align index: 0=market, 1..n=levels)
        #
        # 10. iterate over level 0..action_space_length-2:
        #    a. level==0 (market): if target > 0 → MarketOrder('bid', target, time)
        #    b. level>0 (limit): diff = target - current
        #       diff > 0 → LimitOrder('ask', best_bid+level, diff, time)
        #       diff < 0 → CancellationByPriceVolume(insert at beginning of order_list!, 'ask', best_bid+level, -diff, time)
        #
        # 11. Budget constraint: assert l + m <= cancelled_volume + (volume - active_volume)
        # 12. return order_list
        #
        # --- elif time == terminal_time ---
        # 13. return self.sell_remaining_position(lob, time)
        # --- else ---
        # 14. return None
        raise NotImplementedError("TODO: implement")

    def get_observation(self, time, lob):
        """Extract observation features from current LOB state.

        Contract:
            - Sets reference prices on first call
            - Features depend on drop_feature config
            - Returns float32 array of shape (observation_space_length,)

        Feature groups:
            1. Time: time_left (normalized), volume_left (normalized)
            2. Price: bid_drift, mid_drift, spread (all /10)
            3. Volumes: bid_volumes, ask_volumes (normalized by initial_shape)
            4. Imbalance: (sum_bid - sum_ask) / (sum_bid + sum_ask)
            5. Order distribution: agent's volume at each level / self.volume
            6. Queue: level encoding, queue position encoding for each order
            7. Flow: market/limit/cancel imbalances over last time_delta window

        Returns:
            np.ndarray of shape (observation_space_length,), dtype=float32
        """
        # TODO:
        # 1. if time == start_time:
        #    reference_bid_price = best_bid
        #    reference_ask_price = best_ask
        #    reference_mid_price = (bid + ask) / 2
        #
        # 2. basic price features:
        #    bid_price_drift = (best_bid - reference_bid) / 10
        #    mid_price_drift = (mid - reference_mid) / 10
        #    spread = (best_ask - best_bid) / 10
        #
        # 3. volume features (if start_at_best_price):
        #    bid_volumes = lob.data.bid_volumes[-1][:obs_levels]
        #    ask_volumes = lob.data.ask_volumes[-1][:obs_levels]
        #    imbalance = sum(bid-ask) / sum(bid+ask), handle division by zero = 0
        #    normalize: bid_volumes /= initial_shape[spread-1 : spread-1+obs_levels]
        #    likewise for ask_volumes
        #
        # 4. order distribution:
        #    volume_per_level, _ = get_order_allocation(lob, obs_levels, start_at_best_price)
        #    append (volume - active_volume) as inactive
        #    order_dist = array / self.volume (if volume==0, just use float32 directly)
        #
        # 5. queue position encoding:
        #    iterate over level 1..obs_levels, price = best_ask + level - 1 (if start_at_best_price)
        #    for each agent order at that price:
        #      levels.extend([level] * int(volume))
        #      queues.extend(range(pos, pos+volume))
        #    volume_outside = volume - volume_within_range → levels=[obs_levels+1]*outside, queues=[40]*outside
        #    filled = initial_volume - volume → levels=[-obs_levels]*filled, queues=[-40]*filled
        #    normalize: queues /= 40, levels /= (obs_levels+1)
        #
        # 6. flow features (window: time-time_delta to time):
        #    market_order_imbalance = (sum(buys) - sum(sells)) / (sum(buys) + sum(sells))
        #    limit_order_imbalance = likewise for limit_buy/sell
        #    cancellation_imbalance = likewise for cancellation_limit_sell/buy
        #    delta_drift = (mid_now - mid_old) / 10, where mid_old is found using bisect at time-delta index
        #
        # 7. assemble observation (based on drop_feature):
        #    - drop_feature == 'drift': observation = [time/T, vol/V, spread] (excluding bid/mid drift)
        #    - otherwise: observation = [time/T, vol/V, bid_drift, mid_drift, spread]
        #    - drop_feature != 'volume': append [imbalance], bid_volumes, ask_volumes
        #    - drop_feature != 'order_info': append order_dist, levels, queues
        #    - drop_feature != 'drift': append mo_imbalance, lo_imbalance, cancel_imbalance, delta_drift
        #
        # 8. return observation (float32)
        raise NotImplementedError("TODO: implement")

    def get_order_allocation(self, lob, n_levels, start_at_best_price=False):
        """Get current volume distribution across price levels.

        Contract:
            - Iterates levels 1..n_levels
            - For each level: sum agent's order volumes at that price
            - Last element: active_volume - sum(volume_per_level) (overflow)
            - Returns set of order_ids within the range

        Returns:
            tuple: (volume_per_level: list, orders_within_range: set)
        """
        # TODO:
        # 1. best_bid = lob.get_best_price('bid'), best_ask = lob.get_best_price('ask')
        # 2. volume_per_level = [], orders_within_range = set()
        # 3. for level in range(1, n_levels+1):
        #    a. if start_at_best_price: price = best_ask + level - 1
        #       else: price = best_bid + level
        #    b. orders_on_level = 0
        #    c. if price in lob.price_map['ask']:
        #       for order_id in lob.price_map['ask'][price]:
        #         if order_map[order_id].agent_id == self.agent_id:
        #           orders_on_level += volume; orders_within_range.add(order_id)
        #    d. volume_per_level.append(orders_on_level)
        # 4. add overflow volume: volume_per_level.append(self.active_volume - sum(volume_per_level))
        # 5. assert sum(volume_per_level) == self.active_volume
        # 6. return (volume_per_level, orders_within_range)
        raise NotImplementedError("TODO: implement")

    def new_event(self, time, event):
        """Return next event at time + time_delta, or None if past terminal.

        Returns:
            tuple (time, priority, agent_id) or None
        """
        # TODO:
        # 1. assert event == agent_id, time >= start_time, time <= terminal_time
        # 2. assert time % time_delta == 0
        # 3. if time <= terminal_time - time_delta:
        #    return (time + time_delta, self.priority, self.agent_id)
        # 4. else: return None
        raise NotImplementedError("TODO: implement")

    def initial_event(self):
        return (self.start_time, self.priority, self.agent_id)


# ============================================================
# TestAgent — for unit testing the event loop
# ============================================================

class TestAgent():
    """Simple agent for unit testing. Places fixed orders at fixed times.

    Used in test_agents.py to test LinearSubmitLeaveAgent with PriorityQueue.
    """
    def __init__(self, start_time=-1, terminal_time=4, time_delta=1, priority=1, fills=True):
        self.agent_id = 'test_agent'
        self.start_time = start_time
        self.terminal_time = terminal_time
        self.time_delta = time_delta
        self.priority = priority
        self.fills = fills

    def generate_order(self, lob, time):
        """Generate deterministic test orders based on time.

        Returns:
            list of orders
        """
        # TODO:
        # 1. if time == start_time:
        #    return [LimitOrder(agent_id, 'bid', 100, 1, time),
        #            LimitOrder(agent_id, 'ask', 101, 1, time)]
        # 2. elif time <= terminal_time:
        #    best_bid = lob.get_best_price('bid')
        #    if self.fills:
        #      return [MarketOrder(agent_id, 'ask', 2, time),
        #              LimitOrder(agent_id, 'bid', best_bid+1, 1, time),
        #              LimitOrder(agent_id, 'ask', best_bid+2, 1, time)]
        #    else:
        #      return [LimitOrder(agent_id, 'bid', best_bid, 1, time)]
        # 3. else: raise ValueError
        raise NotImplementedError("TODO: implement")

    def new_event(self, time, event):
        """Returns next event or None."""
        # TODO:
        # 1. assert event == agent_id, time >= start_time, time <= terminal_time
        # 2. if time < terminal_time: return (time + time_delta, priority, agent_id)
        # 3. else: return None
        raise NotImplementedError("TODO: implement")

    def initial_event(self):
        return (self.start_time, self.priority, self.agent_id)

    def reset(self):
        pass
