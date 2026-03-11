"""
Limit Order Book — Rewrite Scaffold

Original: limit_order_book/limit_order_book.py
Contract test: notebooks/contract_test_lob.ipynb

All class/method signatures match the original exactly.
Fill in the logic, then run contract tests to verify correctness.
"""
from sortedcontainers import SortedDict, SortedList
from copy import deepcopy
from operator import neg
import numpy as np
import pandas as pd
import warnings


# ============================================================
# Helper
# ============================================================

class DynamicDict:
    """Stores messages grouped by agent_id.

    Usage:
        dd = DynamicDict()
        dd.add('agent_a', msg1)
        dd.add('agent_a', msg2)
        dd.messages  # {'agent_a': [msg1, msg2]}
    """
    def __init__(self):
        self.messages = {}

    def add(self, agent_id, message):
        """Append message to the list for agent_id. Create list if first message."""
        # TODO:
        # 1. if agent_id already in self.messages → append message to existing list
        # 2. else → create new list [message] for that agent_id
        raise NotImplementedError("TODO: implement")


# ============================================================
# Order Types
# ============================================================

class Order:
    """Base class for all order types.

    Attributes:
        agent_id (str): who sent the order
        type (str): 'limit' | 'market' | 'cancellation' | 'cancellation_by_price_volume' | 'modification'
        time (float): event time
    """
    def __init__(self, agent_id, type, time):
        self.agent_id = agent_id
        self.type = type
        self.time = time


class LimitOrder(Order):
    """A limit order placed on the book.

    Contract:
        - side in ['bid', 'ask']
        - volume > 0
        - volume is not None
        - order_id is None initially; assigned by LimitOrderBook.handle_limit_order()
        - Bid price must be < best ask (if ask side exists)
        - Ask price must be > best bid (if bid side exists)

    Attributes:
        side (str): 'bid' or 'ask'
        price (float): limit price
        volume (float): order size
        order_id (int|None): assigned after insertion
    """
    def __init__(self, agent_id, side, price, volume, time):
        super().__init__(agent_id, 'limit', time)
        assert side in ['bid', 'ask'], "side must be bid or ask"
        assert volume is not None, f"volume is None for order at time={time}"
        assert volume > 0, f"volume must be positive, got {volume}"
        self.side = side
        self.price = price
        self.volume = volume
        self.order_id = None
        self.type = 'limit'

    def __repr__(self):
        return f'LO(agent: {self.agent_id}, side: {self.side}, price: {self.price}, volume: {self.volume}, order_id: {self.order_id}, time: {self.time})'


class MarketOrder(Order):
    """A market order that matches against the opposite side.

    Contract:
        - side in ['bid', 'ask']
        - volume > 0
        - side='bid' means SELL (hits bids), side='ask' means BUY (hits asks)

    Attributes:
        side (str): which side of the book to consume
        volume (float): order size
    """
    def __init__(self, agent_id, side, volume, time):
        super().__init__(agent_id, 'market', time)
        assert side in ['bid', 'ask'], "side must be bid or ask"
        assert volume > 0, "volume must be positive"
        self.side = side
        self.volume = volume
        self.type = 'market'

    def __repr__(self):
        return f'MO(side: {self.side}, volume: {self.volume}, time: {self.time})'


class CancellationByPriceVolume(Order):
    """Cancel agent's own orders at a given price, up to a given volume.

    Contract:
        - Cancels in LIFO order (last order first) within the agent's orders at that price
        - If cancel volume > agent's volume at that price, partial_fill=True in message
        - If cancel volume < last order's volume, that order gets a Modification (not full cancel)
        - Only cancels orders belonging to the same agent_id

    Attributes:
        side (str): 'bid' or 'ask'
        price (float): price level to cancel at
        volume (float): how much to cancel
    """
    def __init__(self, agent_id, side, price, volume, time):
        super().__init__(agent_id, 'cancellation_by_price_volume', time)
        assert side in ['bid', 'ask'], "side must be bid or ask"
        assert volume > 0, "volume must be positive"
        self.side = side
        self.price = price
        self.volume = volume
        self.type = 'cancellation_by_price_volume'

    def __repr__(self):
        return f'CBPV(agent: {self.agent_id}, side: {self.side}, price: {self.price}, volume: {self.volume}, time: {self.time})'


class Cancellation(Order):
    """Cancel a specific order by order_id.

    Contract:
        - order_id must exist in order_map
        - agent_id must match the order's agent_id
        - Removes from price_map, order_map, order_map_by_agent, price_volume_map
        - If price level becomes empty, remove the key

    Attributes:
        order_id (int): which order to cancel
    """
    def __init__(self, agent_id, order_id, time):
        super().__init__(agent_id, 'cancellation', time)
        assert order_id >= 0, "order id must be positive"
        self.order_id = order_id
        self.agent_id = agent_id
        self.type = 'cancellation'

    def __repr__(self):
        return f'Cancellation(agent_id={self.agent_id}, order_id={self.order_id})'


class Modification(Order):
    """Reduce an existing order's volume.

    Contract:
        - new_volume must be < current volume
        - new_volume must be > 0
        - Does NOT change queue position
        - Updates order_map and price_volume_map

    Attributes:
        order_id (int): which order to modify
        volume (float): the NEW volume (not the delta)
    """
    def __init__(self, agent_id, order_id, new_volume, time):
        super().__init__(agent_id, 'modification', time)
        assert order_id >= 0, "order id must be positive"
        assert new_volume > 0, "volume must be positive"
        self.order_id = order_id
        self.volume = new_volume
        self.type = 'modification'

    def __repr__(self):
        return f'Modification(agent_id={self.agent_id}, order_id={self.order_id}, volume={self.volume}, time={self.time})'


# ============================================================
# Message Types (returned by LimitOrderBook.process_order)
# ============================================================

class LimitOrderFill():
    """Returned when a limit order is inserted into the book.

    Attributes:
        order_id (int): assigned ID
        price (float): limit price
        volume (float): order volume
        side (str): 'bid' or 'ask'
        agent_id (str): who placed the order
    """
    def __init__(self, order_id, price, volume, side, agent_id):
        self.order_id = order_id
        self.price = price
        self.volume = volume
        self.side = side
        self.agent_id = agent_id
        self.type = 'limit'

    def __repr__(self):
        return f'FillLO(order_id={self.order_id}, price={self.price}, volume={self.volume}, side={self.side}, agent_id={self.agent_id})'


class PassiveFill():
    """Returned for each resting limit order that gets hit by a market order.

    Contract:
        - filled_volume > 0
        - partial_fill=True → order still in book with reduced volume
        - partial_fill=False → order removed from book entirely

    Attributes:
        order: the original LimitOrder object
        filled_volume (float): how much was filled
        partial_fill (bool): True if order partially filled (still in book)
    """
    def __init__(self, order, filled_volume, partial_fill):
        assert filled_volume > 0, "filled volume must be positive"
        self.order = order
        self.filled_volume = filled_volume
        self.partial_fill = partial_fill
        self.type = 'passive_limit'

    def __repr__(self):
        tag = 'partial_fill' if self.partial_fill else 'full_fill'
        return f'PassiveFill(filled_volume={self.filled_volume}, price={self.order.price}, id={self.order.order_id}, side={self.order.side}, {tag})'


class MarketOrderFill():
    """Returned when a market order is processed.

    Attributes:
        order: the original MarketOrder object
        filled_volume (float): total volume matched
        execution_price (float): sum of (price * volume) for each fill
        partial_fill (bool): True if some market volume was unfilled
        passive_fills (dict): {agent_id: [PassiveFill, ...]} for each counterparty
    """
    def __init__(self, order, filled_volume, execution_price, partial_fill, passive_fills):
        self.order = order
        self.filled_volume = filled_volume
        self.execution_price = execution_price
        self.passive_fills = passive_fills
        self.partial_fill = partial_fill
        self.type = 'market'

    def __repr__(self):
        return f'FillMO(filled_volume={self.filled_volume}, execution_price={self.execution_price}, side={self.order.side})'


class CancellationMessage():
    """Returned when a single order is cancelled by order_id.

    Attributes:
        order: the Cancellation order
        price (float): price of the cancelled order
        side (str): 'bid' or 'ask'
        volume (float): volume that was cancelled
    """
    def __init__(self, order, price, side, volume):
        self.order = order
        self.price = price
        self.side = side
        self.volume = volume
        self.type = 'cancellation'

    def __repr__(self):
        return f'CancellationConf(order_id={self.order.order_id}, agent_id={self.order.agent_id}, side={self.side}, price={self.price}, volume={self.volume})'


class CancellationByPriceVolumeMessage():
    """Returned when cancellation_by_price_volume is processed.

    Attributes:
        order: the CancellationByPriceVolume order
        affected_orders (list): list of CancellationMessage/ModificationConfirmation
        filled_volume (float): total volume actually cancelled
        partial_fill (bool): True if requested volume > available agent volume
        price (float): the price level
    """
    def __init__(self, order, affected_orders, filled_volume, partial_fill, price):
        self.order = order
        self.affected_orders = affected_orders
        self.filled_volume = filled_volume
        self.partial_fill = partial_fill
        self.price = price
        self.type = 'cancellation_by_price_volume'

    def __repr__(self):
        tag = 'partial_fill' if self.partial_fill else 'full_fill'
        return f'CancellationPV(filled_volume={self.filled_volume}, price={self.price}, {tag})'


class ModificationConfirmation():
    """Returned when an order's volume is reduced.

    Contract:
        - new_volume <= old_volume

    Attributes:
        order: the Modification order
        new_volume (float): volume after modification
        old_volume (float): volume before modification
        side (str): 'bid' or 'ask'
    """
    def __init__(self, order, new_volume, old_volume, side):
        assert new_volume <= old_volume, "new volume must be smaller than old volume"
        self.order = order
        self.new_volume = new_volume
        self.old_volume = old_volume
        self.type = 'modification'
        self.side = side

    def __repr__(self):
        return f'ModificationConf(agent_id={self.order.agent_id}, order_id={self.order.order_id}, new_volume={self.new_volume}, old_volume={self.old_volume}, time={self.order.time}, side={self.side})'


# ============================================================
# Data (logging)
# ============================================================

class Data():
    """Stores time-series data of the order book state.

    Contract:
        - If multiple orders arrive at the same timestamp, the LAST state overwrites (not append)
        - Volume counters (market_buy, market_sell, etc.) ACCUMULATE within same timestamp
        - level2 prices/volumes are recorded as arrays of length `level`
    """
    def __init__(self, level):
        self.level = level
        self.reset()

    def reset(self):
        self.orders = []
        self.bid_prices = []
        self.ask_prices = []
        self.bid_volumes = []
        self.ask_volumes = []
        self.best_bid_prices = []
        self.best_ask_prices = []
        self.best_bid_volumes = []
        self.best_ask_volumes = []
        self.market_buy = []
        self.market_sell = []
        self.limit_buy = []
        self.limit_sell = []
        self.cancellation_limit_buy = []
        self.cancellation_limit_sell = []
        self.time_stamps = []


# ============================================================
# LimitOrderBook
# ============================================================

class LimitOrderBook:
    """The core limit order book engine.

    Data structures:
        price_map          : {side: SortedDict of price -> SortedList of order_ids}
                             bid side uses SortedDict(neg) for descending order
        order_map          : {order_id: LimitOrder object}
        order_map_by_agent : {agent_id: set of order_ids}
        price_volume_map   : {side: SortedDict of price -> aggregate volume}
                             Always maintained, even in only_volumes mode
        data               : Data object for logging

    Invariants (must hold after every operation):
        1. price_volume_map[side][price] == sum of order volumes at that price in price_map
        2. All order_ids in order_map_by_agent exist in order_map (and vice versa)
        3. All volumes > 0
        4. best_bid < best_ask (if both sides non-empty)
        5. Empty price levels are removed from both price_map and price_volume_map

    Args:
        list_of_agents: list of agent_id strings
        level: how many price levels to track in level2/logging
        only_volumes: if True, skip order_map/price_map (faster, but no order tracking)
    """
    def __init__(self, list_of_agents=[], level=10, only_volumes=False):
        self.level = level
        self.registered_agents = list_of_agents
        self.only_volumes = only_volumes
        self.update_n = 0
        self.data = Data(level=level)
        self.time = -np.inf
        self.log_everything = True

        # Always maintained
        self.price_volume_map = {'bid': SortedDict(neg), 'ask': SortedDict()}

        # Only maintained if only_volumes=False
        if not only_volumes:
            self.price_map = {'bid': SortedDict(neg), 'ask': SortedDict()}
            self.order_map = {}
            self.order_map_by_agent = {agent_id: set() for agent_id in list_of_agents}

    def _logging(self, order, msg=None):
        """Record book state after processing an order.

        Contract:
            - If order.time > self.time: append new entries to all data lists
            - If order.time == self.time: overwrite LAST entry (state), but ACCUMULATE volumes
            - Updates self.time = order.time
        """
        # TODO:
        # 1. self.data.orders.append(order)
        # 2. Get current book state: level2('bid'), level2('ask'), get_best_price, volume_at_price
        # 3. if order.time > self.time:  (new timestamp)
        #    a. append time_stamps, bid_prices, ask_prices, bid_volumes, ask_volumes
        #    b. append best_bid_prices, best_ask_prices, best_bid_volumes, best_ask_volumes
        #    c. Initialize all fields based on order.type (note: each type must append values for **all** fields; non-matching fields append 0):
        #       - type=='market': side=='bid' → market_sell=vol, market_buy=0 ; side=='ask' → vice versa
        #           + limit_buy=0, limit_sell=0, cancellation_limit_buy=0, cancellation_limit_sell=0
        #       - type=='limit': side=='bid' → limit_buy=vol, limit_sell=0 ; side=='ask' → vice versa
        #           + market_buy=0, market_sell=0, cancellation_limit_buy=0, cancellation_limit_sell=0
        #       - type=='cancellation': use msg.side and msg.volume to update cancellation_limit_buy/sell
        #           + market_buy=0, market_sell=0, limit_buy=0, limit_sell=0
        #       - type=='modification': filled = msg.old_volume - msg.new_volume, use msg.side to update
        #           + market_buy=0, market_sell=0, limit_buy=0, limit_sell=0
        #       - type=='cancellation_by_price_volume': pass (handled by internal cancel/modification calls)
        # 4. else:  (same timestamp → update last entry)
        #    a. overwrite [-1]: bid_prices, ask_prices, bid_volumes, ask_volumes, best prices/volumes
        #    b. accumulate [-1]: market_buy/sell (type=='market'), limit_buy/sell (type=='limit')
        # 5. self.time = order.time
        raise NotImplementedError("TODO: implement")

    def process_order(self, order, msg=None):
        """Process a single order and return a message.

        Contract:
            - order.agent_id must be in registered_agents
            - order.time >= self.time
            - Dispatches to handle_limit_order / handle_market_order / cancellation / etc.
            - Increments update_n
            - Calls _logging if log_everything=True

        Returns:
            LimitOrderFill | MarketOrderFill | CancellationMessage |
            CancellationByPriceVolumeMessage | ModificationConfirmation | None
        """
        # TODO:
        # 1. assert order.agent_id in self.registered_agents
        # 2. assert order.time >= self.time
        # 3. Dispatch based on order.type:
        #    - 'limit'                     → msg = self.handle_limit_order(order)
        #    - 'market'                    → msg = self.handle_market_order(order)
        #    - 'cancellation'              → msg = self.cancellation(order)
        #    - 'modification'              → msg = self.modification(order)
        #    - 'cancellation_by_price_volume' → msg = self.cancellation_by_price_volume(order)
        #    - else → raise ValueError
        # 4. self.update_n += 1
        # 5. if self.log_everything: self._logging(order, msg)
        # 6. return msg
        raise NotImplementedError("TODO: implement")

    def handle_limit_order(self, order):
        """Insert a limit order into the book.

        Contract:
            - Ask price must be > best bid (if bid side exists)
            - Bid price must be < best ask (if ask side exists)
            - Assigns order_id = self.update_n
            - Adds to price_map, order_map, order_map_by_agent, price_volume_map
            - In only_volumes mode: only updates price_volume_map, returns None

        Returns:
            LimitOrderFill (with assigned order_id) or None (only_volumes mode)
        """
        # TODO:
        # 1. Cross-validation: ask must be > best_bid (if bid side is non-empty), bid must be < best_ask (if ask side is non-empty)
        # 2. Update price_volume_map[side][price] += volume (if new key, set = volume)
        # 3. if self.only_volumes: return None
        # 4. Assign order_id: assert order.order_id is None, then order.order_id = self.update_n
        # 5. Update price_map[side][price]:
        #    - if exists → .add(order_id)
        #    - if not exists → SortedList([order_id])
        # 6. self.order_map[order_id] = order
        # 7. self.order_map_by_agent[agent_id].add(order_id)
        # 8. return LimitOrderFill(order_id, price, volume, side, agent_id)
        raise NotImplementedError("TODO: implement")

    def handle_market_order(self, order):
        """Match a market order against resting orders (FIFO).

        Contract:
            - Consumes orders from best price first, then next level, etc.
            - FIFO within each price level (lowest order_id first)
            - Partial fills: if market volume < order volume, reduce order volume in place
            - Full fills: remove order from all maps
            - execution_price = sum of (price * filled_volume) for each fill
            - If market volume > total available: issues warning, fills what's available
            - passive_fills: DynamicDict mapping agent_id -> [PassiveFill, ...]

        Returns:
            MarketOrderFill or None (only_volumes mode)
        """
        # TODO:
        # --- Phase 1: Update price_volume_map (done in all modes) ---
        # 1. assert side, volume>0, agent_id, price_volume_map[side] is non-empty
        # 2. remaining = order.volume
        # 3. Iterate over prices in price_volume_map[side] (already sorted: bid=descending, ask=ascending):
        #    a. diff = price_volume_map[side][price] - remaining
        #    b. price_volume_map[side][price] = max(diff, 0)
        #    c. remaining = max(-diff, 0)
        #    d. If volume reaches zero → pop price key
        #    e. If remaining==0 → break
        # 4. if remaining > 0: warnings.warn("market volume not fully executed")
        # 5. if self.only_volumes: return None
        #
        # --- Phase 2: Update price_map + order_map (non-only_volumes mode) ---
        # 6. market_volume = order.volume, execution_price = 0, filled_volume = 0
        # 7. passive_fills = DynamicDict()
        # 8. Iterate over prices (same as above):
        #    a. cp_order_ids = deepcopy(price_map[side][price])  # because it will be modified
        #    b. Iterate over each cp_order_id (FIFO):
        #       - cp_order = order_map[cp_order_id]
        #       - if market_volume < cp_order.volume:  (partial fill)
        #           → PassiveFill(partial_fill=True), cp_order.volume -= market_volume
        #           → execution_price += price * market_volume, market_volume = 0, break
        #       - elif market_volume >= cp_order.volume:  (full fill)
        #           → PassiveFill(partial_fill=False)
        #           → remove from price_map, order_map, order_map_by_agent
        #           → execution_price += price * cp_order.volume
        #           → market_volume -= cp_order.volume
        #    c. If price_map[side][price] is empty → pop price key
        #    d. if market_volume == 0 → break
        # 9. return MarketOrderFill(order, filled_volume, execution_price, partial_fill=market_volume>0, passive_fills.messages)
        raise NotImplementedError("TODO: implement")

    def cancellation(self, order):
        """Cancel a specific order by order_id.

        Contract:
            - Not supported in only_volumes mode
            - order_id must exist in order_map
            - agent_id must match
            - Removes from price_map, order_map, order_map_by_agent
            - Updates price_volume_map; removes price key if volume reaches 0

        Returns:
            CancellationMessage
        """
        # TODO:
        # 1. assert not self.only_volumes
        # 2. assert order.agent_id in order_map_by_agent
        # 3. assert order.order_id in order_map
        # 4. assert agent_id matches
        # 5. Get from order_map: price, volume, side
        # 6. price_volume_map[side][price] -= volume
        #    - If reaches zero → pop price key
        # 7. price_map[side][price].remove(order_id)
        # 8. order_map.pop(order_id)
        # 9. order_map_by_agent[agent_id].remove(order_id)
        # 10. If price_map[side][price] is empty → pop price key
        # 11. return CancellationMessage(order, price, side, volume)
        raise NotImplementedError("TODO: implement")

    def cancellation_by_price_volume(self, order):
        """Cancel agent's orders at a price level, LIFO, up to a volume.

        Contract:
            - In only_volumes mode: directly subtract from price_volume_map
            - Iterates agent's orders at that price in REVERSE order (LIFO)
            - For each order: if remaining cancel vol < order vol → Modification
            - Otherwise → Cancellation (full cancel)
            - Recursively calls process_order for each cancellation/modification
            - partial_fill=True in message if requested volume > agent's available volume

        Returns:
            CancellationByPriceVolumeMessage or None (only_volumes mode)
        """
        # TODO:
        # 1. assert agent_id, side, price exist in price_volume_map, volume >= 0
        # 2. if self.only_volumes:
        #    a. price_volume_map[side][price] = max(current - volume, 0)
        #    b. If reaches zero → pop
        #    c. return None
        # 3. volume = order.volume, order_list = []
        # 4. Iterate over order_ids in price_map[side][price] in **reverse** order (LIFO: [::-1]):
        #    - Only process orders with the same agent_id
        #    - if volume == 0: break
        #    - if volume < cp_order.volume:
        #        → order_list.append(Modification(agent_id, cp_order_id, new_volume=cp_order.volume-volume, time))
        #        → volume = 0, break
        #    - elif volume >= cp_order.volume:
        #        → order_list.append(Cancellation(agent_id, cp_order_id, time))
        #        → volume -= cp_order.volume
        # 5. msg_list = [self.process_order(o) for o in order_list]
        # 6. return CancellationByPriceVolumeMessage(order, msg_list, filled_volume=order.volume-volume, price, partial_fill=volume>0)
        raise NotImplementedError("TODO: implement")

    def process_order_list(self, order_list):
        """Process a list of orders sequentially.

        Returns:
            list of messages (one per order)
        """
        # TODO: return [self.process_order(order) for order in order_list]
        raise NotImplementedError("TODO: implement")

    def modification(self, order):
        """Reduce an existing order's volume (does NOT change queue position).

        Contract:
            - Not supported in only_volumes mode
            - order.volume must be < current order volume
            - order.volume must be > 0
            - Updates order_map volume and price_volume_map

        Returns:
            ModificationConfirmation
        """
        # TODO:
        # 1. assert not self.only_volumes
        # 2. assert order.volume <= order_map[order_id].volume (new volume must be smaller)
        # 3. assert order.volume > 0
        # 4. old_volume = order_map[order_id].volume
        # 5. order_map[order_id].volume = order.volume
        # 6. diff = old_volume - order.volume
        # 7. price_volume_map[side][price] -= diff
        # 8. side = order_map[order_id].side
        # 9. return ModificationConfirmation(order, new_volume=order.volume, old_volume=old_volume, side=side)
        raise NotImplementedError("TODO: implement")

    def get_best_price(self, side):
        """Return the best price on a side.

        Returns:
            float: best price, or np.nan if that side is empty
        """
        # TODO:
        # 1. if price_volume_map[side] is empty → return np.nan
        # 2. else → return price_volume_map[side].keys()[0]  (first key of SortedDict)
        raise NotImplementedError("TODO: implement")

    def level2(self, side):
        """Return prices and volumes for the first `self.level` levels.

        Contract:
            - Prices start from best_opposite_side + 1 (if opposite side exists)
            - Or from best_price on own side (if opposite side is empty)
            - Empty levels have volume = 0
            - If both sides empty: returns (nan array, nan array)

        Returns:
            (prices: np.ndarray of shape (level,), volumes: np.ndarray of shape (level,))
        """
        # TODO:
        # 1. Set direction: ask → opposite='bid', sign=+1 ; bid → opposite='ask', sign=-1
        # 2. if opposite side is empty:
        #    a. if own side is also empty → return (nan array, nan array) of size self.level
        #    b. else → best_price = get_best_price(side)
        #       prices = arange(best_price, best_price + sign*self.level, sign)
        # 3. else (opposite side is non-empty):
        #    best_opp = get_best_price(opposite)
        #    prices = arange(best_opp + sign, best_opp + sign + sign*self.level, sign)
        # 4. volumes = [price_volume_map[side][p] if p in map else 0 for p in prices]
        # 5. return (prices, np.array(volumes))
        raise NotImplementedError("TODO: implement")

    def volume_at_price(self, side, price):
        """Return aggregate volume at a specific price.

        Returns:
            float: volume, or np.nan if price not in book
        """
        # TODO:
        # 1. if price not in price_volume_map[side] → return np.nan
        # 2. else → return price_volume_map[side][price]
        raise NotImplementedError("TODO: implement")

    def find_queue_position(self, order_id):
        """Return the volume-weighted FIFO queue position of an order.

        Contract:
            - Queue position = total volume of all orders AHEAD in the queue at same price
            - order_id must exist in order_map

        Returns:
            int: queue position (0 = front of queue)
        """
        # TODO:
        # 1. if order_id not in order_map → raise ValueError
        # 2. order = order_map[order_id], get side, price
        # 3. queue_position = 0
        # 4. Iterate over ids in price_map[side][price] (FIFO order):
        #    a. if id == order_id → return queue_position
        #    b. queue_position += order_map[id].volume
        # 5. If not found → raise ValueError
        raise NotImplementedError("TODO: implement")

    def clear_orders(self, level):
        """Remove all orders beyond `level` ticks from best price (silent, no messages).

        Contract:
            - Bid side: remove orders with price < best_bid - level
            - Ask side: remove orders with price > best_ask + level
            - Updates price_map, order_map, order_map_by_agent, price_volume_map
        """
        # TODO:
        # 1. best_bid = get_best_price('bid'), best_ask = get_best_price('ask')
        # 2. Iterate over prices in price_volume_map['bid']:
        #    - if price < best_bid - level → pop from price_volume_map
        # 3. Similarly iterate over price_volume_map['ask']:
        #    - if price > best_ask + level → pop
        # 4. if self.only_volumes: return None
        # 5. Iterate over prices in price_map['bid']:
        #    - if price < best_bid - level:
        #      a. Iterate over all order_ids at that price
        #      b. order_map_by_agent[agent_id].remove(order_id)
        #      c. order_map.pop(order_id)
        #      d. price_map['bid'].pop(price)
        # 6. Similarly handle ask side: price > best_ask + level
        raise NotImplementedError("TODO: implement")

    def log_to_df(self):
        """Convert logged data to DataFrames.

        Returns:
            (data_df: pd.DataFrame, orders_df: pd.DataFrame, market_orders_df: pd.DataFrame)
        """
        # TODO:
        # 1. data dict: best_bid_price, best_ask_price, best_bid_volume, best_ask_volume
        # 2. vstack bid_prices, ask_prices, bid_volumes, ask_volumes
        # 3. Expand into bid_price_0..level-1, bid_volume_0..level-1, ask_price_0..level-1, ask_volume_0..level-1
        # 4. data['time'] = time_stamps → pd.DataFrame
        # 5. orders dict: type (M/L/C/PC), side, size, price, time → pd.DataFrame
        # 6. market_orders dict: buy, sell, time → pd.DataFrame
        # 7. return (data_df, orders_df, market_orders_df)
        raise NotImplementedError("TODO: implement")
