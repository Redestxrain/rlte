"""
Order Book — fixed-size numpy price grid, pure functions (no class).

Paradigm difference vs original:
  Original:  OrderBook class with SortedDict/SortedList, method-oriented OOP.
  rewrite/:  Identical to original.
  Here:      NO CLASS. The book is a plain dict of numpy arrays (a "state bag").
             All operations are pure functions: state_in -> (state_out, fills).
             The price axis is a fixed-size grid: price = base + tick_idx * tick_size.
             All data lives in contiguous numpy arrays — no Python dicts of deques.
"""
from __future__ import annotations
import numpy as np
from .types import (
    ORDER_DTYPE, FILL_DTYPE,
    BID, ASK, LIMIT, MARKET, CANCEL, CANCEL_LEVEL, MODIFY,
    FILL_LIMIT_ACK, FILL_PASSIVE, FILL_MARKET, FILL_CANCELLED, FILL_MODIFIED,
)

_SIDE_KEY = {BID: 'bid', ASK: 'ask'}
_OPP_SIDE = {BID: ASK, ASK: BID}


# ==============================================================
# Book state — a dict of arrays, NOT an object
# ==============================================================

def create_book(tick_size: float = 1.0, base_price: float = 50.0,
                n_ticks: int = 200, max_queue: int = 500) -> dict:
    """Allocate a fresh order book state."""
    return {
        'bid_volume':  np.zeros(n_ticks, dtype=np.float64),
        'ask_volume':  np.zeros(n_ticks, dtype=np.float64),
        'bid_queue':   np.full((n_ticks, max_queue), -1, dtype=np.int64),
        'ask_queue':   np.full((n_ticks, max_queue), -1, dtype=np.int64),
        'bid_queue_n': np.zeros(n_ticks, dtype=np.int32),
        'ask_queue_n': np.zeros(n_ticks, dtype=np.int32),
        'orders':      {},   # order_id -> {'side': int, 'tick': int, 'volume': float, 'agent_id': str}
        'next_id':     0,
        'tick_size':   tick_size,
        'base_price':  base_price,
        'n_ticks':     n_ticks,
        'max_queue':   max_queue,
        'snapshots':   [],
    }


# ==============================================================
# Price <-> tick index conversion
# ==============================================================

def price_to_tick(book: dict, price: float) -> int:
    """Convert a price to a tick index. Clamp to [0, n_ticks-1]."""
    idx = round((price - book['base_price']) / book['tick_size'])
    return max(0, min(idx, book['n_ticks'] - 1))


def tick_to_price(book: dict, tick: int) -> float:
    """Convert a tick index back to a price."""
    return book['base_price'] + tick * book['tick_size']


# ==============================================================
# Core operations — all pure functions
# ==============================================================

def process_order(book: dict, order_row) -> list:
    """Process one order (a row from a structured array). Return fill dicts."""
    kind = int(order_row['kind'])
    if kind == LIMIT:
        return _handle_limit(book, order_row)
    elif kind == MARKET:
        return _handle_market(book, order_row)
    elif kind == CANCEL:
        return _handle_cancel(book, order_row)
    elif kind == CANCEL_LEVEL:
        return _handle_cancel_level(book, order_row)
    elif kind == MODIFY:
        return _handle_modify(book, order_row)
    else:
        raise ValueError(f"Unknown order kind: {kind}")


def process_batch(book: dict, orders: np.ndarray) -> list:
    """Process an array of orders. Return all fills."""
    if orders is None or len(orders) == 0:
        return []
    fills = []
    for i in range(len(orders)):
        fills.extend(process_order(book, orders[i]))
    return fills


# ==============================================================
# Queries — pure functions on the book state
# ==============================================================

def best_bid_tick(book: dict) -> int | None:
    """Highest tick with bid volume > 0."""
    nonzero = np.nonzero(book['bid_volume'])[0]
    if len(nonzero) == 0:
        return None
    return int(nonzero.max())


def best_ask_tick(book: dict) -> int | None:
    """Lowest tick with ask volume > 0."""
    nonzero = np.nonzero(book['ask_volume'])[0]
    if len(nonzero) == 0:
        return None
    return int(nonzero.min())


def best_bid(book: dict) -> float | None:
    t = best_bid_tick(book)
    return tick_to_price(book, t) if t is not None else None


def best_ask(book: dict) -> float | None:
    t = best_ask_tick(book)
    return tick_to_price(book, t) if t is not None else None


def mid_price(book: dict) -> float | None:
    bb, ba = best_bid(book), best_ask(book)
    if bb is None or ba is None:
        return None
    return (bb + ba) / 2.0


def spread(book: dict) -> float | None:
    bb, ba = best_bid(book), best_ask(book)
    if bb is None or ba is None:
        return None
    return ba - bb


def snapshot(book: dict, n_levels: int = 5) -> np.ndarray:
    """Flat numpy array: [bid_p, bid_v, ..., ask_p, ask_v, ..., mid, spread].
    Shape: (n_levels * 4 + 2,). Ready to feed into a neural network.
    """
    result = np.zeros(n_levels * 4 + 2, dtype=np.float32)

    # Bids: highest ticks with volume
    bid_nz = np.nonzero(book['bid_volume'])[0]
    if len(bid_nz) > 0:
        bid_ticks = np.sort(bid_nz)[::-1][:n_levels]  # descending
        for i, t in enumerate(bid_ticks):
            result[i * 2] = tick_to_price(book, int(t))
            result[i * 2 + 1] = book['bid_volume'][t]

    # Asks: lowest ticks with volume
    ask_offset = n_levels * 2
    ask_nz = np.nonzero(book['ask_volume'])[0]
    if len(ask_nz) > 0:
        ask_ticks = np.sort(ask_nz)[:n_levels]  # ascending
        for i, t in enumerate(ask_ticks):
            result[ask_offset + i * 2] = tick_to_price(book, int(t))
            result[ask_offset + i * 2 + 1] = book['ask_volume'][t]

    # Mid and spread
    m = mid_price(book)
    s = spread(book)
    result[-2] = m if m is not None else 0.0
    result[-1] = s if s is not None else 0.0

    return result


def volume_at_tick(book: dict, side: int, tick: int) -> float:
    """Total volume at a tick on a side. O(1) array lookup."""
    key = 'bid_volume' if side == BID else 'ask_volume'
    if 0 <= tick < book['n_ticks']:
        return float(book[key][tick])
    return 0.0


def imbalance(book: dict, n_levels: int = 5) -> float:
    """Volume imbalance: (bid_vol - ask_vol) / (bid_vol + ask_vol).
    Returns 0 if both sides empty.
    """
    bid_nz = np.nonzero(book['bid_volume'])[0]
    ask_nz = np.nonzero(book['ask_volume'])[0]
    bid_vol = 0.0
    ask_vol = 0.0
    if len(bid_nz) > 0:
        top_bid = np.sort(bid_nz)[::-1][:n_levels]
        bid_vol = float(book['bid_volume'][top_bid].sum())
    if len(ask_nz) > 0:
        top_ask = np.sort(ask_nz)[:n_levels]
        ask_vol = float(book['ask_volume'][top_ask].sum())
    total = bid_vol + ask_vol
    if total < 1e-12:
        return 0.0
    return (bid_vol - ask_vol) / total


def queue_position(book: dict, order_id: int) -> int | None:
    """Position of order_id in its price-level FIFO queue (0-indexed)."""
    if order_id not in book['orders']:
        return None
    info = book['orders'][order_id]
    side_key = 'bid_queue' if info['side'] == BID else 'ask_queue'
    tick = info['tick']
    q_len = book[f"{_SIDE_KEY[info['side']]}_queue_n"][tick]
    queue = book[side_key][tick]
    for i in range(q_len):
        if queue[i] == order_id:
            return i
    return None


# ==============================================================
# Internal handlers
# ==============================================================

def _handle_limit(book: dict, row) -> list:
    """Insert limit order into the grid."""
    side = int(row['side'])
    price = float(row['price'])
    volume = float(row['volume'])
    agent_id = str(row['agent_id'])
    time = float(row['time'])

    tick = price_to_tick(book, price)
    oid = book['next_id']
    book['next_id'] += 1

    side_key = _SIDE_KEY[side]
    vol_key = f'{side_key}_volume'
    q_key = f'{side_key}_queue'
    qn_key = f'{side_key}_queue_n'

    # Add to queue
    q_pos = book[qn_key][tick]
    if q_pos < book['max_queue']:
        book[q_key][tick, q_pos] = oid
        book[qn_key][tick] += 1

    # Add volume
    book[vol_key][tick] += volume

    # Record order
    book['orders'][oid] = {
        'side': side, 'tick': tick, 'volume': volume,
        'agent_id': agent_id, 'price': price,
    }

    return [{
        'kind': FILL_LIMIT_ACK, 'side': side, 'agent_id': agent_id,
        'time': time, 'order_id': oid, 'price': price, 'volume': volume,
    }]


def _handle_market(book: dict, row) -> list:
    """Match a market order against the opposite side (FIFO)."""
    side = int(row['side'])
    remaining = float(row['volume'])
    agent_id = str(row['agent_id'])
    time = float(row['time'])

    opp = _OPP_SIDE[side]
    opp_key = _SIDE_KEY[opp]
    vol_key = f'{opp_key}_volume'
    q_key = f'{opp_key}_queue'
    qn_key = f'{opp_key}_queue_n'

    fills = []
    sub_fills = []
    total_cost = 0.0
    total_filled = 0.0

    # Walk price levels in order
    if opp == ASK:
        # Buy market order -> consume asks from lowest
        ticks = np.nonzero(book[vol_key])[0]
        if len(ticks) > 0:
            ticks = np.sort(ticks)  # ascending
    else:
        # Sell market order -> consume bids from highest
        ticks = np.nonzero(book[vol_key])[0]
        if len(ticks) > 0:
            ticks = np.sort(ticks)[::-1]  # descending

    for tick in ticks:
        if remaining <= 1e-12:
            break
        tick = int(tick)
        price = tick_to_price(book, tick)
        q_len = int(book[qn_key][tick])

        i = 0
        while i < q_len and remaining > 1e-12:
            oid = int(book[q_key][tick, i])
            if oid < 0 or oid not in book['orders']:
                i += 1
                continue

            resting = book['orders'][oid]
            fill_vol = min(remaining, resting['volume'])

            # Passive fill on resting order
            resting['volume'] -= fill_vol
            book[vol_key][tick] -= fill_vol
            remaining -= fill_vol
            total_cost += fill_vol * price
            total_filled += fill_vol

            sub_fills.append((price, fill_vol))

            fills.append({
                'kind': FILL_PASSIVE, 'side': opp,
                'agent_id': resting['agent_id'], 'time': time,
                'order_id': oid, 'price': price,
                'volume': resting['volume'], 'filled_vol': fill_vol,
                'remain_vol': resting['volume'],
            })

            if resting['volume'] <= 1e-12:
                # Remove fully filled order
                book[q_key][tick, i] = -1
                del book['orders'][oid]
                # Compact queue
                _compact_queue(book, opp, tick)
                q_len = int(book[qn_key][tick])
                # Don't increment i — next order shifted into this slot
            else:
                i += 1

        # Remove empty tick level
        if book[vol_key][tick] <= 1e-12:
            book[vol_key][tick] = 0.0

    # Market fill for the aggressor
    avg_price = total_cost / total_filled if total_filled > 1e-12 else 0.0
    fills.append({
        'kind': FILL_MARKET, 'side': side,
        'agent_id': agent_id, 'time': time,
        'order_id': -1, 'price': avg_price,
        'volume': total_filled, 'filled_vol': total_filled,
        'remain_vol': remaining, 'avg_price': avg_price,
        'sub_fills': sub_fills,
    })

    return fills


def _handle_cancel(book: dict, row) -> list:
    """Cancel a specific order by id."""
    oid = int(row['order_id'])
    agent_id = str(row['agent_id'])
    time = float(row['time'])

    if oid not in book['orders']:
        return []

    info = book['orders'][oid]
    side = info['side']
    tick = info['tick']
    volume = info['volume']
    side_key = _SIDE_KEY[side]

    # Remove volume
    book[f'{side_key}_volume'][tick] -= volume
    if book[f'{side_key}_volume'][tick] < 1e-12:
        book[f'{side_key}_volume'][tick] = 0.0

    # Remove from queue
    q_key = f'{side_key}_queue'
    qn_key = f'{side_key}_queue_n'
    q_len = int(book[qn_key][tick])
    for i in range(q_len):
        if book[q_key][tick, i] == oid:
            book[q_key][tick, i] = -1
            break
    _compact_queue(book, side, tick)

    del book['orders'][oid]

    return [{
        'kind': FILL_CANCELLED, 'side': side, 'agent_id': agent_id,
        'time': time, 'order_id': oid, 'price': info['price'],
        'volume': volume,
    }]


def _handle_cancel_level(book: dict, row) -> list:
    """Cancel volume at a price level (LIFO — pop from back of queue)."""
    side = int(row['side'])
    price = float(row['price'])
    cancel_vol = float(row['volume'])
    agent_id = str(row['agent_id'])
    time = float(row['time'])

    tick = price_to_tick(book, price)
    side_key = _SIDE_KEY[side]
    vol_key = f'{side_key}_volume'
    q_key = f'{side_key}_queue'
    qn_key = f'{side_key}_queue_n'

    fills = []
    cancelled = 0.0

    # LIFO: remove from back of queue
    while cancelled < cancel_vol - 1e-12:
        q_len = int(book[qn_key][tick])
        if q_len == 0:
            break

        # Pop last order
        last_idx = q_len - 1
        oid = int(book[q_key][tick, last_idx])
        if oid < 0 or oid not in book['orders']:
            book[q_key][tick, last_idx] = -1
            book[qn_key][tick] -= 1
            continue

        resting = book['orders'][oid]
        vol_to_cancel = min(cancel_vol - cancelled, resting['volume'])

        resting['volume'] -= vol_to_cancel
        book[vol_key][tick] -= vol_to_cancel
        cancelled += vol_to_cancel

        if resting['volume'] <= 1e-12:
            book[q_key][tick, last_idx] = -1
            book[qn_key][tick] -= 1
            del book['orders'][oid]

        fills.append({
            'kind': FILL_CANCELLED, 'side': side,
            'agent_id': resting.get('agent_id', agent_id), 'time': time,
            'order_id': oid, 'price': price, 'volume': vol_to_cancel,
        })

    if book[vol_key][tick] < 1e-12:
        book[vol_key][tick] = 0.0

    return fills


def _handle_modify(book: dict, row) -> list:
    """Reduce volume of an existing order (keeps queue position)."""
    oid = int(row['order_id'])
    new_volume = float(row['volume'])
    agent_id = str(row['agent_id'])
    time = float(row['time'])

    if oid not in book['orders']:
        return []

    info = book['orders'][oid]
    old_volume = info['volume']
    if new_volume >= old_volume:
        return []  # can only reduce

    diff = old_volume - new_volume
    info['volume'] = new_volume
    side_key = _SIDE_KEY[info['side']]
    book[f'{side_key}_volume'][info['tick']] -= diff

    return [{
        'kind': FILL_MODIFIED, 'side': info['side'], 'agent_id': agent_id,
        'time': time, 'order_id': oid, 'price': info['price'],
        'volume': new_volume, 'filled_vol': diff,
    }]


# ==============================================================
# Helpers
# ==============================================================

def _compact_queue(book: dict, side: int, tick: int):
    """Remove -1 gaps in a queue, shift valid entries left."""
    side_key = _SIDE_KEY[side]
    q_key = f'{side_key}_queue'
    qn_key = f'{side_key}_queue_n'
    q_len = int(book[qn_key][tick])

    write = 0
    for read in range(q_len):
        oid = book[q_key][tick, read]
        if oid >= 0:
            book[q_key][tick, write] = oid
            write += 1
    # Clear remaining
    for i in range(write, q_len):
        book[q_key][tick, i] = -1
    book[qn_key][tick] = write
