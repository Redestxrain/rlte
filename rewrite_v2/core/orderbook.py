"""
Order Book — fixed-size numpy price grid, pure functions (no class).

Paradigm difference vs original:
  Original:  OrderBook class with SortedDict/SortedList, method-oriented OOP.
  rewrite/:  Identical to original.
  Here:      NO CLASS. The book is a plain dict of numpy arrays (a "state bag").
             All operations are pure functions: state_in -> (state_out, fills).
             The price axis is a fixed-size grid: price = base + tick_idx * tick_size.
             All data lives in contiguous numpy arrays — no Python dicts of deques.

  This is a data-oriented / ECS-like design used in HFT engines.
"""
from __future__ import annotations
import numpy as np
from .types import (
    ORDER_DTYPE, FILL_DTYPE,
    BID, ASK, LIMIT, MARKET, CANCEL, CANCEL_LEVEL, MODIFY,
    FILL_LIMIT_ACK, FILL_PASSIVE, FILL_MARKET, FILL_CANCELLED, FILL_MODIFIED,
    create_buffer, buf_append,
)


# ==============================================================
# Book state — a dict of arrays, NOT an object
# ==============================================================

def create_book(tick_size: float = 1.0, base_price: float = 50.0,
                n_ticks: int = 200, max_queue: int = 500) -> dict:
    """Allocate a fresh order book state.

    Returns a plain dict:
      {
        'bid_volume':  np.zeros((n_ticks,)),   volume resting at each tick index (bid side)
        'ask_volume':  np.zeros((n_ticks,)),   same for ask
        'bid_queue':   np.full((n_ticks, max_queue), -1, dtype=np.int64),  order_id FIFO queues
        'ask_queue':   np.full((n_ticks, max_queue), -1, dtype=np.int64),
        'bid_queue_n': np.zeros(n_ticks, dtype=np.int32),  queue length at each tick
        'ask_queue_n': np.zeros(n_ticks, dtype=np.int32),
        'orders':      {},                     order_id -> {side, tick, volume, agent_id}
        'next_id':     0,
        'tick_size':   tick_size,
        'base_price':  base_price,
        'n_ticks':     n_ticks,
        'max_queue':   max_queue,
        'snapshots':   [],                     history log
      }
    """
    # TODO: allocate all arrays and return the dict
    raise NotImplementedError("TODO")


# ==============================================================
# Price <-> tick index conversion
# ==============================================================

def price_to_tick(book: dict, price: float) -> int:
    """Convert a price to a tick index in the grid.

    tick_idx = round((price - base_price) / tick_size)
    Clamp to [0, n_ticks-1].
    """
    # TODO
    raise NotImplementedError("TODO")


def tick_to_price(book: dict, tick: int) -> float:
    """Convert a tick index back to a price."""
    # TODO: base_price + tick * tick_size
    raise NotImplementedError("TODO")


# ==============================================================
# Core operations — all pure functions
# ==============================================================

def process_order(book: dict, order_row: np.void) -> list[np.void]:
    """Process one order (a row from a structured array). Return fill rows.

    Dispatches on order_row['kind'] integer code.
    Mutates `book` in place (for efficiency), returns fills as a list.
    """
    # TODO: match order_row['kind']:
    #   LIMIT       -> _handle_limit(book, order_row)
    #   MARKET      -> _handle_market(book, order_row)
    #   CANCEL      -> _handle_cancel(book, order_row)
    #   CANCEL_LEVEL-> _handle_cancel_level(book, order_row)
    #   MODIFY      -> _handle_modify(book, order_row)
    raise NotImplementedError("TODO")


def process_batch(book: dict, orders: np.ndarray) -> list[np.void]:
    """Process an array of orders. Return all fills."""
    # TODO: iterate rows, call process_order, collect fills
    raise NotImplementedError("TODO")


# ==============================================================
# Queries — pure functions on the book state
# ==============================================================

def best_bid(book: dict) -> float | None:
    """Highest tick with bid volume > 0, converted to price.

    Uses np.nonzero on bid_volume and takes the max index.
    """
    # TODO:
    #   nonzero = np.nonzero(book['bid_volume'])[0]
    #   if len(nonzero) == 0: return None
    #   return tick_to_price(book, nonzero.max())
    raise NotImplementedError("TODO")


def best_ask(book: dict) -> float | None:
    """Lowest tick with ask volume > 0."""
    # TODO: similar to best_bid but take min
    raise NotImplementedError("TODO")


def mid_price(book: dict) -> float | None:
    """(best_bid + best_ask) / 2."""
    # TODO
    raise NotImplementedError("TODO")


def spread(book: dict) -> float | None:
    """best_ask - best_bid."""
    # TODO
    raise NotImplementedError("TODO")


def snapshot(book: dict, n_levels: int = 5) -> np.ndarray:
    """Flat numpy array of top n_levels on each side.

    Layout: [bid_p1, bid_v1, ..., bid_pN, bid_vN,
             ask_p1, ask_v1, ..., ask_pN, ask_vN,
             mid, spread]

    Shape: (n_levels * 4 + 2,)

    Paradigm difference: original returns nested numpy arrays via level2().
    v2 returns a dict. Here we return a single flat array — ready to feed
    directly into a neural network with zero conversion.
    """
    # TODO:
    #   find top N bid ticks (highest with volume), top N ask ticks (lowest)
    #   interleave prices and volumes
    #   append mid, spread
    #   return np.array(..., dtype=np.float32)
    raise NotImplementedError("TODO")


def volume_at_tick(book: dict, side: int, tick: int) -> float:
    """Total volume at a tick on a side. O(1) array lookup."""
    # TODO: book[f'{side_name}_volume'][tick]
    raise NotImplementedError("TODO")


# ==============================================================
# Internal handlers
# ==============================================================

def _handle_limit(book: dict, row: np.void) -> list[np.void]:
    """Insert limit order into the grid.

    1. Convert price -> tick index
    2. Assign order_id from book['next_id']
    3. Append order_id to the queue at that tick
    4. Add volume to the volume array
    5. Record in book['orders'] dict
    6. Return fill(LIMIT_ACK)
    """
    # TODO
    raise NotImplementedError("TODO")


def _handle_market(book: dict, row: np.void) -> list[np.void]:
    """Match market order against opposite side.

    Walk ticks from best price outward. At each tick, consume
    orders from the front of the queue until volume is filled.

    Paradigm difference: original walks a SortedDict.
    v2 walks a sorted price list. Here we scan a numpy array
    with np.nonzero — no Python-level iteration over dicts.
    """
    # TODO
    raise NotImplementedError("TODO")


def _handle_cancel(book: dict, row: np.void) -> list[np.void]:
    """Cancel specific order by id."""
    # TODO
    raise NotImplementedError("TODO")


def _handle_cancel_level(book: dict, row: np.void) -> list[np.void]:
    """Cancel volume at a tick (LIFO — pop from back of queue)."""
    # TODO
    raise NotImplementedError("TODO")


def _handle_modify(book: dict, row: np.void) -> list[np.void]:
    """Reduce volume of an existing order."""
    # TODO
    raise NotImplementedError("TODO")
