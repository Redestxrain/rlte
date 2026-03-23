"""
Data types — numpy structured arrays, zero classes.

Paradigm difference vs original:
  Original:  OOP inheritance tree (Order base -> 5 subclasses, 6 message classes)
  rewrite/:  Identical to original
  Here:      NO CLASSES AT ALL. Orders and fills are rows in pre-allocated
             numpy structured arrays. Kind/side are integer constants.
             This is data-oriented design — cache-friendly, vectorizable,
             and used in production HFT simulators.
"""
from __future__ import annotations
import numpy as np

# ------------------------------------------------------------------
# Integer constants (replace Enum classes)
# ------------------------------------------------------------------

# Order side
BID = 0
ASK = 1

# Order kind
LIMIT = 0
MARKET = 1
CANCEL = 2
CANCEL_LEVEL = 3
MODIFY = 4

# Fill kind
FILL_LIMIT_ACK = 0
FILL_PASSIVE = 1
FILL_MARKET = 2
FILL_CANCELLED = 3
FILL_MODIFIED = 4

# ------------------------------------------------------------------
# Structured dtypes (replace classes/dataclasses)
# ------------------------------------------------------------------

ORDER_DTYPE = np.dtype([
    ('kind',     np.int8),
    ('side',     np.int8),
    ('agent_id', 'U16'),       # unicode string, max 16 chars
    ('time',     np.float64),
    ('price',    np.float64),
    ('volume',   np.float64),
    ('order_id', np.int64),    # -1 = unassigned
])

FILL_DTYPE = np.dtype([
    ('kind',       np.int8),
    ('side',       np.int8),
    ('agent_id',   'U16'),
    ('time',       np.float64),
    ('order_id',   np.int64),
    ('price',      np.float64),
    ('volume',     np.float64),
    ('filled_vol', np.float64),
    ('remain_vol', np.float64),
    ('avg_price',  np.float64),
])


# ------------------------------------------------------------------
# Buffer: pre-allocated array with a write pointer
# ------------------------------------------------------------------

def create_buffer(dtype: np.dtype, capacity: int = 4096) -> dict:
    """Create a pre-allocated structured array buffer.

    Returns dict with 'data' (the array) and 'n' (current count).
    This replaces creating individual Order/Fill objects — we just
    write into the next row.
    """
    # TODO:
    #   return {'data': np.zeros(capacity, dtype=dtype), 'n': 0, 'cap': capacity}
    raise NotImplementedError("TODO")


def buf_append(buf: dict, **fields) -> int:
    """Write one row into the buffer. Return the row index.

    Usage:
        idx = buf_append(order_buf, kind=LIMIT, side=BID, price=100.0, ...)

    Grows the buffer (2x) if full.
    """
    # TODO:
    #   idx = buf['n']
    #   if idx >= buf['cap']:
    #       buf['data'] = np.resize(buf['data'], buf['cap'] * 2)
    #       buf['cap'] *= 2
    #   for k, v in fields.items():
    #       buf['data'][idx][k] = v
    #   buf['n'] += 1
    #   return idx
    raise NotImplementedError("TODO")


def buf_slice(buf: dict) -> np.ndarray:
    """Return a view of the filled portion of the buffer."""
    # TODO: return buf['data'][:buf['n']]
    raise NotImplementedError("TODO")


# ------------------------------------------------------------------
# Convenience constructors (replace subclass __init__)
# ------------------------------------------------------------------

def make_limit(buf: dict, agent_id: str, side: int, price: float,
               volume: float, time: float) -> int:
    """Append a LIMIT order to the buffer. Return row index."""
    # TODO: buf_append(buf, kind=LIMIT, side=side, agent_id=agent_id,
    #                  price=price, volume=volume, time=time, order_id=-1)
    raise NotImplementedError("TODO")


def make_market(buf: dict, agent_id: str, side: int,
                volume: float, time: float) -> int:
    """Append a MARKET order to the buffer."""
    # TODO
    raise NotImplementedError("TODO")


def make_cancel(buf: dict, agent_id: str, order_id: int, time: float) -> int:
    """Append a CANCEL order to the buffer."""
    # TODO
    raise NotImplementedError("TODO")


def make_cancel_level(buf: dict, agent_id: str, side: int, price: float,
                      volume: float, time: float) -> int:
    """Append a CANCEL_LEVEL order to the buffer."""
    # TODO
    raise NotImplementedError("TODO")


def make_modify(buf: dict, agent_id: str, order_id: int,
                new_volume: float, time: float) -> int:
    """Append a MODIFY order to the buffer."""
    # TODO
    raise NotImplementedError("TODO")
