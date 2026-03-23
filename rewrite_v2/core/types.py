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
    ('agent_id', 'U16'),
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
    """Create a pre-allocated structured array buffer."""
    return {'data': np.zeros(capacity, dtype=dtype), 'n': 0, 'cap': capacity}


def buf_append(buf: dict, **fields) -> int:
    """Write one row into the buffer. Return the row index.
    Grows the buffer (2x) if full.
    """
    idx = buf['n']
    if idx >= buf['cap']:
        new_cap = buf['cap'] * 2
        new_data = np.zeros(new_cap, dtype=buf['data'].dtype)
        new_data[:buf['cap']] = buf['data']
        buf['data'] = new_data
        buf['cap'] = new_cap
    for k, v in fields.items():
        buf['data'][idx][k] = v
    buf['n'] += 1
    return idx


def buf_slice(buf: dict) -> np.ndarray:
    """Return a view of the filled portion of the buffer."""
    return buf['data'][:buf['n']]


def buf_reset(buf: dict):
    """Reset buffer write pointer to 0."""
    buf['n'] = 0


# ------------------------------------------------------------------
# Convenience constructors (replace subclass __init__)
# ------------------------------------------------------------------

def make_limit(buf: dict, agent_id: str, side: int, price: float,
               volume: float, time: float) -> int:
    """Append a LIMIT order to the buffer. Return row index."""
    return buf_append(buf, kind=LIMIT, side=side, agent_id=agent_id,
                      price=price, volume=volume, time=time, order_id=-1)


def make_market(buf: dict, agent_id: str, side: int,
                volume: float, time: float) -> int:
    """Append a MARKET order to the buffer."""
    return buf_append(buf, kind=MARKET, side=side, agent_id=agent_id,
                      price=0.0, volume=volume, time=time, order_id=-1)


def make_cancel(buf: dict, agent_id: str, order_id: int, time: float) -> int:
    """Cancel a specific order by id."""
    return buf_append(buf, kind=CANCEL, side=0, agent_id=agent_id,
                      price=0.0, volume=0.0, time=time, order_id=order_id)


def make_cancel_level(buf: dict, agent_id: str, side: int, price: float,
                      volume: float, time: float) -> int:
    """Cancel volume at a price level (LIFO)."""
    return buf_append(buf, kind=CANCEL_LEVEL, side=side, agent_id=agent_id,
                      price=price, volume=volume, time=time, order_id=-1)


def make_modify(buf: dict, agent_id: str, order_id: int,
                new_volume: float, time: float) -> int:
    """Reduce volume of an existing order."""
    return buf_append(buf, kind=MODIFY, side=0, agent_id=agent_id,
                      price=0.0, volume=new_volume, time=time, order_id=order_id)
