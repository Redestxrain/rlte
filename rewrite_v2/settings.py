"""
Configuration — TOML file + frozen immutable dict.

Paradigm difference vs original:
  Original:  Multiple mutable plain dicts in config/config.py.
  Here:      Config lives in a TOML file (not Python code).
             Loaded at runtime into an immutable MappingProxyType.
"""
from __future__ import annotations
from types import MappingProxyType
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib  # type: ignore
    except ModuleNotFoundError:
        tomllib = None  # type: ignore


def default_config() -> dict[str, Any]:
    """Return the full default configuration as a nested dict."""
    return {
        'sim': {
            'dt': 0.01,
            't_end': 150.0,
            'n_levels': 5,
            'warmup_steps': 50,
            'seed': 42,
        },
        'market_env': 'noise',
        'noise': {
            'intensity': 5.0,
            'n_levels': 10,
            'limit_prob': 0.6,
            'market_prob': 0.15,
            'volume_mean': 5.0,
            'volume_std': 2.0,
            'volume_min': 1.0,
            'volume_max': 200.0,
        },
        'informed': {
            'direction': 1,
            'aggression': 0.5,
            'time_delta': 0.5,
            'volume': 2.0,
        },
        'execution': {
            'target_volume': 20.0,
            'time_delta': 0.5,
            'n_action_levels': 5,
        },
        'book': {
            'tick_size': 1.0,
            'base_price': 50.0,
            'n_ticks': 200,
            'max_queue': 500,
        },
        'reinforce': {
            'total_episodes': 5000,
            'gamma': 0.99,
            'lr_policy': 1e-3,
            'lr_baseline': 1e-3,
            'hidden_dim': 64,
            'log_freq': 100,
            'save_freq': 1000,
        },
    }


def load_config(path: str | Path) -> MappingProxyType:
    """Load a TOML config file, merge over defaults, return frozen dict."""
    if tomllib is None:
        raise ImportError("Install `tomli` for Python <3.11 TOML support")
    with open(path, 'rb') as f:
        user_cfg = tomllib.load(f)
    merged = _deep_merge(default_config(), user_cfg)
    validate(merged)
    return _freeze(merged)


def validate(cfg: dict) -> None:
    """Validate config values. Raises ValueError on bad input."""
    if cfg['market_env'] not in ('noise', 'flow', 'strategic'):
        raise ValueError(f"market_env must be noise/flow/strategic, got {cfg['market_env']}")
    if cfg['sim']['dt'] <= 0:
        raise ValueError("sim.dt must be > 0")
    if cfg['sim']['t_end'] <= 0:
        raise ValueError("sim.t_end must be > 0")
    if cfg['sim']['n_levels'] < 1:
        raise ValueError("sim.n_levels must be >= 1")
    lp = cfg['noise']['limit_prob']
    mp = cfg['noise']['market_prob']
    if lp + mp > 1.0 + 1e-6:
        raise ValueError(f"limit_prob + market_prob must <= 1.0, got {lp + mp}")
    if cfg['execution']['target_volume'] <= 0:
        raise ValueError("execution.target_volume must be > 0")
    if cfg['book']['n_ticks'] < 10:
        raise ValueError("book.n_ticks must be >= 10")


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override wins on conflict."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _freeze(d: dict) -> MappingProxyType:
    """Recursively freeze a dict into an immutable MappingProxyType."""
    frozen = {}
    for k, v in d.items():
        frozen[k] = _freeze(v) if isinstance(v, dict) else v
    return MappingProxyType(frozen)
