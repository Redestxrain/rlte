"""
Configuration — TOML file + frozen immutable dict.

Paradigm difference vs original:
  Original:  Multiple mutable plain dicts in config/config.py.
             No validation, no type safety, scattered across the file.
  rewrite/:  Identical to original.
  Here:      Config lives in a TOML file (not Python code at all).
             Loaded at runtime into an immutable MappingProxyType.
             Validation is a standalone function, not __post_init__.
             No dataclasses, no classes — just dicts and functions.
"""
from __future__ import annotations
from types import MappingProxyType
from pathlib import Path
from typing import Any

# Python 3.11+ has tomllib in stdlib; fallback to tomli for 3.9/3.10
try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib  # type: ignore
    except ModuleNotFoundError:
        tomllib = None  # type: ignore


# ==============================================================
# Default config (same role as the dicts in original config.py)
# ==============================================================

def default_config() -> dict[str, Any]:
    """Return the full default configuration as a nested dict.

    Paradigm difference: original defines defaults as module-level dicts
    (noise_agent_config, rl_agent_config, etc.) with flat keys.
    Here defaults are a single nested dict matching the TOML structure.
    """
    return {
        'sim': {
            'dt': 0.01,
            't_end': 150.0,
            'n_levels': 5,
            'warmup_steps': 50,
            'seed': 42,
        },
        'market_env': 'noise',    # 'noise', 'flow', 'strategic'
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


# ==============================================================
# TOML loader
# ==============================================================

def load_config(path: str | Path) -> MappingProxyType:
    """Load a TOML config file, merge over defaults, return frozen dict.

    Paradigm difference: original config is Python code — importable
    but mutable and not serializable. Here config is a TOML data file —
    language-agnostic, immutable after loading, and human-editable.
    """
    # TODO:
    #   if tomllib is None:
    #       raise ImportError("Install `tomli` for Python <3.11 TOML support")
    #   with open(path, 'rb') as f:
    #       user_cfg = tomllib.load(f)
    #   merged = _deep_merge(default_config(), user_cfg)
    #   validate(merged)
    #   return _freeze(merged)
    raise NotImplementedError("TODO")


# ==============================================================
# Validation — standalone function, not __post_init__
# ==============================================================

def validate(cfg: dict) -> None:
    """Validate config values. Raises ValueError on bad input.

    Paradigm difference: original has no validation at all.
    v2 uses __post_init__ in dataclasses. Here it's a plain function.
    """
    # TODO:
    #   assert cfg['market_env'] in ('noise', 'flow', 'strategic')
    #   assert cfg['sim']['dt'] > 0
    #   assert cfg['sim']['t_end'] > 0
    #   assert cfg['noise']['limit_prob'] + cfg['noise']['market_prob'] <= 1.0
    #   assert cfg['execution']['target_volume'] > 0
    #   ... etc
    raise NotImplementedError("TODO")


# ==============================================================
# Helpers
# ==============================================================

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override wins on conflict."""
    # TODO:
    #   result = base.copy()
    #   for k, v in override.items():
    #       if k in result and isinstance(result[k], dict) and isinstance(v, dict):
    #           result[k] = _deep_merge(result[k], v)
    #       else:
    #           result[k] = v
    #   return result
    raise NotImplementedError("TODO")


def _freeze(d: dict) -> MappingProxyType:
    """Recursively freeze a dict into an immutable MappingProxyType.

    Paradigm difference: original config dicts are mutable — any code
    can accidentally modify them. Here the frozen config is truly read-only.
    """
    # TODO:
    #   frozen = {}
    #   for k, v in d.items():
    #       frozen[k] = _freeze(v) if isinstance(v, dict) else v
    #   return MappingProxyType(frozen)
    raise NotImplementedError("TODO")
