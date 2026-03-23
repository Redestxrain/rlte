"""
REINFORCE with learned baseline — Monte Carlo policy gradient.

Paradigm difference vs original:
  Original (PPO):
    - On-policy, but multi-step bootstrapping with GAE
    - Clipped surrogate objective (trust region)
    - Actor-Critic: TWO networks (policy + value), trained jointly per-step
    - Entropy bonus for exploration
    - Vectorized envs, minibatch updates, multiple epochs per rollout
  rewrite/ (组员):
    - Identical to original

  Here (REINFORCE):
    - Monte Carlo: FULL episode return, no bootstrapping, no GAE
    - Vanilla policy gradient: no clipping, no trust region
    - Policy + Baseline: two networks but baseline is only for variance reduction,
      not bootstrapping. Updated AFTER the episode, not per-step.
    - Exploration via stochastic policy (categorical sampling) — no entropy bonus
    - Single env, single episode, single gradient step. Simplest possible PG.
    - This is the algorithm from Williams (1992) — the foundational PG method.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


# ==============================================================
# Config — loaded from TOML at runtime, not hardcoded
# ==============================================================

@dataclass
class ReinforceConfig:
    total_episodes: int = 5000
    gamma: float = 0.99
    lr_policy: float = 1e-3
    lr_baseline: float = 1e-3
    hidden_dim: int = 64
    log_freq: int = 100
    save_freq: int = 1000
    run_name: str = "reinforce_trading"


# ==============================================================
# Policy network — outputs action probabilities (Categorical)
# ==============================================================

class PolicyNet(nn.Module):
    """State -> action logits -> Categorical distribution.

    Paradigm difference:
      Original PPO: Actor outputs mean of Normal/LogisticNormal/Dirichlet
                    for continuous actions. Uses Tanh activation.
      Here:         Outputs logits for Categorical (discrete actions).
                    Uses ReLU. Simpler — no distribution transforms needed.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        # TODO:
        #   self.net = nn.Sequential(
        #       nn.Linear(obs_dim, hidden), nn.ReLU(),
        #       nn.Linear(hidden, hidden), nn.ReLU(),
        #       nn.Linear(hidden, n_actions),
        #   )
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> Categorical:
        """Return a Categorical distribution over actions."""
        # TODO:
        #   logits = self.net(x)
        #   return Categorical(logits=logits)
        raise NotImplementedError("TODO")


# ==============================================================
# Baseline network — predicts V(s) for variance reduction
# ==============================================================

class BaselineNet(nn.Module):
    """State -> scalar value estimate.

    Paradigm difference:
      Original PPO Critic: trained per-step with TD targets, used for
                           GAE bootstrapping, clipped value loss.
      Here:                Trained per-episode with Monte Carlo returns.
                           Only used to subtract from G_t for variance reduction.
                           Much simpler — no TD, no bootstrapping.
    """

    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        # TODO:
        #   self.net = nn.Sequential(
        #       nn.Linear(obs_dim, hidden), nn.ReLU(),
        #       nn.Linear(hidden, hidden), nn.ReLU(),
        #       nn.Linear(hidden, 1),
        #   )
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return value estimate. Shape: (batch, 1)."""
        # TODO: return self.net(x)
        raise NotImplementedError("TODO")


# ==============================================================
# REINFORCE trainer
# ==============================================================

def compute_returns(rewards: list[float], gamma: float) -> torch.Tensor:
    """Compute discounted returns G_t = sum_{k=0}^{T-t} gamma^k * r_{t+k}.

    Paradigm difference:
      Original PPO: uses GAE (lambda-weighted TD residuals) computed
                    forward with bootstrapped value estimates.
      Here:         Pure Monte Carlo — just discount raw rewards backwards.
                    No value function in the return computation.
    """
    # TODO:
    #   returns = []
    #   G = 0.0
    #   for r in reversed(rewards):
    #       G = r + gamma * G
    #       returns.insert(0, G)
    #   return torch.tensor(returns, dtype=torch.float32)
    raise NotImplementedError("TODO")


def train_reinforce(env, config: Optional[ReinforceConfig] = None) -> list[float]:
    """Main REINFORCE training loop.

    Paradigm difference (fundamental):
      Original PPO loop:
        for update in range(n_updates):
          collect rollout across 70+ parallel envs (vectorized)
          compute GAE advantages (per-step, bootstrapped)
          for epoch in range(K):  # multiple passes
            for minibatch in shuffle(rollout_data):
              clipped_surrogate_update()

      Here REINFORCE loop:
        for episode in range(n_episodes):
          run ONE episode in ONE env (no vectorization)
          compute Monte Carlo returns G_t (full episode, no bootstrap)
          ONE gradient step on: loss = -sum(log_pi * (G_t - baseline))
          ONE gradient step on baseline MSE

      Differences:
        - Single env vs 70+ parallel
        - Full episode vs fixed-length rollout
        - Monte Carlo vs GAE
        - 1 gradient step vs multiple epochs/minibatches
        - No clipping, no entropy, no advantage normalization
    """
    cfg = config or ReinforceConfig()

    # TODO:
    #   obs_dim = env.observation_space.shape[0]
    #   n_actions = env.action_space.n
    #
    #   policy = PolicyNet(obs_dim, n_actions, cfg.hidden_dim)
    #   baseline = BaselineNet(obs_dim, cfg.hidden_dim)
    #   opt_policy = optim.Adam(policy.parameters(), lr=cfg.lr_policy)
    #   opt_baseline = optim.Adam(baseline.parameters(), lr=cfg.lr_baseline)
    #
    #   all_rewards = []
    #
    #   for ep in range(cfg.total_episodes):
    #       # --- Collect one episode ---
    #       obs, _ = env.reset(seed=ep)
    #       log_probs, rewards, states = [], [], []
    #       done = False
    #
    #       while not done:
    #           state_t = torch.tensor(obs, dtype=torch.float32)
    #           states.append(state_t)
    #           dist = policy(state_t)
    #           action = dist.sample()
    #           log_probs.append(dist.log_prob(action))
    #           obs, reward, terminated, truncated, info = env.step(action.item())
    #           rewards.append(reward)
    #           done = terminated or truncated
    #
    #       # --- Compute Monte Carlo returns ---
    #       returns = compute_returns(rewards, cfg.gamma)
    #
    #       # --- Baseline prediction ---
    #       states_t = torch.stack(states)
    #       values = baseline(states_t).squeeze(-1)
    #       advantages = returns - values.detach()
    #
    #       # --- Policy gradient (REINFORCE) ---
    #       log_probs_t = torch.stack(log_probs)
    #       policy_loss = -(log_probs_t * advantages).sum()
    #       opt_policy.zero_grad()
    #       policy_loss.backward()
    #       opt_policy.step()
    #
    #       # --- Baseline update (MSE on returns) ---
    #       baseline_loss = nn.functional.mse_loss(values, returns)
    #       opt_baseline.zero_grad()
    #       baseline_loss.backward()
    #       opt_baseline.step()
    #
    #       ep_reward = sum(rewards)
    #       all_rewards.append(ep_reward)
    #
    #       if (ep + 1) % cfg.log_freq == 0:
    #           avg = np.mean(all_rewards[-cfg.log_freq:])
    #           print(f"Episode {ep+1}/{cfg.total_episodes}  avg_reward={avg:.4f}")
    #
    #   return all_rewards

    raise NotImplementedError("TODO: implement REINFORCE training loop")


def save_policy(policy: PolicyNet, path: str):
    """Save policy weights."""
    # TODO: torch.save(policy.state_dict(), path)
    raise NotImplementedError("TODO")


def load_policy(path: str, obs_dim: int, n_actions: int, hidden: int = 64) -> PolicyNet:
    """Load policy weights."""
    # TODO:
    #   p = PolicyNet(obs_dim, n_actions, hidden)
    #   p.load_state_dict(torch.load(path))
    #   return p
    raise NotImplementedError("TODO")
