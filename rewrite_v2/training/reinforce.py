"""
REINFORCE with learned baseline — Monte Carlo policy gradient.

Paradigm difference vs original:
  Original (PPO): clipped surrogate, GAE, actor-critic, multi-env, multi-epoch.
  Here:           Vanilla REINFORCE, Monte Carlo returns, single env, single step.
                  Williams (1992) foundational PG method.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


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


class PolicyNet(nn.Module):
    """State -> action logits -> Categorical distribution."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> Categorical:
        logits = self.net(x)
        return Categorical(logits=logits)


class BaselineNet(nn.Module):
    """State -> scalar value estimate for variance reduction."""

    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_returns(rewards: list[float], gamma: float) -> torch.Tensor:
    """Compute discounted returns G_t = sum_{k=0}^{T-t} gamma^k * r_{t+k}."""
    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return torch.tensor(returns, dtype=torch.float32)


def train_reinforce(env, config: Optional[ReinforceConfig] = None) -> list[float]:
    """Main REINFORCE training loop.

    Paradigm difference (fundamental):
      Original PPO: vectorized envs, GAE, clipped surrogate, multi-epoch.
      Here: single env, Monte Carlo returns, vanilla PG, single gradient step.
    """
    cfg = config or ReinforceConfig()

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    policy = PolicyNet(obs_dim, n_actions, cfg.hidden_dim)
    baseline = BaselineNet(obs_dim, cfg.hidden_dim)
    opt_policy = optim.Adam(policy.parameters(), lr=cfg.lr_policy)
    opt_baseline = optim.Adam(baseline.parameters(), lr=cfg.lr_baseline)

    all_rewards = []

    for ep in range(cfg.total_episodes):
        # Collect one episode
        obs, _ = env.reset(seed=ep)
        log_probs = []
        rewards = []
        states = []
        done = False

        while not done:
            state_t = torch.tensor(obs, dtype=torch.float32)
            states.append(state_t)

            dist = policy(state_t)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))

            obs, reward, terminated, truncated, info = env.step(action.item())
            rewards.append(reward)
            done = terminated or truncated

        if len(rewards) == 0:
            all_rewards.append(0.0)
            continue

        # Compute Monte Carlo returns
        returns = compute_returns(rewards, cfg.gamma)

        # Baseline prediction
        states_t = torch.stack(states)
        values = baseline(states_t).squeeze(-1)
        advantages = returns - values.detach()

        # Normalize advantages for stability
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Policy gradient (REINFORCE)
        log_probs_t = torch.stack(log_probs)
        policy_loss = -(log_probs_t * advantages).sum()
        opt_policy.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        opt_policy.step()

        # Baseline update (MSE on returns)
        baseline_loss = nn.functional.mse_loss(values, returns)
        opt_baseline.zero_grad()
        baseline_loss.backward()
        nn.utils.clip_grad_norm_(baseline.parameters(), max_norm=1.0)
        opt_baseline.step()

        ep_reward = sum(rewards)
        all_rewards.append(ep_reward)

        if (ep + 1) % cfg.log_freq == 0:
            avg = np.mean(all_rewards[-cfg.log_freq:])
            print(f"Episode {ep+1}/{cfg.total_episodes}  avg_reward={avg:.4f}")

        if (ep + 1) % cfg.save_freq == 0:
            save_policy(policy, f"{cfg.run_name}_ep{ep+1}.pt")

    return all_rewards


def save_policy(policy: PolicyNet, path: str):
    torch.save(policy.state_dict(), path)


def load_policy(path: str, obs_dim: int, n_actions: int, hidden: int = 64) -> PolicyNet:
    p = PolicyNet(obs_dim, n_actions, hidden)
    p.load_state_dict(torch.load(path, weights_only=True))
    return p


def evaluate(env, policy: PolicyNet, n_episodes: int = 100,
             deterministic: bool = True) -> list[float]:
    """Evaluate a trained policy."""
    rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=10000 + ep)
        total_reward = 0.0
        done = False
        while not done:
            state_t = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                dist = policy(state_t)
                if deterministic:
                    action = dist.probs.argmax().item()
                else:
                    action = dist.sample().item()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        rewards.append(total_reward)
    return rewards
