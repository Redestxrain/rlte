"""
PPO Continuous Action — Rewrite Scaffold

Original: rl_files/ppo_continuous_action.py
Based on CleanRL PPO implementation.
"""
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
from torch.distributions.dirichlet import Dirichlet
from torch.utils.tensorboard import SummaryWriter
from dataclasses import dataclass
import tyro
import gymnasium as gym

from rewrite.simulation.market_gym import Market


# ============================================================
# Hyperparameters
# ============================================================

@dataclass
class Args:
    exp_name: str = "ppo_continuous_action"
    seed: int = 0
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = False
    wandb_project_name: str = "cleanRL"
    wandb_entity: str = None
    capture_video: bool = False
    save_model: bool = True
    upload_model: bool = False
    hf_entity: str = ""

    env_id: str = "Market"
    total_timesteps: int = 200 * 70 * 100
    learning_rate: float = 1e-2
    num_envs: int = 70
    num_steps: int = 100
    anneal_lr: bool = True
    gamma: float = 1.0
    gae_lambda: float = 1.0
    num_minibatches: int = 1
    update_epochs: int = 1
    norm_adv: bool = True
    clip_coef: float = 0.1
    clip_vloss: bool = False
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 100
    target_kl: float = None

    # computed at runtime
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


# ============================================================
# Utility
# ============================================================

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """Initialize layer with orthogonal weights.

    Contract:
        - Weights: orthogonal initialization with given std
        - Bias: constant initialization
    """
    # TODO:
    # 1. torch.nn.init.orthogonal_(layer.weight, std)
    # 2. torch.nn.init.constant_(layer.bias, bias_const)
    # 3. return layer
    raise NotImplementedError("TODO: implement")


def new_layer_init(layer):
    """Initialize layer with zero weights and zero bias."""
    # TODO:
    # 1. torch.nn.init.constant_(layer.bias, 0.0)
    # 2. torch.nn.init.constant_(layer.weight, 0.0)
    # 3. return layer
    raise NotImplementedError("TODO: implement")


def make_env(config):
    """Create a thunk for Market(config)."""
    def thunk():
        return Market(config)
    return thunk


# ============================================================
# ActorNetwork (for Dirichlet policy)
# ============================================================

class ActorNetwork(nn.Module):
    """Actor network that outputs Dirichlet concentration parameters.

    Architecture:
        Linear(obs, 128) → Tanh → Linear(128, 128) → Tanh → Linear(128, action)
        Output: 1 + Softplus(output)  (ensures concentrations > 1)

    Also has learnable actor_logstd parameter (for Normal policy variant).
    """
    def __init__(self, observation_size, action_size):
        super().__init__()
        # TODO:
        # 1. self.l1 = nn.Linear(observation_size, 128)
        # 2. self.l2 = nn.Linear(128, 128)
        # 3. self.l3 = nn.Linear(128, action_size)
        # 4. self.tanh = nn.Tanh()
        # 5. self.sofplus = nn.Softplus()
        # 6. self.actor_logstd = nn.Parameter(torch.zeros(1, action_size), requires_grad=True)
        raise NotImplementedError("TODO: implement")

    def forward(self, x):
        """Forward pass.

        Contract:
            - Output = 1 + Softplus(l3(tanh(l2(tanh(l1(x))))))
            - All concentrations > 1

        Returns:
            torch.Tensor: concentration parameters
        """
        # TODO:
        # 1. l1 = self.tanh(self.l1(x))
        # 2. l2 = self.tanh(self.l2(l1))
        # 3. l3 = self.l3(l2)
        # 4. concentrations = 1 + self.sofplus(l3)
        # 5. return concentrations
        raise NotImplementedError("TODO: implement")


# ============================================================
# AgentDirichlet — Dirichlet policy
# ============================================================

class AgentDirichlet(nn.Module):
    """Actor-critic with Dirichlet policy (actions on simplex).

    Architecture:
        Critic: Linear(obs,64) → Tanh → Linear(64,64) → Tanh → Linear(64,1)
        Actor: ActorNetwork → Dirichlet distribution

    Contract:
        - get_action_and_value returns: (action, log_prob, entropy, value)
        - action is on simplex (sum=1, all>=0)
        - log_prob is scalar per batch element
    """
    def __init__(self, envs):
        super().__init__()
        # TODO:
        # 1. obs_size = np.array(envs.single_observation_space.shape).prod()
        # 2. action_size = np.prod(envs.single_action_space.shape)
        # 3. self.critic = nn.Sequential(
        #      layer_init(nn.Linear(obs_size, 64)), nn.Tanh(),
        #      layer_init(nn.Linear(64, 64)), nn.Tanh(),
        #      layer_init(nn.Linear(64, 1), std=1.0))
        # 4. self.actor_network = ActorNetwork(obs_size, action_size)
        raise NotImplementedError("TODO: implement")

    def get_value(self, x):
        """Returns: value tensor of shape (batch, 1)"""
        # TODO: return self.critic(x)
        raise NotImplementedError("TODO: implement")

    def get_action_and_value(self, x, action=None):
        """Sample or evaluate action.

        Contract:
            - If action is None: sample from Dirichlet(concentrations)
            - If action is given: compute log_prob under current policy
            - entropy from Dirichlet distribution

        Returns:
            tuple: (action, log_prob, entropy, value)
        """
        # TODO:
        # 1. concentrations = self.actor_network(x)
        # 2. probs = Dirichlet(concentrations)
        # 3. self.concentrations_params = concentrations  (for debugging)
        # 4. if action is None: action = probs.sample()
        # 5. return (action, probs.log_prob(action), probs.entropy(), self.critic(x))
        raise NotImplementedError("TODO: implement")


# ============================================================
# Agent — Normal (Gaussian) policy
# ============================================================

class Agent(nn.Module):
    """Actor-critic with Normal policy (continuous actions).

    Architecture:
        Critic: Linear(obs,128) → Tanh → Linear(128,128) → Tanh → Linear(128,1)
        Actor mean: Linear(obs,128) → Tanh → Linear(128,128) → Tanh → Linear(128,action_dim)
        Actor std: learnable parameter (not state-dependent)

    Contract:
        - get_action_and_value returns: (action, log_prob, entropy, value)
        - action shape: (batch, action_dim)
        - log_prob shape: (batch,) — summed over action dims
        - entropy shape: (batch,) — summed over action dims
        - value shape: (batch, 1)
    """
    def __init__(self, envs):
        super().__init__()
        n_hidden_units = 128
        # TODO:
        # obs_size = np.array(envs.single_observation_space.shape).prod()
        # action_size = np.prod(envs.single_action_space.shape)
        # 1. self.critic = nn.Sequential(
        #      layer_init(nn.Linear(obs_size, n_hidden_units)), nn.Tanh(),
        #      layer_init(nn.Linear(n_hidden_units, n_hidden_units)), nn.Tanh(),
        #      layer_init(nn.Linear(n_hidden_units, 1), std=1.0))
        # 2. self.actor_mean = nn.Sequential(
        #      layer_init(nn.Linear(obs_size, n_hidden_units)), nn.Tanh(),
        #      layer_init(nn.Linear(n_hidden_units, n_hidden_units)), nn.Tanh(),
        #      layer_init(nn.Linear(n_hidden_units, action_size), std=0.01))
        # 3. self.actor_logstd = nn.Parameter(torch.zeros(1, action_size), requires_grad=True)
        raise NotImplementedError("TODO: implement")

    def get_value(self, x):
        """Returns: value tensor of shape (batch, 1)"""
        # TODO: return self.critic(x)
        raise NotImplementedError("TODO: implement")

    def get_action_and_value(self, x, action=None):
        """Sample or evaluate action.

        Contract:
            - Computes mean from actor_mean network
            - std = exp(actor_logstd) broadcast to batch
            - If action is None: sample from Normal(mean, std)
            - log_prob = sum over action dims
            - entropy = sum over action dims

        Returns:
            tuple: (action, log_prob, entropy, value)
        """
        # TODO:
        # 1. action_mean = self.actor_mean(x)
        # 2. action_logstd = self.actor_logstd.expand_as(action_mean)
        # 3. action_std = torch.exp(action_logstd)
        # 4. probs = Normal(action_mean, action_std)
        # 5. if action is None: action = probs.sample()
        # 6. log_prob = probs.log_prob(action).sum(1)  (sum over action dims)
        # 7. entropy = probs.entropy().sum(1)
        # 8. return (action, log_prob, entropy, self.critic(x))
        raise NotImplementedError("TODO: implement")


# ============================================================
# PPO Training Loop
# ============================================================

if __name__ == "__main__":
    # TODO:
    # === 1. Setup ===
    # volume = 20
    # market_env = 'noise'
    # args = tyro.cli(Args)
    # args.batch_size = int(args.num_envs * args.num_steps)
    # args.minibatch_size = int(args.batch_size // args.num_minibatches)
    # args.num_iterations = args.total_timesteps // args.batch_size
    # run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}_{market_env}_{volume}"
    #
    # === 2. Tracking (optional) ===
    # if args.track: import wandb; wandb.init(project=..., entity=..., sync_tensorboard=True, config=vars(args), name=run_name)
    # writer = SummaryWriter(f"runs_t200_std2/{run_name}")
    # writer.add_text("hyperparameters", ...)
    #
    # === 3. Seeding ===
    # random.seed(args.seed)
    # np.random.seed(args.seed)
    # torch.manual_seed(args.seed)
    # torch.backends.cudnn.deterministic = args.torch_deterministic
    # device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    #
    # === 4. Environment ===
    # configs = [{'market_env': market_env, 'execution_agent': 'rl_agent', 'volume': volume,
    #             'seed': args.seed+s, 'terminal_time': ..., 'time_delta': ..., 'drop_feature': None}
    #            for s in range(args.num_envs)]
    # env_fns = [make_env(c) for c in configs]
    # envs = gym.vector.AsyncVectorEnv(env_fns=env_fns)
    # assert isinstance(envs.single_action_space, gym.spaces.Box)
    # observation, info = envs.reset(seed=args.seed)
    #
    # === 5. Agent + Optimizer ===
    # agent = Agent(envs).to(device)
    # optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    #
    # === 6. Rollout Buffers ===
    # obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    # actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    # logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    # rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    # dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    # values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    #
    # === 7. Game Start ===
    # global_step = 0
    # start_time = time.time()
    # next_obs = torch.Tensor(envs.reset(seed=args.seed)[0]).to(device)
    # next_done = torch.zeros(args.num_envs).to(device)
    #
    # === 8. Main Training Loop ===
    # for iteration in range(1, args.num_iterations + 1):
    #     returns, times, drifts = [], [], []
    #
    #     # --- 8a. LR Annealing ---
    #     if args.anneal_lr:
    #         frac = 1.0 - (iteration - 1.0) / args.num_iterations
    #         lrnow = frac * args.learning_rate
    #         optimizer.param_groups[0]["lr"] = lrnow
    #
    #     # --- 8b. Rollout Collection ---
    #     for step in range(args.num_steps):
    #         global_step += args.num_envs
    #         obs[step] = next_obs
    #         dones[step] = next_done
    #
    #         with torch.no_grad():
    #             action, logprob, _, value = agent.get_action_and_value(next_obs)
    #             values[step] = value.flatten()
    #         actions[step] = action
    #         logprobs[step] = logprob
    #
    #         next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
    #         next_done = np.logical_or(terminations, truncations)
    #         rewards[step] = torch.tensor(reward).to(device).view(-1)
    #         next_obs = torch.Tensor(next_obs).to(device)
    #         next_done = torch.Tensor(next_done).to(device)
    #
    #         if "final_info" in infos:
    #             for info in infos["final_info"]:
    #                 if info is not None:
    #                     returns.append(info['reward'])
    #                     times.append(info['time'])
    #                     drifts.append(info['drift'])
    #
    #     writer.add_scalar("charts/return", np.mean(returns), global_step)
    #     writer.add_scalar("charts/time", np.mean(times), global_step)
    #     writer.add_scalar("charts/drift", np.mean(drifts), global_step)
    #
    #     # --- 8c. GAE (Generalized Advantage Estimation) ---
    #     with torch.no_grad():
    #         next_value = agent.get_value(next_obs).reshape(1, -1)
    #         advantages = torch.zeros_like(rewards).to(device)
    #         lastgaelam = 0
    #         for t in reversed(range(args.num_steps)):
    #             if t == args.num_steps - 1:
    #                 nextnonterminal = 1.0 - next_done
    #                 nextvalues = next_value
    #             else:
    #                 nextnonterminal = 1.0 - dones[t + 1]
    #                 nextvalues = values[t + 1]
    #             delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
    #             advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
    #         returns = advantages + values
    #
    #     # --- 8d. Flatten Batch ---
    #     b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
    #     b_logprobs = logprobs.reshape(-1)
    #     b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
    #     b_advantages = advantages.reshape(-1)
    #     b_returns = returns.reshape(-1)
    #     b_values = values.reshape(-1)
    #
    #     # --- 8e. PPO Update ---
    #     b_inds = np.arange(args.batch_size)
    #     clipfracs = []
    #     for epoch in range(args.update_epochs):
    #         np.random.shuffle(b_inds)
    #         for start in range(0, args.batch_size, args.minibatch_size):
    #             end = start + args.minibatch_size
    #             mb_inds = b_inds[start:end]
    #
    #             _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
    #             logratio = newlogprob - b_logprobs[mb_inds]
    #             ratio = logratio.exp()
    #
    #             # KL divergence (approx)
    #             with torch.no_grad():
    #                 old_approx_kl = (-logratio).mean()
    #                 approx_kl = ((ratio - 1) - logratio).mean()
    #                 clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]
    #
    #             # Advantage normalization
    #             mb_advantages = b_advantages[mb_inds]
    #             if args.norm_adv:
    #                 mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
    #
    #             # Policy loss (clipped surrogate)
    #             pg_loss1 = -mb_advantages * ratio
    #             pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
    #             pg_loss = torch.max(pg_loss1, pg_loss2).mean()
    #
    #             # Value loss (optional clipping)
    #             newvalue = newvalue.view(-1)
    #             if args.clip_vloss:
    #                 v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
    #                 v_clipped = b_values[mb_inds] + torch.clamp(newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef)
    #                 v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
    #                 v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
    #             else:
    #                 v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
    #
    #             # Total loss
    #             entropy_loss = entropy.mean()
    #             loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
    #
    #             # Gradient step
    #             optimizer.zero_grad()
    #             loss.backward()
    #             nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
    #             optimizer.step()
    #
    #         # Early stopping via target KL
    #         if args.target_kl is not None and approx_kl > args.target_kl:
    #             break
    #
    #     # --- 8f. Logging ---
    #     y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
    #     var_y = np.var(y_true)
    #     explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
    #     writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
    #     writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
    #     writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
    #     writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
    #     writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
    #     writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
    #     writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
    #     writer.add_scalar("losses/explained_variance", explained_var, global_step)
    #     writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
    #
    # === 9. Model Save ===
    # if args.save_model:
    #     model_path = f"runs_t200_std2/{run_name}/{args.exp_name}.cleanrl_model"
    #     torch.save(agent.state_dict(), model_path)
    #
    # === 10. Cleanup ===
    # envs.close()
    # writer.close()
    raise NotImplementedError("TODO: implement training loop")
