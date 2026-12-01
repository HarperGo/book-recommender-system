"""DDPG and TD3 share representation, inference and checkpoint handling."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import Config
from .models import Actor, Critic, StateRepresentation, TwinCritic


class Agent:
    def __init__(self, config: Config, device: str = "auto"):
        self.config = config
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ) if device == "auto" else torch.device(device)
        self.actor = Actor(config).to(self.device)
        critic_type = TwinCritic if config.algorithm == "td3" else Critic
        self.critic = critic_type(config).to(self.device)
        self.state_repr = StateRepresentation(config).to(self.device)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam([
            {"params": self.critic.parameters(), "lr": config.critic_lr},
            {"params": self.state_repr.parameters(), "lr": config.state_repr_lr},
        ])
        self.total_updates = 0
        self.metadata = {}

    def _states(self, states):
        users, histories = zip(*states)
        return (
            torch.as_tensor(users, dtype=torch.long, device=self.device),
            torch.as_tensor(histories, dtype=torch.long, device=self.device),
        )

    @torch.no_grad()
    def act(self, user_id, history, candidates, *, top_k=1, explore=False):
        """Return a detached action vector and up to top_k distinct raw item IDs."""
        c = self.config
        if not 1 <= user_id <= c.user_num:
            raise ValueError(f"user_id must be in [1, {c.user_num}]; new users need a fallback")
        if len(history) != c.history_size or any(i < 0 or i > c.item_num for i in history):
            raise ValueError("history must contain history_size IDs within embedding bounds")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        ids = sorted(set(candidates))
        if not ids or ids[0] < 1 or ids[-1] > c.item_num:
            raise ValueError("candidates must be nonempty and within item embedding bounds")
        self.actor.eval()
        self.state_repr.eval()
        users, histories = self._states([(user_id, history)])
        action = self.actor(self.state_repr(users, histories))
        if explore:
            action = action + torch.randn_like(action) * c.exploration_std
        item_ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        scores = (self.state_repr.item_embedding(item_ids) @ action.T).flatten()
        # Stable sorting gives ascending raw ID order for equal scores.
        indices = torch.argsort(scores, descending=True, stable=True)[:top_k]
        return action[0].cpu().numpy().copy(), item_ids[indices].cpu().tolist()

    def update(self, batch):
        c = self.config
        self.total_updates += 1
        self.actor.train()
        self.critic.train()
        self.state_repr.train()
        users, histories = self._states(batch["states"])
        next_users, next_histories = self._states(batch["next_states"])
        actions = torch.as_tensor(np.asarray(batch["actions"]), dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device).reshape(-1, 1)
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device).reshape(-1, 1)
        with torch.no_grad():
            next_states = self.state_repr(next_users, next_histories)
            next_actions = self.target_actor(next_states)
            if c.algorithm == "td3":
                noise = (torch.randn_like(next_actions) * c.target_noise_std).clamp(-c.noise_clip, c.noise_clip)
                next_actions = (next_actions + noise).clamp(-1, 1)
            q_next = self.target_critic(next_states, next_actions)
            if c.algorithm == "td3":
                q_next = torch.minimum(*q_next)
            targets = (rewards + (1 - dones) * c.gamma * q_next).clamp(c.min_q, c.max_q)

        states = self.state_repr(users, histories)
        q = self.critic(states, actions)
        critic_loss = sum(F.mse_loss(value, targets) for value in q) if c.algorithm == "td3" else F.mse_loss(q, targets)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        result = {"critic_loss": float(critic_loss.detach().cpu()), "actor_updated": False}

        if c.algorithm == "ddpg" or self.total_updates % c.policy_delay == 0:
            # The critic trains the shared representation; the policy trains only the actor.
            states = self.state_repr(users, histories).detach()
            self.critic.requires_grad_(False)
            try:
                q_policy = self.critic(states, self.actor(states))
                actor_loss = -(q_policy[0] if c.algorithm == "td3" else q_policy).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_optimizer.step()
            finally:
                self.critic.requires_grad_(True)
            self._soft_update(self.actor, self.target_actor)
            self._soft_update(self.critic, self.target_critic)
            result.update(actor_loss=float(actor_loss.detach().cpu()), actor_updated=True)
        return result

    @torch.no_grad()
    def _soft_update(self, source, target):
        for source_param, target_param in zip(source.parameters(), target.parameters()):
            target_param.lerp_(source_param, self.config.tau)

    def save(self, path):
        """Save a portable inference checkpoint, not an exact training-resume snapshot."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format_version": 1,
            "config": self.config.to_dict(),
            "total_updates": self.total_updates,
            "metadata": self.metadata,
            **{name: getattr(self, name).state_dict() for name in ("actor", "critic", "state_repr")},
        }, path)

    @classmethod
    def load(cls, path, device="auto"):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format; use import_legacy for historical weights")
        agent = cls(Config(**payload["config"]), device)
        for name in ("actor", "critic", "state_repr"):
            getattr(agent, name).load_state_dict(payload[name])
        agent.total_updates = payload["total_updates"]
        agent.metadata = payload.get("metadata", {})
        agent._sync_targets()
        return agent

    def import_legacy(self, actor_path, critic_path, state_repr_path):
        """Load original research weights strictly, with no dimension or key coercion."""
        for name, path in zip(("actor", "critic", "state_repr"), (actor_path, critic_path, state_repr_path)):
            state = torch.load(path, map_location="cpu", weights_only=True)
            getattr(self, name).load_state_dict(state, strict=True)
        self._sync_targets()

    def _sync_targets(self):
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
