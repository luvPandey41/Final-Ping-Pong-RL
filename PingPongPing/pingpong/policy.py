"""Small squashed-Gaussian actor-critic."""

import torch
from torch import nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, observation_size, action_size=3):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(observation_size, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
        )
        self.actor = nn.Linear(128, action_size)
        self.late_actor = nn.Linear(128, action_size)
        self.deep_actor = nn.Linear(128, action_size)
        self.endgame_actor = nn.Linear(128, action_size)
        self.marathon_actor = nn.Linear(128, action_size)
        self.critic = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.full((action_size,), -1.0))
        self.late_log_std = nn.Parameter(torch.zeros(action_size))
        self.deep_log_std = nn.Parameter(torch.zeros(action_size))
        self.endgame_log_std = nn.Parameter(torch.zeros(action_size))
        self.marathon_log_std = nn.Parameter(torch.zeros(action_size))
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.late_actor.weight)
        nn.init.zeros_(self.late_actor.bias)
        nn.init.zeros_(self.deep_actor.weight)
        nn.init.zeros_(self.deep_actor.bias)
        nn.init.zeros_(self.endgame_actor.weight)
        nn.init.zeros_(self.endgame_actor.bias)
        nn.init.zeros_(self.marathon_actor.weight)
        nn.init.zeros_(self.marathon_actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def distribution_and_value(self, observation):
        stage = observation[:, 35]
        phase = torch.argmax(observation[:, 32:36], dim=-1)
        late_mask = (
            (phase == 3) & (stage >= 0.5) & (stage < 0.75)
        ).to(observation.dtype).unsqueeze(-1)
        deep_stage = (phase == 3) & (stage >= 0.75) & (stage < 0.9)
        endgame_stage = (phase == 3) & (stage >= 0.9) & (stage < 0.95)
        marathon_stage = (phase == 3) & (stage >= 0.95) & (stage < 1.0)
        deep_mask = deep_stage.to(observation.dtype).unsqueeze(-1)
        endgame_mask = endgame_stage.to(observation.dtype).unsqueeze(-1)
        marathon_mask = marathon_stage.to(observation.dtype).unsqueeze(-1)
        # Preserve the old trunk input for late states. The stage marker
        # selects an independent head without perturbing its learned features.
        trunk_observation = observation.clone()
        trunk_observation[:, 35] = torch.where(
            deep_stage | endgame_stage | marathon_stage,
            torch.full_like(stage, 0.5),
            stage,
        )
        features = self.trunk(trunk_observation)
        mean = (
            self.actor(features)
            + late_mask * self.late_actor(features)
            + deep_mask * self.deep_actor(features)
            + endgame_mask * self.endgame_actor(features)
            + marathon_mask * self.marathon_actor(features)
        )
        log_std = (
            self.log_std.unsqueeze(0)
            + late_mask * self.late_log_std.unsqueeze(0)
            + deep_mask * self.deep_log_std.unsqueeze(0)
            + endgame_mask * self.endgame_log_std.unsqueeze(0)
            + marathon_mask * self.marathon_log_std.unsqueeze(0)
        )
        std = log_std.exp().expand_as(mean)
        return Normal(mean, std), self.critic(features).squeeze(-1)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Older checkpoints used one residual head for all late returns.
        # Seed the isolated deep head from it so loading a pre-split policy
        # preserves behavior at every rally stage.
        if "deep_actor.weight" not in state_dict and "late_actor.weight" in state_dict:
            state_dict = state_dict.copy()
            state_dict["deep_actor.weight"] = state_dict["late_actor.weight"]
            state_dict["deep_actor.bias"] = state_dict["late_actor.bias"]
            if "late_log_std" in state_dict:
                state_dict["deep_log_std"] = state_dict["late_log_std"]
        if "endgame_actor.weight" not in state_dict:
            state_dict = state_dict.copy()
            source = "deep_actor" if "deep_actor.weight" in state_dict else "late_actor"
            state_dict["endgame_actor.weight"] = state_dict[f"{source}.weight"]
            state_dict["endgame_actor.bias"] = state_dict[f"{source}.bias"]
            state_dict["endgame_log_std"] = state_dict.get(
                "deep_log_std", state_dict.get("late_log_std", self.endgame_log_std)
            )
        if "marathon_actor.weight" not in state_dict:
            state_dict = state_dict.copy()
            source = "endgame_actor" if "endgame_actor.weight" in state_dict else "deep_actor"
            state_dict["marathon_actor.weight"] = state_dict[f"{source}.weight"]
            state_dict["marathon_actor.bias"] = state_dict[f"{source}.bias"]
            state_dict["marathon_log_std"] = state_dict.get(
                "endgame_log_std", state_dict.get("deep_log_std", self.marathon_log_std)
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @staticmethod
    def log_probability(distribution, raw_action):
        action = torch.tanh(raw_action)
        return (
            distribution.log_prob(raw_action)
            - torch.log(1.0 - action.square() + 1e-6)
        ).sum(-1)

    def deterministic_action(self, observation):
        distribution, _ = self.distribution_and_value(observation)
        return torch.tanh(distribution.mean)
