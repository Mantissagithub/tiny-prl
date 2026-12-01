from __future__ import annotations

from collections import defaultdict
from math import isclose, isfinite
from typing import TYPE_CHECKING

import verifiers.v1 as vf

from prime_rl.configs.algorithm import GRPOAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantages, trainable_nodes
from prime_rl.utils.utils import import_object

if TYPE_CHECKING:
    from prime_rl.orchestrator.clients import InferenceClient


def default_advantages(rewards, lengths):
    """Length-weighted GRPO centering, with exactly zero credit for tied rewards."""
    centered_rewards = rewards - rewards[:1]
    baseline = (lengths * centered_rewards).sum() / lengths.sum()
    return centered_rewards - baseline


def assign_action_bonus(traces: list[vf.Trace], reward_name: str) -> None:
    decisions = defaultdict(list)
    for trace in traces:
        trainable = {id(node) for node in trainable_nodes(trace)}
        seen = set()
        total = 0.0
        for entry in trace.info.get("action_bonus", ()):
            index, state, value = entry["node"], entry["state"], entry["value"]
            if index in seen or not 0 <= index < len(trace.nodes) or not isfinite(value):
                raise ValueError(f"Invalid action bonus entry in trace {trace.id!r}")
            seen.add(index)
            total += value
            node = trace.nodes[index]
            if id(node) in trainable:
                decisions[state].append((node, value))
        reward = trace.rewards.get(reward_name)
        if reward is None or not isclose(total, reward.value, abs_tol=1e-9):
            raise ValueError(f"Action bonus entries do not match reward {reward_name!r} in trace {trace.id!r}")

    for actions in decisions.values():
        if len({value for _, value in actions}) <= 1:
            continue
        # Center on the alternatives sampled for this decision state.
        baseline = sum(value for _, value in actions) / len(actions)
        for node, value in actions:
            node.advantages = [advantage + value - baseline for advantage in node.advantages]


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the length-weighted group mean
    (optionally length-shaped); action tokens feed the ``rl`` loss."""

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.loss_aggregation = config.loss_aggregation
        self.action_bonus_reward = config.action_bonus_reward
        self.advantage_fn = import_object(config.advantage_fn) if config.advantage_fn else default_advantages
        self.reward_weights_fn = import_object(config.reward_weights_fn) if config.reward_weights_fn else None
        self.group_reward_fn = import_object(config.group_reward_fn) if config.group_reward_fn else None
        self.token_advantages_fn = import_object(config.token_advantages_fn) if config.token_advantages_fn else None

    def prepare_episode(self, episode: vf.Episode, dispatch_step: int) -> None:
        if self.reward_weights_fn is None:
            return
        weights = self.reward_weights_fn(dispatch_step)
        for _, trace in iter_trainable_traces([episode]):
            for name, weight in weights.items():
                if not isfinite(weight) or trace.rewards.get(name) is None or name == self.action_bonus_reward:
                    raise ValueError(f"Cannot schedule reward {name!r} in trace {trace.id!r}")
                trace.rewards[name].weight = weight

    async def score_group(self, episodes: list[vf.Episode]) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        if self.action_bonus_reward is None:
            episode_rewards = [trace.reward for trace in traces]
        else:
            episode_rewards = [
                sum(
                    reward.value
                    for name, reward in trace.rewards.items()
                    if reward is not None and name != self.action_bonus_reward
                )
                for trace in traces
            ]
        if self.group_reward_fn is not None:
            episode_rewards = self.group_reward_fn(traces, episode_rewards)
            if len(episode_rewards) != len(traces) or not all(map(isfinite, episode_rewards)):
                raise ValueError("group_reward_fn must return one finite scalar per trainable trace")
        rewards = torch.tensor(episode_rewards, dtype=torch.float32)
        length_penalty = self.length_penalty
        if length_penalty is None:
            shaped_rewards = rewards
        else:
            output = torch.tensor([trace.num_output_tokens for trace in traces], dtype=rewards.dtype)
            total = torch.tensor([trace.num_total_tokens for trace in traces], dtype=rewards.dtype)
            turns = torch.tensor([trace.num_turns for trace in traces], dtype=rewards.dtype)
            input = total - output
            penalty_frac = (
                length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
                + length_penalty.num_input_tokens_weight * (input / input.max().clamp(min=1))
                + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
            )
            penalty = rewards.mean() * penalty_frac
            shaped_rewards = rewards - penalty
        lengths = torch.tensor(
            [sum(sum(node.mask) for node in trainable_nodes(trace)) for trace in traces], dtype=rewards.dtype
        )
        advantages = torch.as_tensor(self.advantage_fn(shaped_rewards, lengths), dtype=rewards.dtype)
        if advantages.shape != rewards.shape or not torch.isfinite(advantages).all():
            raise ValueError("advantage_fn must return one finite scalar per trainable trace")
        token_advantages = advantages.tolist()
        if self.token_advantages_fn is not None:
            token_advantages = self.token_advantages_fn(traces, token_advantages)
            if not all(isfinite(value) for values in token_advantages for value in values):
                raise ValueError("token_advantages_fn must return finite sampled-token advantages")
        for trace, advantage in zip(traces, token_advantages, strict=True):
            assign_advantages(trace, advantage)
        if self.action_bonus_reward is not None:
            assign_action_bonus(traces, self.action_bonus_reward)
        nodes = [node for trace in traces for node in trainable_nodes(trace)]
        if self.loss_aggregation == "prompt" and nodes:
            # rl weight 1/T_q per token: each group's weights sum to 1, and the trainer divides the
            # rl loss by the sum of rl weights, i.e. the number of groups.
            weight = 1.0 / sum(sum(node.mask) for node in nodes)
            for node in nodes:
                node.loss_weights = {**(node.loss_weights or {}), "rl": [weight if m else 0.0 for m in node.mask]}
