"""Off-policy V-trace turn-level credit assignment (Espeholt et al. / PufferLib puff_advantage).

Computes importance-clipped TD(lambda) targets and advantages for multi-turn trajectories,
reducing identically to on-policy GAE(gamma, lambda) when log_rhos == 0 and protecting both
the critic and policy gradient against stale async rollouts (max_off_policy > 0).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import verifiers.v1 as vf

from prime_rl.orchestrator.algo.routing import trainable_nodes

_LOG_RATIO_CLIP = 50.0


@dataclass(frozen=True)
class VTraceResult:
    """Outputs of a single-trajectory V-trace / off-policy GAE pass."""

    vs: np.ndarray
    advantages: np.ndarray
    td_errors: np.ndarray
    rhos: np.ndarray
    cs: np.ndarray


def vtrace_returns(
    rewards: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    log_rhos: Sequence[float] | np.ndarray | None = None,
    *,
    bootstrap_value: float = 0.0,
    gamma: float = 0.95,
    lam: float = 0.8,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
) -> VTraceResult:
    """Compute off-policy V-trace value targets and GAE advantages for one trajectory.

    Recurrence (PufferLib ``puff_advantage`` / IMPALA V-trace):
        rho_t = min(rho_bar, exp(log_rho_t))
        c_t   = min(c_bar,   exp(log_rho_t))
        delta_t = rho_t * (r_t + gamma * V(s_{t+1}) - V(s_t))
        A_t = delta_t + gamma * lam * c_t * A_{t+1}
        v_t = V(s_t) + A_t

    When ``log_rhos`` is None or all zeros (with ``rho_bar >= 1`` and ``c_bar >= 1``),
    this reduces identically to on-policy GAE(gamma, lam).
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if r.ndim != 1 or v.ndim != 1 or len(r) != len(v):
        raise ValueError(f"rewards and values must be 1D arrays of equal length, got {r.shape} and {v.shape}")
    if rho_bar <= 0.0 or c_bar <= 0.0:
        raise ValueError(f"rho_bar and c_bar must be positive, got rho_bar={rho_bar}, c_bar={c_bar}")

    n = len(r)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return VTraceResult(vs=empty, advantages=empty, td_errors=empty, rhos=empty, cs=empty)

    if log_rhos is None:
        ratios = np.ones(n, dtype=np.float64)
    else:
        lr = np.asarray(log_rhos, dtype=np.float64)
        if lr.shape != (n,):
            raise ValueError(f"log_rhos must have shape {(n,)}, got {lr.shape}")
        ratios = np.exp(np.clip(lr, -_LOG_RATIO_CLIP, _LOG_RATIO_CLIP))

    rhos = np.minimum(rho_bar, ratios)
    cs = np.minimum(c_bar, ratios)

    next_values = np.empty(n, dtype=np.float64)
    if n > 1:
        next_values[:-1] = v[1:]
    next_values[-1] = bootstrap_value

    td_errors = rhos * (r + gamma * next_values - v)
    advantages = np.empty(n, dtype=np.float64)
    suffix = 0.0
    decay = gamma * lam
    for t in range(n - 1, -1, -1):
        suffix = td_errors[t] + decay * cs[t] * suffix
        advantages[t] = suffix

    vs = v + advantages
    return VTraceResult(vs=vs, advantages=advantages, td_errors=td_errors, rhos=rhos, cs=cs)


def turn_log_ratios(
    nodes: Sequence[vf.MessageNode],
    *,
    aggregation: Literal["mean", "sum"] = "mean",
    target_attr: Literal["trainer_logprobs", "reference_logprobs"] = "trainer_logprobs",
) -> np.ndarray:
    """Compute per-turn log importance ratios ``log(pi / mu)`` across trainable nodes.

    Uses ``mean`` per sampled token by default so long LLM turns do not trivially
    underflow ``exp(sum)`` to zero. Falls back to ``0.0`` (on-policy) for turns
    that do not carry target logprobs.
    """
    ratios = np.zeros(len(nodes), dtype=np.float64)
    for i, node in enumerate(nodes):
        target_lps = getattr(node, target_attr, None)
        behavior_lps = node.logprobs
        if target_lps is None or behavior_lps is None:
            continue
        sampled_behavior = (
            [lp for lp, m in zip(behavior_lps, node.mask, strict=True) if m]
            if len(behavior_lps) == len(node.mask)
            else list(behavior_lps)
        )
        sampled_target = (
            [lp for lp, m in zip(target_lps, node.mask, strict=True) if m]
            if len(target_lps) == len(node.mask)
            else list(target_lps)
        )
        if len(sampled_target) != len(sampled_behavior):
            raise ValueError(
                f"target ({len(sampled_target)}) and behavior ({len(sampled_behavior)}) logprobs length mismatch"
            )
        if not sampled_target:
            continue
        diffs = np.asarray(sampled_target, dtype=np.float64) - np.asarray(sampled_behavior, dtype=np.float64)
        ratios[i] = float(diffs.mean() if aggregation == "mean" else diffs.sum())
    return ratios


class VTraceTurnCredit:
    """Stateful CPU linear critic + off-policy V-trace turn credit assigner.

    Drop-in ``token_advantages_fn`` for :class:`~prime_rl.orchestrator.algo.grpo.GRPOAlgorithm`:
    pass ``feature_fn(trace, turn_count) -> np.ndarray`` (shape ``[T, D]``) and
    ``reward_fn(trace, turn_count) -> np.ndarray`` (shape ``[T]``).
    """

    def __init__(
        self,
        feature_fn: Callable[[vf.Trace, int], np.ndarray],
        reward_fn: Callable[[vf.Trace, int], np.ndarray],
        *,
        gamma: float = 0.95,
        lam: float = 0.8,
        rho_bar: float = 1.0,
        c_bar: float = 1.0,
        critic_lr: float = 0.02,
        ridge: float = 1e-4,
        grad_clip: float = 2.0,
        adv_clip: float = 3.0,
        log_ratio_aggregation: Literal["mean", "sum"] = "mean",
        target_attr: Literal["trainer_logprobs", "reference_logprobs"] = "trainer_logprobs",
    ):
        self.feature_fn = feature_fn
        self.reward_fn = reward_fn
        self.gamma = gamma
        self.lam = lam
        self.rho_bar = rho_bar
        self.c_bar = c_bar
        self.critic_lr = critic_lr
        self.ridge = ridge
        self.grad_clip = grad_clip
        self.adv_clip = adv_clip
        self.log_ratio_aggregation = log_ratio_aggregation
        self.target_attr = target_attr
        self.weights: np.ndarray | None = None

    def __call__(self, traces: list[vf.Trace], _episode_advantages: list[float]) -> list[list[float]]:
        all_turn_advs: list[np.ndarray] = []
        per_trace: list[tuple[list[vf.MessageNode], np.ndarray]] = []
        grad: np.ndarray | None = None
        n_states = 0

        for trace in traces:
            nodes = trainable_nodes(trace)
            turn_count = len(nodes)
            if turn_count == 0:
                per_trace.append((nodes, np.empty(0, dtype=np.float64)))
                continue

            x = np.asarray(self.feature_fn(trace, turn_count), dtype=np.float64)
            rewards = np.asarray(self.reward_fn(trace, turn_count), dtype=np.float64)
            if x.ndim != 2 or x.shape[0] != turn_count:
                raise ValueError(f"feature_fn must return shape ({turn_count}, D), got {x.shape}")
            if self.weights is None:
                self.weights = np.zeros(x.shape[1], dtype=np.float64)
            if grad is None:
                grad = np.zeros_like(self.weights)

            values = x @ self.weights
            log_rhos = turn_log_ratios(
                nodes,
                aggregation=self.log_ratio_aggregation,
                target_attr=self.target_attr,
            )
            result = vtrace_returns(
                rewards,
                values,
                log_rhos,
                gamma=self.gamma,
                lam=self.lam,
                rho_bar=self.rho_bar,
                c_bar=self.c_bar,
            )
            grad += x.T @ (values - result.vs)
            n_states += turn_count
            all_turn_advs.append(result.advantages)
            per_trace.append((nodes, result.advantages))

        flat = np.concatenate(all_turn_advs) if all_turn_advs else np.zeros(1, dtype=np.float64)
        mean = float(flat.mean())
        std = float(flat.std())
        scale = std if std > 1e-6 else 1.0

        credit: list[list[float]] = []
        for nodes, advs in per_trace:
            if len(advs) == 0:
                credit.append([])
                continue
            norm_advs = np.clip((advs - mean) / scale, -self.adv_clip, self.adv_clip)
            credit.append(
                [float(a) for node, a in zip(nodes, norm_advs, strict=True) for _ in range(sum(node.mask))]
            )

        if n_states > 0 and grad is not None and self.weights is not None:
            reg = self.ridge * self.weights
            reg[0] = 0.0
            step = np.clip(grad / n_states + reg, -self.grad_clip, self.grad_clip)
            self.weights -= self.critic_lr * step

        return credit
