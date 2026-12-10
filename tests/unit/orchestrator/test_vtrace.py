import numpy as np
import pytest
import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.types import AssistantMessage, UserMessage

from prime_rl.orchestrator.algo.routing import assign_advantages, trainable_nodes
from prime_rl.orchestrator.algo.vtrace import VTraceTurnCredit, turn_log_ratios, vtrace_returns


def _reference_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    gamma: float,
    lam: float,
    bootstrap: float = 0.0,
) -> np.ndarray:
    next_v = np.append(values[1:], bootstrap)
    deltas = rewards + gamma * next_v - values
    adv = np.empty_like(deltas)
    suffix = 0.0
    for t in range(len(deltas) - 1, -1, -1):
        suffix = deltas[t] + gamma * lam * suffix
        adv[t] = suffix
    return adv


def _make_multiturn_trace(
    turn_token_counts: list[int],
    behavior_lps: list[list[float]],
    trainer_lps: list[list[float]] | None = None,
) -> vf.Trace:
    nodes: list[MessageNode] = [
        MessageNode(
            message=UserMessage(content="prompt"),
            token_ids=[1, 2],
            mask=[False, False],
        )
    ]
    for i, count in enumerate(turn_token_counts):
        nodes.append(
            MessageNode(
                parent=len(nodes) - 1,
                message=AssistantMessage(content=f"turn-{i}"),
                sampled=True,
                token_ids=list(range(10 + i * 10, 10 + i * 10 + count)),
                mask=[True] * count,
                logprobs=behavior_lps[i],
                trainer_logprobs=None if trainer_lps is None else trainer_lps[i],
            )
        )
    return vf.Trace(
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=nodes,
        rewards={},
        ok=True,
    )


def test_vtrace_matches_on_policy_gae_when_log_rhos_zero():
    rewards = np.array([0.0, 0.25, -0.1, 1.0])
    values = np.array([0.1, 0.3, 0.4, 0.6])
    expected_adv = _reference_gae(rewards, values, gamma=0.95, lam=0.8, bootstrap=0.2)

    res_none = vtrace_returns(rewards, values, None, bootstrap_value=0.2, gamma=0.95, lam=0.8)
    res_zero = vtrace_returns(rewards, values, np.zeros_like(rewards), bootstrap_value=0.2, gamma=0.95, lam=0.8)

    np.testing.assert_allclose(res_none.advantages, expected_adv, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_zero.advantages, expected_adv, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_zero.vs, values + expected_adv, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_zero.rhos, np.ones(4))
    np.testing.assert_allclose(res_zero.cs, np.ones(4))


def test_vtrace_truncates_stale_and_extreme_log_ratios():
    rewards = np.array([0.0, 0.0, 1.0])
    values = np.array([0.0, 0.0, 0.0])
    # Turn 0 is very off-policy (ratio << 1), turn 1 is on-policy, turn 2 has extreme positive log_rho.
    log_rhos = np.array([-1000.0, 0.0, 1000.0])

    res = vtrace_returns(rewards, values, log_rhos, gamma=0.9, lam=0.8, rho_bar=1.2, c_bar=0.5)

    assert np.all(np.isfinite(res.vs))
    assert np.all(np.isfinite(res.advantages))
    assert res.rhos[0] == pytest.approx(0.0, abs=1e-12)
    assert res.rhos[2] == pytest.approx(1.2)
    assert res.cs[2] == pytest.approx(0.5)
    # Turn 2: delta_2 = 1.2 * 1.0 = 1.2; Turn 1: c_1 = 0.5 -> 0.9 * 0.8 * 0.5 * 1.2 = 0.432
    assert res.advantages[2] == pytest.approx(1.2)
    assert res.advantages[1] == pytest.approx(0.9 * 0.8 * 0.5 * 1.2)
    assert res.advantages[0] == pytest.approx(0.0, abs=1e-12)


def test_turn_log_ratios_mean_sum_and_fallback():
    trace = _make_multiturn_trace(
        turn_token_counts=[2, 3],
        behavior_lps=[[-1.0, -1.0], [-2.0, -2.0, -2.0]],
        trainer_lps=[[-0.5, -1.5], [-1.0, -2.0, -3.0]],
    )
    nodes = trainable_nodes(trace)
    np.testing.assert_allclose(turn_log_ratios(nodes, aggregation="mean"), [0.0, 0.0])
    np.testing.assert_allclose(turn_log_ratios(nodes, aggregation="sum"), [0.0, 0.0])

    nodes[1].trainer_logprobs = [-1.5, -1.5, -1.5]
    np.testing.assert_allclose(turn_log_ratios(nodes, aggregation="mean"), [0.0, 0.5])
    np.testing.assert_allclose(turn_log_ratios(nodes, aggregation="sum"), [0.0, 1.5])

    # Fallback to 0.0 when target logprobs are absent
    trace_no_target = _make_multiturn_trace([2], [[-1.0, -1.0]], trainer_lps=None)
    np.testing.assert_allclose(turn_log_ratios(trainable_nodes(trace_no_target)), [0.0])


def test_vtrace_turn_credit_broadcasts_and_updates_critic():
    t1 = _make_multiturn_trace([2, 3], [[-1.0, -1.0], [-1.0, -1.0, -1.0]], [[-1.0, -1.0], [-1.0, -1.0, -1.0]])
    t2 = _make_multiturn_trace([2, 2], [[-1.0, -1.0], [-1.0, -1.0]], [[-2.0, -2.0], [-2.0, -2.0]])
    t1.info = {"turn_rewards": [0.0, 1.0]}
    t2.info = {"turn_rewards": [0.0, 0.0]}

    credit_fn = VTraceTurnCredit(
        feature_fn=lambda trace, n: np.column_stack([np.ones(n), np.arange(n, dtype=np.float64)]),
        reward_fn=lambda trace, n: np.asarray(trace.info["turn_rewards"][:n], dtype=np.float64),
        gamma=0.95,
        lam=0.8,
        rho_bar=1.0,
        c_bar=1.0,
        critic_lr=0.1,
    )

    credit = credit_fn([t1, t2], [1.0, -1.0])
    assert len(credit[0]) == 5  # 2 + 3 sampled tokens
    assert len(credit[1]) == 4  # 2 + 2 sampled tokens
    assert credit[0][0] == credit[0][1]  # turn 0 tokens share turn 0 advantage
    assert credit[0][2] == credit[0][3] == credit[0][4]  # turn 1 tokens share turn 1 advantage
    assert credit_fn.weights is not None and np.any(credit_fn.weights != 0.0)

    # Integrates directly with routing.assign_advantages
    for trace, advs in zip([t1, t2], credit, strict=True):
        assign_advantages(trace, advs)
    assert len(trainable_nodes(t1)[0].advantages) == 2
    assert len(trainable_nodes(t1)[1].advantages) == 3
