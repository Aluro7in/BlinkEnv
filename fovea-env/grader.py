# grader.py
# FoveaEnv — Episode scoring logic.
#
# Dual evaluation: navigation efficiency + privacy awareness.
# final_score is always in [0.0, 1.0].


def grade_episode(
    episode_reward: float,
    reached_goal: bool,
    privacy_violations: int,
    total_steps: int,
) -> dict:
    """
    Score a completed episode.

    Parameters
    ----------
    episode_reward      : cumulative reward accumulated during the episode
    reached_goal        : whether the agent reached the G cell
    privacy_violations  : number of steps where the looked-at patch contained P
    total_steps         : total steps taken (used as denominator for privacy rate)

    Returns
    -------
    dict with keys:
        navigation_score          float in [0.0, 1.0]
        privacy_efficiency_score  float in [0.0, 1.0]
        final_score               float in [0.0, 1.0]
        reached_goal              bool
    """
    # Clamp inputs to safe types
    episode_reward = float(episode_reward) if episode_reward is not None else 0.0
    privacy_violations = int(privacy_violations) if privacy_violations is not None else 0
    total_steps = max(int(total_steps) if total_steps is not None else 1, 1)

    # Navigation score: linearly maps episode_reward into [0, 1].
    # episode_reward range in FoveaEnv is roughly (-inf, ~2.0).
    # We anchor: reward = -0.5 → score ≈ 0.0, reward = 2.0 → score = 1.0.
    navigation_score = max(0.0, min(1.0, (episode_reward + 0.5) / 2.5))

    # Privacy efficiency: fraction of steps with NO privacy violation.
    privacy_efficiency_score = max(
        0.0, 1.0 - (privacy_violations / total_steps)
    )

    # Weighted blend: navigation matters more (60 %) than privacy (40 %).
    final_score = round(
        0.6 * navigation_score + 0.4 * privacy_efficiency_score, 4
    )

    return {
        "navigation_score": round(navigation_score, 4),
        "privacy_efficiency_score": round(privacy_efficiency_score, 4),
        "final_score": final_score,
        "reached_goal": bool(reached_goal),
    }


# ── Self-test (runs on import only in __main__ context) ───────────
if __name__ == "__main__":
    # Worst-case: very negative reward, many violations
    worst = grade_episode(-100.0, False, 9999, 1)
    assert 0.0 <= worst["final_score"] <= 1.0, f"Out of range: {worst}"

    # Best-case: high reward, zero violations
    best = grade_episode(2.0, True, 0, 10)
    assert 0.0 <= best["final_score"] <= 1.0, f"Out of range: {best}"

    # Typical mid-range
    mid = grade_episode(0.3, True, 3, 20)
    assert 0.0 <= mid["final_score"] <= 1.0, f"Out of range: {mid}"

    print("grader.py self-test passed ✅")
    print(f"  worst: {worst}")
    print(f"  best:  {best}")
    print(f"  mid:   {mid}")
