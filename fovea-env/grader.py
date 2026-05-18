def grade_episode(
    episode_reward: float,
    reached_goal: bool,
    privacy_violations: int,
    total_steps: int,
) -> dict:
    navigation_score = max(0.0, min(1.0, (episode_reward + 0.5) / 2.5))
    privacy_efficiency_score = max(
        0.0, 1.0 - (privacy_violations / max(total_steps, 1))
    )
    final_score = round(
        0.6 * navigation_score + 0.4 * privacy_efficiency_score, 4
    )
    return {
        "navigation_score": round(navigation_score, 4),
        "privacy_efficiency_score": round(privacy_efficiency_score, 4),
        "final_score": final_score,
        "reached_goal": reached_goal,
    }


_worst = grade_episode(-100.0, False, 100, 100)
assert 0.0 <= _worst["final_score"] <= 1.0, "final_score out of range"

_best = grade_episode(100.0, True, 0, 10)
assert 0.0 <= _best["final_score"] <= 1.0, "final_score out of range"
