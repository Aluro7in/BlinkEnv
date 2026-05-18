# baselines/random_agent.py
# FoveaEnv — Random baseline agent.
#
# Takes uniformly random valid actions each step.
# Expected success rates: easy ~50%, medium ~20%, hard <5%.
#
# Usage:
#   python baselines/random_agent.py

import random
import requests
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grader import grade_episode

BASE_URL = os.environ.get("ENV_URL", "http://127.0.0.1:7860")
TASKS = ["easy", "medium", "hard"]
DIRECTIONS = ["up", "down", "left", "right", "stay"]


def random_action() -> dict:
    return {
        "move": random.choice(DIRECTIONS),
        "look": random.choice(DIRECTIONS),
        "inspect": random.choice([True, False]),
    }


def run_episode(task_id: str) -> dict:
    # Reset
    resp = requests.post(f"{BASE_URL}/reset", params={"task_id": task_id}, timeout=10)
    resp.raise_for_status()
    obs = resp.json()

    max_steps = obs.get("max_steps", 40)
    total_reward = 0.0
    done = False
    step_num = 0

    print(f"\n[{task_id.upper()}] Random agent starting — max_steps={max_steps}")

    while not done and step_num < max_steps:
        action = random_action()
        result = requests.post(f"{BASE_URL}/step", json=action, timeout=10).json()
        obs = result["observation"]
        reward = result.get("reward", 0.0)
        done = result.get("done", False)
        total_reward += reward
        step_num += 1

    # Grade
    state = requests.get(f"{BASE_URL}/state", timeout=10).json()
    reached_goal = obs.get("last_event") == "goal"
    scores = grade_episode(
        episode_reward=state.get("episode_reward", total_reward),
        reached_goal=reached_goal,
        privacy_violations=state.get("privacy_violations", 0),
        total_steps=step_num,
    )

    print(
        f"  steps={step_num}  total_reward={total_reward:.3f}  "
        f"reached_goal={reached_goal}  final_score={scores['final_score']:.4f}"
    )
    return scores


def main():
    print("FoveaEnv — Random Baseline Agent")
    print("=" * 45)
    all_scores = {}
    for task in TASKS:
        all_scores[task] = run_episode(task)

    print("\n" + "=" * 45)
    print(f"{'Task':<10} {'Score':<10} {'Nav':<10} {'Priv':<10} {'Goal'}")
    print("-" * 45)
    for task, s in all_scores.items():
        print(
            f"{task:<10} {s['final_score']:<10.4f} "
            f"{s['navigation_score']:<10.4f} "
            f"{s['privacy_efficiency_score']:<10.4f} "
            f"{s['reached_goal']}"
        )


if __name__ == "__main__":
    main()
