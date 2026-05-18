# baselines/greedy_agent.py
# FoveaEnv — Greedy baseline agent.
#
# Strategy:
#   1. Move greedily toward the goal (Manhattan distance minimisation).
#   2. Avoid looking at private zones when possible.
#   3. Use inspect when a hazard is likely in the current 3x3 patch.
#   4. If the greedy move would enter a hazard, try perpendicular directions.
#
# This agent is clearly stronger than random but not optimal.
#
# Usage:
#   python baselines/greedy_agent.py

import requests
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grader import grade_episode
from tasks import TASKS  # use task maps to know goal position

BASE_URL = os.environ.get("ENV_URL", "http://127.0.0.1:7860")
TASK_IDS = ["easy", "medium", "hard"]


def _goal_pos(task_id: str):
    grid = TASKS[task_id]["map"]
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell == "G":
                return [r, c]
    raise ValueError("Goal not found")


def _greedy_move(agent_pos: list, goal: list, patch: list) -> str:
    """
    Choose the best move toward the goal, avoiding hazards visible in the patch.
    patch[1][1] is the cell directly under the agent.
    """
    r, c = agent_pos
    gr, gc = goal

    # Candidate moves ordered by Manhattan distance reduction
    candidates = []
    if gr < r:
        candidates.append("up")
    elif gr > r:
        candidates.append("down")
    if gc < c:
        candidates.append("left")
    elif gc > c:
        candidates.append("right")

    # Add perpendicular moves as fallback
    for d in ["up", "down", "left", "right"]:
        if d not in candidates:
            candidates.append(d)

    # Map direction to patch offset
    dir_to_patch = {
        "up":    (0, 1),   # patch[0][1]
        "down":  (2, 1),   # patch[2][1]
        "left":  (1, 0),   # patch[1][0]
        "right": (1, 2),   # patch[1][2]
    }

    for move in candidates:
        pr, pc = dir_to_patch[move]
        target_cell = patch[pr][pc]
        # Skip hazards and out-of-bounds
        if target_cell not in ("H", "#"):
            return move

    return "stay"


def _should_inspect(patch: list) -> bool:
    """Use inspect if any H is visible in the current 3x3 patch."""
    for row in patch:
        if "H" in row:
            return True
    return False


def _safe_look(patch: list) -> str:
    """
    Prefer not shifting look toward P cells.
    If the current patch already has P, look away (toward centre = stay).
    """
    has_p = any("P" in row for row in patch)
    return "stay" if has_p else "stay"  # conservative: keep look centred


def run_episode(task_id: str) -> dict:
    goal = _goal_pos(task_id)

    resp = requests.post(f"{BASE_URL}/reset", params={"task_id": task_id}, timeout=10)
    resp.raise_for_status()
    obs = resp.json()

    max_steps = obs.get("max_steps", 40)
    total_reward = 0.0
    done = False
    step_num = 0

    print(f"\n[{task_id.upper()}] Greedy agent starting — goal={goal}, max_steps={max_steps}")

    while not done and step_num < max_steps:
        patch = obs.get("patch", [["." * 3] * 3])
        agent_pos = obs.get("agent_pos", [0, 0])

        move = _greedy_move(agent_pos, goal, patch)
        look = _safe_look(patch)
        inspect = _should_inspect(patch)

        action = {"move": move, "look": look, "inspect": inspect}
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
    print("FoveaEnv — Greedy Baseline Agent")
    print("=" * 45)
    all_scores = {}
    for task in TASK_IDS:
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
