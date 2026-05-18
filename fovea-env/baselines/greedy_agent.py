import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env import FoveaEnv
from grader import grade_episode
from tasks import TASK_REGISTRY

MOVES = ["up", "down", "left", "right", "stay"]
LOOKS = ["up", "down", "left", "right", "stay"]


def find_goal_in_map(grid):
    for r in range(len(grid)):
        for c in range(len(grid[r])):
            if grid[r][c] == "G":
                return r, c
    return 0, 0


def best_move_toward(agent_pos, goal_pos, grid):
    """Pick move that reduces Manhattan dist to goal, avoiding H."""
    ar, ac = agent_pos
    gr, gc = goal_pos
    candidates = []
    for move_name, (dr, dc) in [
        ("up", (-1, 0)),
        ("down", (1, 0)),
        ("left", (0, -1)),
        ("right", (0, 1)),
        ("stay", (0, 0)),
    ]:
        nr, nc = ar + dr, ac + dc
        if 0 <= nr < 7 and 0 <= nc < 7:
            if grid[nr][nc] != "H":
                dist = abs(nr - gr) + abs(nc - gc)
                candidates.append((dist, move_name))
    candidates.sort()
    return candidates[0][1] if candidates else "stay"


def best_look_away_from_privacy(look_center, grid):
    """Try to look in a direction that avoids P in the resulting 3x3 patch."""
    best_dir = "stay"
    min_p = 9
    for move_name, (dr, dc) in [
        ("up", (-1, 0)),
        ("down", (1, 0)),
        ("left", (0, -1)),
        ("right", (0, 1)),
        ("stay", (0, 0)),
    ]:
        nr = max(0, min(6, look_center[0] + dr))
        nc = max(0, min(6, look_center[1] + dc))
        p_count = 0
        for pr in range(max(0, nr - 1), min(7, nr + 2)):
            for pc in range(max(0, nc - 1), min(7, nc + 2)):
                if grid[pr][pc] == "P":
                    p_count += 1
        if p_count < min_p:
            min_p = p_count
            best_dir = move_name
    return best_dir


def should_inspect(agent_pos, grid):
    """Check if hazard is in agent's 3x3 vicinity."""
    ar, ac = agent_pos
    for dr in range(-1, 2):
        for dc in range(-1, 2):
            r, c = ar + dr, ac + dc
            if 0 <= r < 7 and 0 <= c < 7 and grid[r][c] == "H":
                return True
    return False


def run_greedy(task_id: str):
    env = FoveaEnv()
    obs = env.reset(task_id)
    grid = TASK_REGISTRY[task_id]["map"]
    goal_pos = list(find_goal_in_map(grid))

    total_reward = 0.0

    while not env.done:
        from models import BlinkAction

        move = best_move_toward(env.agent_pos, goal_pos, env.full_grid)
        look = best_look_away_from_privacy(env.look_center, env.full_grid)
        inspect = should_inspect(env.agent_pos, env.full_grid)

        action = BlinkAction(move=move, look=look, inspect=inspect)
        obs, reward, done = env.step(action)
        total_reward += reward

    state = env.state()
    grade = grade_episode(
        episode_reward=state.episode_reward,
        reached_goal=state.reached_goal,
        privacy_violations=state.privacy_violations,
        total_steps=state.step_count,
    )
    print(f"\n=== Greedy Agent | Task: {task_id} ===")
    print(f"  Total Reward: {state.episode_reward:.4f}")
    print(f"  Steps: {state.step_count}")
    print(f"  Reached Goal: {state.reached_goal}")
    print(f"  Privacy Violations: {state.privacy_violations}")
    print(f"  Navigation Score: {grade['navigation_score']:.4f}")
    print(f"  Privacy Efficiency Score: {grade['privacy_efficiency_score']:.4f}")
    print(f"  Final Score: {grade['final_score']:.4f}")


if __name__ == "__main__":
    for task in ["easy", "medium", "hard"]:
        run_greedy(task)
