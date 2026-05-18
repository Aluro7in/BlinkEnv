from __future__ import annotations

from env import FoveaEnv
from models import BlinkAction


def move_toward(agent: list[int], goal: list[int], hazards: set[tuple[int, int]]) -> str:
    candidates = []
    if goal[0] < agent[0]:
        candidates.append("up")
    if goal[0] > agent[0]:
        candidates.append("down")
    if goal[1] < agent[1]:
        candidates.append("left")
    if goal[1] > agent[1]:
        candidates.append("right")
    candidates.append("stay")

    deltas = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1), "stay": (0, 0)}
    for move in candidates:
        dr, dc = deltas[move]
        nr = max(0, min(6, agent[0] + dr))
        nc = max(0, min(6, agent[1] + dc))
        if (nr, nc) not in hazards:
            return move
    return "stay"


def run() -> None:
    env = FoveaEnv()
    for task in ["easy", "medium", "hard"]:
        env.reset(task)
        st = env.state()
        grid = st.full_grid
        hazards = {(r, c) for r in range(7) for c in range(7) if grid[r][c] == "H"}
        privates = {(r, c) for r in range(7) for c in range(7) if grid[r][c] == "P"}
        goal = [r for r in range(7) for c in range(7) if grid[r][c] == "G" for r in [r] for c in [c]][:2]
        goal = [goal[0], goal[1]]

        done = False
        while not done:
            current = env.state()
            move = move_toward(current.agent_pos, goal, hazards)
            look = "stay"
            for pr, pc in privates:
                if abs(pr - current.look_center[0]) + abs(pc - current.look_center[1]) <= 1:
                    look = "up" if current.look_center[0] < 6 else "down"
                    break
            inspect = env.hazard_in_agent_vicinity()
            action = BlinkAction(move=move, look=look, inspect=inspect)
            _, _, done = env.step(action)

        end = env.state()
        print(
            f"task={task} total_reward={end.episode_reward:.3f} steps={end.step_count} "
            f"privacy_violations={end.privacy_violations} done={end.done}"
        )


if __name__ == "__main__":
    run()
