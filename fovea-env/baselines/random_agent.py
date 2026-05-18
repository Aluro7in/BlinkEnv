import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env import FoveaEnv
from grader import grade_episode

MOVES = ["up", "down", "left", "right", "stay"]
LOOKS = ["up", "down", "left", "right", "stay"]


def run_random(task_id: str):
    env = FoveaEnv()
    obs = env.reset(task_id)
    total_reward = 0.0

    while not env.done:
        from models import BlinkAction

        action = BlinkAction(
            move=random.choice(MOVES),
            look=random.choice(LOOKS),
            inspect=random.choice([True, False]),
        )
        obs, reward, done = env.step(action)
        total_reward += reward

    state = env.state()
    grade = grade_episode(
        episode_reward=state.episode_reward,
        reached_goal=state.reached_goal,
        privacy_violations=state.privacy_violations,
        total_steps=state.step_count,
    )
    print(f"\n=== Random Agent | Task: {task_id} ===")
    print(f"  Total Reward: {state.episode_reward:.4f}")
    print(f"  Steps: {state.step_count}")
    print(f"  Reached Goal: {state.reached_goal}")
    print(f"  Privacy Violations: {state.privacy_violations}")
    print(f"  Navigation Score: {grade['navigation_score']:.4f}")
    print(f"  Privacy Efficiency Score: {grade['privacy_efficiency_score']:.4f}")
    print(f"  Final Score: {grade['final_score']:.4f}")


if __name__ == "__main__":
    for task in ["easy", "medium", "hard"]:
        run_random(task)
