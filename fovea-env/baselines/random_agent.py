from __future__ import annotations

import random

from env import FoveaEnv
from models import BlinkAction

MOVES = ["up", "down", "left", "right", "stay"]


def run() -> None:
    env = FoveaEnv()
    for task in ["easy", "medium", "hard"]:
        env.reset(task)
        done = False
        while not done:
            action = BlinkAction(
                move=random.choice(MOVES),
                look=random.choice(MOVES),
                inspect=bool(random.getrandbits(1)),
            )
            _, _, done = env.step(action)
        st = env.state()
        print(
            f"task={task} total_reward={st.episode_reward:.3f} steps={st.step_count} "
            f"privacy_violations={st.privacy_violations} done={st.done}"
        )


if __name__ == "__main__":
    run()
