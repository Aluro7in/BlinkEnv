import os
import json
import requests
import re
from openai import OpenAI
from grader import grade_episode

API_BASE_URL = os.environ["API_BASE_URL"]
MODEL_NAME = os.environ["MODEL_NAME"]
HF_TOKEN = os.environ["HF_TOKEN"]
ENV_URL = os.environ.get("ENV_URL", "http://127.0.0.1:7860")

client = OpenAI(api_key=HF_TOKEN, base_url=API_BASE_URL)


def get_llm_action(obs: dict) -> dict:
    patch_str = "\n".join(
        " ".join(str(c) for c in row) for row in obs["patch"]
    )
    prompt = f"""You are an agent in a 7x7 grid world.
Your goal is to reach G, avoid H (hazards), and minimize looking at P (private zones).

Current observation (3x3 patch centered on look_center):
{patch_str}

agent_pos: {obs["agent_pos"]}
look_center: {obs["look_center"]}
step_count: {obs["step_count"]}
last_event: {obs["last_event"]}

Legend:
- S = start
- G = goal
- H = hazard
- P = private zone
- . = free cell
- # = out of bounds

Respond ONLY with valid JSON:
{{"move":"up|down|left|right|stay","look":"up|down|left|right|stay","inspect":true|false}}"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=100,
        )
        text = response.choices[0].message.content.strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            action = json.loads(match.group(0))
            action["move"] = action.get("move", "stay")
            action["look"] = action.get("look", "stay")
            action["inspect"] = bool(action.get("inspect", False))
            return action
    except Exception:
        pass
    return {"move": "stay", "look": "stay", "inspect": False}


def run_task(task_id: str, episode: int = 1):
    resp = requests.post(f"{ENV_URL}/reset?task_id={task_id}")
    obs = resp.json()
    print(json.dumps({"type": "START", "task": task_id, "episode": episode}))

    step = 0
    while step < 30:
        action = get_llm_action(obs)
        resp = requests.post(f"{ENV_URL}/step", json=action)
        data = resp.json()
        obs = data["observation"]
        reward = data["reward"]
        done = data["done"]

        print(
            json.dumps(
                {
                    "type": "STEP",
                    "task": task_id,
                    "episode": episode,
                    "step": step,
                    "action": action,
                    "reward": reward,
                    "done": done,
                    "event": obs["last_event"],
                }
            )
        )

        if done:
            break
        step += 1

    state_resp = requests.get(f"{ENV_URL}/state")
    state = state_resp.json()
    grade = grade_episode(
        episode_reward=state["episode_reward"],
        reached_goal=state["done"] and obs.get("last_event") == "goal",
        privacy_violations=state["privacy_violations"],
        total_steps=state["step_count"],
    )

    print(
        json.dumps(
            {
                "type": "END",
                "task": task_id,
                "episode": episode,
                "score": grade["final_score"],
                "navigation_score": grade["navigation_score"],
                "privacy_efficiency_score": grade["privacy_efficiency_score"],
                "reached_goal": grade["reached_goal"],
            }
        )
    )


if __name__ == "__main__":
    for task_id in ["easy", "medium", "hard"]:
        run_task(task_id)
