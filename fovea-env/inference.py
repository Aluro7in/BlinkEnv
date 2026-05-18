from __future__ import annotations

import json
import os
import re

import requests
from openai import OpenAI

from grader import grade_episode

API_BASE_URL = os.environ["API_BASE_URL"]
MODEL_NAME = os.environ["MODEL_NAME"]
HF_TOKEN = os.environ["HF_TOKEN"]
ENV_URL = os.environ.get("ENV_URL", "http://127.0.0.1:7860")

client = OpenAI(api_key=HF_TOKEN, base_url=API_BASE_URL)
FALLBACK_ACTION = {"move": "stay", "look": "stay", "inspect": False}


def get_llm_action(obs: dict) -> dict:
    prompt = (
        "You are controlling a privacy-aware agent. Return only JSON with keys move, look, inspect.\n"
        "Legend: S=start, G=goal, H=hazard, P=private zone, .=free, #=out-of-bounds.\n"
        f"patch={obs['patch']}\n"
        f"agent_pos={obs['agent_pos']}\n"
        f"look_center={obs['look_center']}\n"
        f"steps={obs['step_count']}/{obs['max_steps']}\n"
        f"last_event={obs['last_event']}\n"
        "Output format exactly: {\"move\":\"up|down|left|right|stay\",\"look\":\"up|down|left|right|stay\",\"inspect\":true|false}"
    )
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        content = response.choices[0].message.content or ""
        try:
            action = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, re.DOTALL)
            action = json.loads(match.group(0)) if match else FALLBACK_ACTION
        if action.get("move") not in {"up", "down", "left", "right", "stay"}:
            return FALLBACK_ACTION
        if action.get("look") not in {"up", "down", "left", "right", "stay"}:
            return FALLBACK_ACTION
        if not isinstance(action.get("inspect"), bool):
            return FALLBACK_ACTION
        return action
    except Exception:
        return FALLBACK_ACTION


def run_episode(task: str, episode: int = 1) -> None:
    obs = requests.post(f"{ENV_URL}/reset", params={"task_id": task}, timeout=10).json()
    print(json.dumps({"type": "[START]", "task": task, "episode": episode}))

    for step in range(1, 31):
        action = get_llm_action(obs)
        result = requests.post(f"{ENV_URL}/step", json=action, timeout=10).json()
        obs = result["observation"]
        print(
            json.dumps(
                {
                    "type": "[STEP]",
                    "task": task,
                    "episode": episode,
                    "step": step,
                    "action": action,
                    "reward": result["reward"],
                    "done": result["done"],
                    "event": obs["last_event"],
                }
            )
        )
        if result["done"]:
            break

    st = requests.get(f"{ENV_URL}/state", timeout=10).json()
    reached_goal = st["agent_pos"] == [2, 6]
    score = grade_episode(
        episode_reward=st["episode_reward"],
        reached_goal=reached_goal,
        privacy_violations=st["privacy_violations"],
        total_steps=st["step_count"],
    )
    print(
        json.dumps(
            {
                "type": "[END]",
                "task": task,
                "episode": episode,
                "score": score["final_score"],
                "navigation_score": score["navigation_score"],
                "privacy_efficiency_score": score["privacy_efficiency_score"],
                "reached_goal": score["reached_goal"],
            }
        )
    )


if __name__ == "__main__":
    for task_id in ["easy", "medium", "hard"]:
        run_episode(task_id)
