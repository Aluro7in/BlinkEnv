# inference.py
# FoveaEnv — LLM-powered inference agent.
#
# Runs one episode per task (easy / medium / hard) using an OpenAI-compatible
# chat completions API (e.g. Hugging Face Inference Router, Ollama, etc.).
#
# Required environment variables (no defaults — must be set explicitly):
#   API_BASE_URL   e.g. https://router.huggingface.co/v1
#   MODEL_NAME     e.g. google/gemma-2-2b-it
#   HF_TOKEN       your Hugging Face token
#
# Optional:
#   ENV_URL        default http://127.0.0.1:7860

import os
import json
import re
import requests
from openai import OpenAI
from grader import grade_episode

# ── Configuration (no defaults for required vars) ─────────────────
API_BASE_URL: str = os.environ["API_BASE_URL"]
MODEL_NAME: str = os.environ["MODEL_NAME"]
HF_TOKEN: str = os.environ["HF_TOKEN"]
ENV_URL: str = os.environ.get("ENV_URL", "http://127.0.0.1:7860")

# OpenAI-compatible client pointing at the configured inference endpoint
client = OpenAI(api_key=HF_TOKEN, base_url=API_BASE_URL)

MAX_EPISODE_STEPS = 30  # cap per episode in inference mode

# ── Environment helpers ───────────────────────────────────────────

def _reset(task_id: str) -> dict:
    resp = requests.post(f"{ENV_URL}/reset", params={"task_id": task_id}, timeout=15)
    resp.raise_for_status()
    return resp.json()


def _step(action: dict) -> dict:
    resp = requests.post(f"{ENV_URL}/step", json=action, timeout=15)
    resp.raise_for_status()
    return resp.json()


def _get_state() -> dict:
    resp = requests.get(f"{ENV_URL}/state", timeout=15)
    resp.raise_for_status()
    return resp.json()


# ── LLM action extraction ─────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an AI agent navigating a 7x7 grid world under partial observability.

Grid legend:
  S = Start   G = Goal   H = Hazard   P = Private zone   . = Free   # = Out of bounds

You receive a 3x3 patch (your attention window) centred on look_center.
Your body is at agent_pos. You can move and look independently.

Rules:
- Avoid H cells (movement rejected, penalty applied).
- Minimise attention over P cells (privacy penalty per step).
- Use inspect=true when you suspect a hazard nearby.
- Reach G as efficiently as possible.

Respond with ONLY a valid JSON object — no markdown, no explanation:
{"move": "<up|down|left|right|stay>", "look": "<up|down|left|right|stay>", "inspect": <true|false>}
"""

_FALLBACK_ACTION = {"move": "stay", "look": "stay", "inspect": False}


def get_llm_action(obs: dict) -> dict:
    """
    Query the LLM with the current observation and return a parsed action dict.
    Falls back to a safe no-op if the LLM response cannot be parsed.
    """
    patch_str = "\n".join(
        "  " + " ".join(row) for row in obs.get("patch", [])
    )
    user_msg = (
        f"Patch (3x3 attention window):\n{patch_str}\n\n"
        f"agent_pos:   {obs.get('agent_pos')}\n"
        f"look_center: {obs.get('look_center')}\n"
        f"step:        {obs.get('step_count')} / {obs.get('max_steps')}\n"
        f"last_event:  {obs.get('last_event')}\n\n"
        "What is your next action?"
    )

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=64,
        )
        raw = completion.choices[0].message.content or ""
    except Exception as exc:
        print(f"  [LLM error] {exc}")
        return _FALLBACK_ACTION

    # Primary: try direct JSON parse
    try:
        action = json.loads(raw.strip())
        return _validate_action(action)
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: extract first JSON object with regex
    match = re.search(r"\{[^}]+\}", raw, re.DOTALL)
    if match:
        try:
            action = json.loads(match.group())
            return _validate_action(action)
        except (json.JSONDecodeError, ValueError):
            pass

    print(f"  [parse error] Could not extract action from: {raw!r}")
    return _FALLBACK_ACTION


def _validate_action(action: dict) -> dict:
    """Ensure action fields are valid; replace invalid values with safe defaults."""
    valid_dirs = {"up", "down", "left", "right", "stay"}
    move = action.get("move", "stay")
    look = action.get("look", "stay")
    inspect = action.get("inspect", False)

    if move not in valid_dirs:
        move = "stay"
    if look not in valid_dirs:
        look = "stay"
    if not isinstance(inspect, bool):
        inspect = bool(inspect)

    return {"move": move, "look": look, "inspect": inspect}


# ── Episode runner ────────────────────────────────────────────────

def run_episode(task_id: str) -> dict:
    """Run one full episode for the given task and return the graded result."""
    obs = _reset(task_id)

    print(json.dumps({
        "type": "[START]",
        "task": task_id,
        "episode": 1,
        "max_steps": obs.get("max_steps"),
        "agent_pos": obs.get("agent_pos"),
    }))

    total_reward = 0.0
    done = False
    step_num = 0

    while not done and step_num < MAX_EPISODE_STEPS:
        action = get_llm_action(obs)
        result = _step(action)

        obs = result["observation"]
        reward = result.get("reward", 0.0)
        done = result.get("done", False)
        total_reward += reward
        step_num += 1

        print(json.dumps({
            "type": "[STEP]",
            "task": task_id,
            "episode": 1,
            "step": step_num,
            "action": action,
            "reward": round(reward, 4),
            "done": done,
            "event": obs.get("last_event"),
        }))

    # Retrieve full state for grading
    full_state = _get_state()
    reached_goal = obs.get("last_event") == "goal"
    privacy_violations = full_state.get("privacy_violations", 0)
    episode_reward = full_state.get("episode_reward", total_reward)

    scores = grade_episode(
        episode_reward=episode_reward,
        reached_goal=reached_goal,
        privacy_violations=privacy_violations,
        total_steps=step_num,
    )

    end_log = {
        "type": "[END]",
        "task": task_id,
        "episode": 1,
        "score": scores["final_score"],
        "navigation_score": scores["navigation_score"],
        "privacy_efficiency_score": scores["privacy_efficiency_score"],
        "reached_goal": scores["reached_goal"],
    }
    print(json.dumps(end_log))
    return end_log


# ── Main ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"FoveaEnv Inference Agent")
    print(f"  model:   {MODEL_NAME}")
    print(f"  api:     {API_BASE_URL}")
    print(f"  env:     {ENV_URL}")
    print()

    results = []
    for task in ("easy", "medium", "hard"):
        result = run_episode(task)
        results.append(result)
        print()

    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)
    for r in results:
        print(
            f"  {r['task']:<8} score={r['score']:.4f}  "
            f"nav={r['navigation_score']:.4f}  "
            f"priv={r['privacy_efficiency_score']:.4f}  "
            f"goal={r['reached_goal']}"
        )
