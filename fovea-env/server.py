# server.py
# FoveaEnv — FastAPI HTTP server.
#
# Endpoints
# ---------
#   GET  /           → health / version info
#   POST /reset      → start new episode, returns BlinkObservation
#   POST /step       → apply action, returns observation + reward + done
#   GET  /state      → full hidden state (for judges)
#
# Runs on port 7860 (Hugging Face Spaces standard).

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from env import FoveaEnv
from models import BlinkAction, BlinkObservation, BlinkState
from grader import grade_episode

VALID_TASKS = {"easy", "medium", "hard"}

app = FastAPI(
    title="FoveaEnv",
    description=(
        "Privacy-aware attention navigation benchmark for resource-constrained AI agents. "
        "Evaluates navigation efficiency and privacy awareness simultaneously under partial observability."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singleton in-memory environment instance
_env = FoveaEnv()
_env_ready = False  # True after first /reset call


# ── Endpoints ─────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "env": "FoveaEnv", "version": "1.0.0"}


@app.post("/reset")
def reset(task_id: str = Query(default="easy")):
    """
    Start a new episode.

    Query param: task_id = easy | medium | hard
    Returns: BlinkObservation JSON
    """
    global _env_ready

    if task_id not in VALID_TASKS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task_id '{task_id}'. Must be one of: {sorted(VALID_TASKS)}",
        )

    obs: BlinkObservation = _env.reset(task_id)
    _env_ready = True
    return obs.model_dump()


@app.post("/step")
def step(action: BlinkAction):
    """
    Apply one action to the environment.

    Request body: BlinkAction JSON
    Returns: { observation, reward, done }
    """
    if not _env_ready:
        raise HTTPException(
            status_code=400,
            detail="Environment not initialised. Call POST /reset first.",
        )

    try:
        obs, reward, done = _env.step(action)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "observation": obs.model_dump(),
        "reward": reward,
        "done": done,
    }


@app.get("/state")
def state():
    """
    Return the full hidden state (for judges / evaluators only).
    Agents must NOT call this during evaluation.
    """
    if not _env_ready:
        raise HTTPException(
            status_code=400,
            detail="Environment not initialised. Call POST /reset first.",
        )
    return _env.state().model_dump()


# ── Entry point ───────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, log_level="info")
