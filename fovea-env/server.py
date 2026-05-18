from fastapi import FastAPI, HTTPException, Query
from models import BlinkAction, BlinkObservation, BlinkState
from env import FoveaEnv

app = FastAPI(title="FoveaEnv")
env: FoveaEnv = None
_reset_done: bool = False


@app.get("/")
def root():
    return {"status": "ok", "env": "FoveaEnv", "version": "1.0.0"}


@app.post("/reset", response_model=BlinkObservation)
def reset(task_id: str = Query(..., description="Task ID: easy, medium, or hard")):
    global env, _reset_done
    valid = {"easy", "medium", "hard"}
    if task_id not in valid:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task_id '{task_id}'. Must be one of: {', '.join(sorted(valid))}",
        )
    if env is None:
        env = FoveaEnv()
    obs = env.reset(task_id)
    _reset_done = True
    return obs


@app.post("/step")
def step(action: BlinkAction):
    global _reset_done
    if not _reset_done or env is None:
        raise HTTPException(
            status_code=400,
            detail="Environment not reset. Call /reset before /step.",
        )
    obs, reward, done = env.step(action)
    return {
        "observation": obs.model_dump(),
        "reward": reward,
        "done": done,
    }


@app.get("/state", response_model=BlinkState)
def state():
    if env is None:
        raise HTTPException(
            status_code=400,
            detail="Environment not initialized. Call /reset first.",
        )
    return env.state()
