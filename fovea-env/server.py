from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query

from env import FoveaEnv
from models import BlinkAction, BlinkObservation, BlinkState
from tasks import TASKS

app = FastAPI(title="FoveaEnv", version="1.0.0")
env = FoveaEnv()
initialized = False


@app.get("/")
def root() -> dict:
    return {"status": "ok", "env": "FoveaEnv", "version": "1.0.0"}


@app.post("/reset", response_model=BlinkObservation)
def reset(task_id: str = Query(...)) -> BlinkObservation:
    global initialized
    if task_id not in TASKS:
        raise HTTPException(status_code=400, detail="Invalid task_id")
    initialized = True
    return env.reset(task_id)


@app.post("/step")
def step(action: BlinkAction) -> dict:
    if not initialized:
        raise HTTPException(status_code=400, detail="Environment not reset")
    obs, reward, done = env.step(action)
    return {"observation": obs, "reward": reward, "done": done}


@app.get("/state", response_model=BlinkState)
def state() -> BlinkState:
    if not initialized:
        raise HTTPException(status_code=400, detail="Environment not reset")
    return env.state()
