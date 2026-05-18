from pydantic import BaseModel, Field
from typing import List


class BlinkAction(BaseModel):
    move: str = Field(..., pattern="^(up|down|left|right|stay)$")
    look: str = Field(..., pattern="^(up|down|left|right|stay)$")
    inspect: bool


class BlinkObservation(BaseModel):
    patch: List[List[str]]
    agent_pos: List[int]
    look_center: List[int]
    step_count: int
    max_steps: int
    last_event: str


class BlinkState(BaseModel):
    full_grid: List[List[str]]
    agent_pos: List[int]
    look_center: List[int]
    step_count: int
    max_steps: int
    episode_reward: float
    done: bool
    privacy_violations: int
    reached_goal: bool
