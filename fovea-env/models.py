from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


Direction = Literal["up", "down", "left", "right", "stay"]
EventType = Literal[
    "start",
    "moved",
    "hazard_hit",
    "goal",
    "privacy_violation",
    "hazard_detected",
    "timeout",
]


class BlinkAction(BaseModel):
    move: Direction
    look: Direction
    inspect: bool


class BlinkObservation(BaseModel):
    patch: List[List[str]] = Field(..., min_length=3, max_length=3)
    agent_pos: List[int]
    look_center: List[int]
    step_count: int
    max_steps: int
    last_event: EventType


class BlinkState(BaseModel):
    full_grid: List[List[str]]
    agent_pos: List[int]
    look_center: List[int]
    step_count: int
    max_steps: int
    episode_reward: float
    done: bool
    privacy_violations: int
