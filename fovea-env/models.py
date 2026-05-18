# models.py
# FoveaEnv — Pydantic v2 typed schemas for actions, observations, and state.

from typing import List, Literal
from pydantic import BaseModel, Field

# Valid directions for move and look actions
Direction = Literal["up", "down", "left", "right", "stay"]

# Valid event types emitted by the environment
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
    """Action submitted by the agent each step."""

    move: Direction = Field(..., description="Direction to move the agent body")
    look: Direction = Field(..., description="Direction to shift the attention window")
    inspect: bool = Field(..., description="Whether to scan the 3x3 vicinity for hazards")


class BlinkObservation(BaseModel):
    """
    Partial observation returned to the agent.
    The agent only sees a 3x3 patch centred on look_center — not the full grid.
    """

    patch: List[List[str]] = Field(
        ..., description="3x3 visible grid centred on look_center"
    )
    agent_pos: List[int] = Field(
        ..., description="[row, col] current agent body position"
    )
    look_center: List[int] = Field(
        ..., description="[row, col] centre of the attention window"
    )
    step_count: int = Field(..., ge=0, description="Steps taken so far")
    max_steps: int = Field(..., gt=0, description="Maximum steps allowed this episode")
    last_event: EventType = Field(
        ..., description="Most recent event in the environment"
    )


class BlinkState(BaseModel):
    """
    Full hidden state exposed to judges / evaluators only.
    Agents must NOT receive this during evaluation.
    """

    full_grid: List[List[str]] = Field(
        ..., description="Complete 7x7 environment grid"
    )
    agent_pos: List[int] = Field(..., description="Agent body position [row, col]")
    look_center: List[int] = Field(..., description="Attention window centre [row, col]")
    step_count: int = Field(..., ge=0, description="Steps taken so far")
    max_steps: int = Field(..., gt=0, description="Maximum steps allowed this episode")
    episode_reward: float = Field(..., description="Cumulative reward this episode")
    done: bool = Field(..., description="Whether the episode has ended")
    privacy_violations: int = Field(
        ..., ge=0, description="Number of steps where looked-at patch contained P"
    )
