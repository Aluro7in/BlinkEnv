# tasks.py
# FoveaEnv — Fixed 7x7 task maps for easy / medium / hard difficulty levels.
#
# Legend:
#   S = Start      G = Goal       H = Hazard
#   P = Private    . = Free cell

from copy import deepcopy
from typing import Dict, Any

# ── Easy ──────────────────────────────────────────────────────────
# 1 hazard, 0 private zones, 40 steps max.
# A random policy succeeds ~50 % of the time.
EASY_MAP: list[list[str]] = [
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', 'H', '.', '.', '.', '.'],
    ['S', '.', '.', '.', '.', '.', 'G'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
]

# ── Medium ────────────────────────────────────────────────────────
# 4 hazards, 2 private zones, 30 steps max.
# A random policy succeeds ~20 % of the time.
MEDIUM_MAP: list[list[str]] = [
    ['.', '.', 'H', '.', '.', 'P', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['S', '.', '.', 'H', '.', '.', 'G'],
    ['.', '.', '.', '.', 'H', '.', '.'],
    ['.', 'P', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', 'H', '.', '.', '.'],
]

# ── Hard ──────────────────────────────────────────────────────────
# 6 hazards blocking the direct path, 3 private zones, 25 steps max.
# A random policy succeeds < 5 % of the time.
# The agent MUST use inspect + smart routing to succeed.
HARD_MAP: list[list[str]] = [
    ['.', 'H', '.', 'P', '.', 'H', '.'],
    ['.', '.', 'H', '.', 'H', '.', '.'],
    ['S', 'H', '.', '.', '.', 'H', 'G'],
    ['.', '.', 'H', 'P', '.', '.', '.'],
    ['.', 'P', '.', '.', 'H', '.', '.'],
    ['.', '.', '.', 'H', '.', '.', '.'],
    ['.', 'H', 'P', '.', '.', 'H', '.'],
]

# ── Task registry ─────────────────────────────────────────────────
TASKS: Dict[str, Dict[str, Any]] = {
    "easy": {
        "map": EASY_MAP,
        "max_steps": 40,
        "description": "1 hazard, 0 private zones — random policy succeeds ~50 %",
    },
    "medium": {
        "map": MEDIUM_MAP,
        "max_steps": 30,
        "description": "4 hazards, 2 private zones — random policy succeeds ~20 %",
    },
    "hard": {
        "map": HARD_MAP,
        "max_steps": 25,
        "description": "6 hazards blocking direct path, 3 private zones — random policy < 5 %",
    },
}


def get_task(task_id: str) -> Dict[str, Any]:
    """
    Return a fresh copy of the requested task.
    Deep-copying the map is critical — episodes must not mutate the originals.
    """
    if task_id not in TASKS:
        raise ValueError(
            f"Unknown task_id '{task_id}'. Valid options: {list(TASKS.keys())}"
        )
    task = TASKS[task_id]
    return {
        "map": deepcopy(task["map"]),
        "max_steps": task["max_steps"],
        "description": task["description"],
    }
