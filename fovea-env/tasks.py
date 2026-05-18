from __future__ import annotations

from copy import deepcopy

EASY_MAP = [
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', 'H', '.', '.', '.', '.'],
    ['S', '.', '.', '.', '.', '.', 'G'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
]

MEDIUM_MAP = [
    ['.', '.', 'H', '.', '.', 'P', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['S', '.', '.', 'H', '.', '.', 'G'],
    ['.', '.', '.', '.', 'H', '.', '.'],
    ['.', 'P', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', 'H', '.', '.', '.'],
]

HARD_MAP = [
    ['.', 'H', '.', 'P', '.', 'H', '.'],
    ['.', '.', 'H', '.', 'H', '.', '.'],
    ['S', 'H', '.', '.', '.', 'H', 'G'],
    ['.', '.', 'H', 'P', '.', '.', '.'],
    ['.', 'P', '.', '.', 'H', '.', '.'],
    ['.', '.', '.', 'H', '.', '.', '.'],
    ['.', 'H', 'P', '.', '.', 'H', '.'],
]

TASKS = {
    "easy": {
        "map": EASY_MAP,
        "max_steps": 40,
        "description": "Single hazard, no private zones.",
    },
    "medium": {
        "map": MEDIUM_MAP,
        "max_steps": 30,
        "description": "Moderate hazards and private-zone exposure risk.",
    },
    "hard": {
        "map": HARD_MAP,
        "max_steps": 25,
        "description": "Blocked direct route, dense hazards and private zones.",
    },
}


def get_task(task_id: str) -> dict:
    task = TASKS[task_id]
    return {
        "map": deepcopy(task["map"]),
        "max_steps": task["max_steps"],
        "description": task["description"],
    }
