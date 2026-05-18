from typing import List, Dict
import copy


EASY_MAP: List[List[str]] = [
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', 'H', '.', '.', '.', '.'],
    ['S', '.', '.', '.', '.', '.', 'G'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
]

MEDIUM_MAP: List[List[str]] = [
    ['.', '.', 'H', '.', '.', 'P', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['S', '.', '.', 'H', '.', '.', 'G'],
    ['.', '.', '.', '.', 'H', '.', '.'],
    ['.', 'P', '.', '.', '.', '.', '.'],
    ['.', '.', '.', '.', '.', '.', '.'],
    ['.', '.', '.', 'H', '.', '.', '.'],
]

HARD_MAP: List[List[str]] = [
    ['.', 'H', '.', 'P', '.', 'H', '.'],
    ['.', '.', 'H', '.', 'H', '.', '.'],
    ['S', 'H', '.', '.', '.', 'H', 'G'],
    ['.', '.', 'H', 'P', '.', '.', '.'],
    ['.', 'P', '.', '.', 'H', '.', '.'],
    ['.', '.', '.', 'H', '.', '.', '.'],
    ['.', 'H', 'P', '.', '.', 'H', '.'],
]

TASK_REGISTRY: Dict[str, Dict] = {
    "easy": {
        "map": EASY_MAP,
        "max_steps": 40,
        "description": "Simple navigation with 1 hazard, no private zones.",
    },
    "medium": {
        "map": MEDIUM_MAP,
        "max_steps": 30,
        "description": "Moderate difficulty with 4 hazards and 2 private zones.",
    },
    "hard": {
        "map": HARD_MAP,
        "max_steps": 25,
        "description": "Hard difficulty with 6 hazards blocking direct path and 3 private zones.",
    },
}


def get_task(task_id: str) -> Dict:
    if task_id not in TASK_REGISTRY:
        raise ValueError(f"Unknown task '{task_id}'. Choose from: {list(TASK_REGISTRY.keys())}")
    task = TASK_REGISTRY[task_id]
    return {
        "map": copy.deepcopy(task["map"]),
        "max_steps": task["max_steps"],
        "description": task["description"],
    }
