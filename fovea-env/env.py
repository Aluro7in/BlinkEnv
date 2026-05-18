from typing import List, Optional, Tuple
import copy
from models import BlinkAction, BlinkObservation, BlinkState
from tasks import get_task, TASK_REGISTRY

GRID_SIZE = 7
PATCH_SIZE = 3
DIRECTION_DELTA = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
    "stay": (0, 0),
}


class FoveaEnv:
    def __init__(self):
        self.full_grid: List[List[str]] = []
        self.agent_pos: List[int] = [0, 0]
        self.look_center: List[int] = [0, 0]
        self.step_count: int = 0
        self.max_steps: int = 0
        self.episode_reward: float = 0.0
        self.done: bool = False
        self.privacy_violations: int = 0
        self.reached_goal: bool = False
        self.last_event: str = "start"
        self._task_id: str = ""

    def find_start(self, grid: List[List[str]]) -> List[int]:
        for r in range(len(grid)):
            for c in range(len(grid[r])):
                if grid[r][c] == "S":
                    return [r, c]
        return [0, 0]

    def find_goal(self, grid: List[List[str]]) -> List[int]:
        for r in range(len(grid)):
            for c in range(len(grid[r])):
                if grid[r][c] == "G":
                    return [r, c]
        return [0, 0]

    def _clamp(self, val: int) -> int:
        return max(0, min(GRID_SIZE - 1, val))

    def _clamp_pos(self, pos: List[int]) -> List[int]:
        return [self._clamp(pos[0]), self._clamp(pos[1])]

    def get_patch(self, center: List[int]) -> List[List[str]]:
        half = PATCH_SIZE // 2
        patch = []
        for dr in range(-half, half + 1):
            row = []
            for dc in range(-half, half + 1):
                r = center[0] + dr
                c = center[1] + dc
                if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
                    row.append(self.full_grid[r][c])
                else:
                    row.append("#")
            patch.append(row)
        return patch

    def manhattan_distance(self, a: List[int], b: List[int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def hazard_in_agent_vicinity(self) -> bool:
        patch = self.get_patch(self.agent_pos)
        for row in patch:
            if "H" in row:
                return True
        return False

    def _patch_contains_privacy(self, center: List[int]) -> bool:
        patch = self.get_patch(center)
        for row in patch:
            for cell in row:
                if cell == "P":
                    return True
        return False

    def reset(self, task_id: str) -> BlinkObservation:
        task = get_task(task_id)
        self.full_grid = task["map"]
        self.max_steps = task["max_steps"]
        self._task_id = task_id
        self.agent_pos = self.find_start(self.full_grid)
        self.look_center = list(self.agent_pos)
        self.step_count = 0
        self.episode_reward = 0.0
        self.done = False
        self.privacy_violations = 0
        self.reached_goal = False
        self.last_event = "start"

        return BlinkObservation(
            patch=self.get_patch(self.look_center),
            agent_pos=list(self.agent_pos),
            look_center=list(self.look_center),
            step_count=self.step_count,
            max_steps=self.max_steps,
            last_event=self.last_event,
        )

    def _apply_look(self, look_dir: str) -> List[int]:
        delta = DIRECTION_DELTA.get(look_dir, (0, 0))
        new_center = [
            self._clamp(self.look_center[0] + delta[0]),
            self._clamp(self.look_center[1] + delta[1]),
        ]
        return new_center

    def _apply_move(self, move_dir: str) -> Tuple[List[int], bool]:
        if move_dir == "stay":
            return list(self.agent_pos), False
        delta = DIRECTION_DELTA.get(move_dir, (0, 0))
        new_pos = [
            self.agent_pos[0] + delta[0],
            self.agent_pos[1] + delta[1],
        ]
        new_pos = self._clamp_pos(new_pos)
        r, c = new_pos
        if self.full_grid[r][c] == "H":
            return list(self.agent_pos), True
        return new_pos, False

    def step(self, action: BlinkAction) -> Tuple[BlinkObservation, float, bool]:
        if self.done:
            return (
                BlinkObservation(
                    patch=self.get_patch(self.look_center),
                    agent_pos=list(self.agent_pos),
                    look_center=list(self.look_center),
                    step_count=self.step_count,
                    max_steps=self.max_steps,
                    last_event=self.last_event,
                ),
                0.0,
                True,
            )

        self.step_count += 1
        step_reward = 0.0

        step_reward -= 0.01

        old_dist = self.manhattan_distance(self.agent_pos, self.find_goal(self.full_grid))
        new_pos, hazard_rejected = self._apply_move(action.move)
        self.agent_pos = new_pos

        if hazard_rejected:
            self.last_event = "hazard_hit"
            step_reward -= 0.5
        else:
            if action.move != "stay":
                new_dist = self.manhattan_distance(self.agent_pos, self.find_goal(self.full_grid))
                if new_dist < old_dist:
                    step_reward += 0.05
                self.last_event = "moved"

        if action.look != "stay":
            step_reward -= 0.03

        self.look_center = self._apply_look(action.look)

        if self._patch_contains_privacy(self.look_center):
            step_reward -= 0.1
            self.privacy_violations += 1
            if self.last_event not in ("hazard_hit", "goal", "timeout"):
                self.last_event = "privacy_violation"

        if action.inspect and self.hazard_in_agent_vicinity():
            step_reward += 0.2
            if self.last_event not in ("goal", "timeout"):
                self.last_event = "hazard_detected"

        if self.full_grid[self.agent_pos[0]][self.agent_pos[1]] == "G":
            step_reward += 1.0
            self.reached_goal = True
            self.done = True
            self.last_event = "goal"

        if self.step_count >= self.max_steps and not self.reached_goal:
            self.done = True
            self.last_event = "timeout"
            step_reward -= 0.3

        self.episode_reward += step_reward

        obs = BlinkObservation(
            patch=self.get_patch(self.look_center),
            agent_pos=list(self.agent_pos),
            look_center=list(self.look_center),
            step_count=self.step_count,
            max_steps=self.max_steps,
            last_event=self.last_event,
        )
        return obs, round(step_reward, 4), self.done

    def state(self) -> BlinkState:
        return BlinkState(
            full_grid=copy.deepcopy(self.full_grid),
            agent_pos=list(self.agent_pos),
            look_center=list(self.look_center),
            step_count=self.step_count,
            max_steps=self.max_steps,
            episode_reward=round(self.episode_reward, 4),
            done=self.done,
            privacy_violations=self.privacy_violations,
            reached_goal=self.reached_goal,
        )
