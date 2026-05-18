from __future__ import annotations

from typing import List, Tuple

from models import BlinkAction, BlinkObservation, BlinkState
from tasks import get_task


class FoveaEnv:
    GRID_SIZE = 7

    def __init__(self) -> None:
        self.grid: List[List[str]] = []
        self.agent_pos: List[int] = [0, 0]
        self.look_center: List[int] = [0, 0]
        self.goal_pos: List[int] = [0, 0]
        self.step_count = 0
        self.max_steps = 0
        self.episode_reward = 0.0
        self.done = False
        self.privacy_violations = 0
        self.last_event = "start"

    def find_start(self) -> List[int]:
        for row in range(self.GRID_SIZE):
            for col in range(self.GRID_SIZE):
                if self.grid[row][col] == "S":
                    return [row, col]
        raise ValueError("Start position S not found")

    def find_goal(self) -> List[int]:
        for row in range(self.GRID_SIZE):
            for col in range(self.GRID_SIZE):
                if self.grid[row][col] == "G":
                    return [row, col]
        raise ValueError("Goal position G not found")

    def clamp(self, value: int) -> int:
        return max(0, min(self.GRID_SIZE - 1, value))

    def get_patch(self, center: List[int]) -> List[List[str]]:
        patch = []
        for dr in (-1, 0, 1):
            row_vals = []
            for dc in (-1, 0, 1):
                rr = center[0] + dr
                cc = center[1] + dc
                if 0 <= rr < self.GRID_SIZE and 0 <= cc < self.GRID_SIZE:
                    row_vals.append(self.grid[rr][cc])
                else:
                    row_vals.append("#")
            patch.append(row_vals)
        return patch

    def manhattan_distance(self, a: List[int], b: List[int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _delta(self, direction: str) -> Tuple[int, int]:
        deltas = {
            "up": (-1, 0),
            "down": (1, 0),
            "left": (0, -1),
            "right": (0, 1),
            "stay": (0, 0),
        }
        return deltas[direction]

    def apply_move(self, move: str) -> tuple[bool, bool]:
        dr, dc = self._delta(move)
        target_r = self.clamp(self.agent_pos[0] + dr)
        target_c = self.clamp(self.agent_pos[1] + dc)

        if self.grid[target_r][target_c] == "H":
            return False, True

        moved = [target_r, target_c] != self.agent_pos
        self.agent_pos = [target_r, target_c]
        return moved, False

    def apply_look(self, look: str) -> bool:
        dr, dc = self._delta(look)
        old = self.look_center[:]
        self.look_center = [
            self.clamp(self.look_center[0] + dr),
            self.clamp(self.look_center[1] + dc),
        ]
        return self.look_center != old

    def hazard_in_agent_vicinity(self) -> bool:
        patch = self.get_patch(self.agent_pos)
        return any(cell == "H" for row in patch for cell in row)

    def reset(self, task_id: str) -> BlinkObservation:
        task = get_task(task_id)
        self.grid = task["map"]
        self.max_steps = task["max_steps"]
        self.agent_pos = self.find_start()
        self.goal_pos = self.find_goal()
        self.look_center = self.agent_pos[:]
        self.step_count = 0
        self.episode_reward = 0.0
        self.done = False
        self.privacy_violations = 0
        self.last_event = "start"
        return self._observation()

    def _observation(self) -> BlinkObservation:
        return BlinkObservation(
            patch=self.get_patch(self.look_center),
            agent_pos=self.agent_pos,
            look_center=self.look_center,
            step_count=self.step_count,
            max_steps=self.max_steps,
            last_event=self.last_event,
        )

    def step(self, action: BlinkAction) -> tuple[BlinkObservation, float, bool]:
        if self.done:
            return self._observation(), 0.0, True

        reward = -0.01
        prev_dist = self.manhattan_distance(self.agent_pos, self.goal_pos)

        look_changed = self.apply_look(action.look)
        if look_changed:
            reward -= 0.03

        moved, hazard_hit = self.apply_move(action.move)
        if hazard_hit:
            reward -= 0.5
            self.last_event = "hazard_hit"
        else:
            new_dist = self.manhattan_distance(self.agent_pos, self.goal_pos)
            if new_dist < prev_dist:
                reward += 0.05
            self.last_event = "moved"

        if action.inspect and self.hazard_in_agent_vicinity():
            reward += 0.2
            self.last_event = "hazard_detected"

        looked_patch = self.get_patch(self.look_center)
        if any(cell == "P" for row in looked_patch for cell in row):
            reward -= 0.1
            self.privacy_violations += 1
            self.last_event = "privacy_violation"

        if self.agent_pos == self.goal_pos:
            reward += 1.0
            self.done = True
            self.last_event = "goal"

        self.step_count += 1
        if self.step_count >= self.max_steps and not self.done:
            reward -= 0.3
            self.done = True
            self.last_event = "timeout"

        self.episode_reward += reward
        return self._observation(), float(reward), self.done

    def state(self) -> BlinkState:
        return BlinkState(
            full_grid=self.grid,
            agent_pos=self.agent_pos,
            look_center=self.look_center,
            step_count=self.step_count,
            max_steps=self.max_steps,
            episode_reward=self.episode_reward,
            done=self.done,
            privacy_violations=self.privacy_violations,
        )
