# env.py
# FoveaEnv — Core environment logic.
#
# This is a symbolic, grid-based benchmark — NOT a numeric gym environment.
# The agent navigates a 7x7 grid under partial observability (3x3 attention
# window) while simultaneously minimising attention over private zones.
#
# Inspired by the constraints of on-device AI assistants such as
# Meta's Ray-Ban Stories / Surfer: limited compute, limited sensor access,
# and strict privacy requirements.

from typing import List, Tuple
from models import BlinkAction, BlinkObservation, BlinkState
from tasks import get_task

# Direction deltas: (row_delta, col_delta)
_DELTAS = {
    "up":    (-1,  0),
    "down":  ( 1,  0),
    "left":  ( 0, -1),
    "right": ( 0,  1),
    "stay":  ( 0,  0),
}


class FoveaEnv:
    """
    Privacy-aware attention navigation environment.

    Public API
    ----------
    reset(task_id)  -> BlinkObservation
    step(action)    -> (BlinkObservation, float, bool)
    state()         -> BlinkState
    """

    def __init__(self) -> None:
        self._grid: List[List[str]] = []
        self._agent_pos: List[int] = [0, 0]
        self._look_center: List[int] = [0, 0]
        self._step_count: int = 0
        self._max_steps: int = 40
        self._episode_reward: float = 0.0
        self._done: bool = False
        self._privacy_violations: int = 0
        self._goal_reached: bool = False
        self._goal_pos: List[int] = [0, 0]
        self._initialised: bool = False

    # ── Public API ────────────────────────────────────────────────

    def reset(self, task_id: str = "easy") -> BlinkObservation:
        """Start a new episode for the given task."""
        task = get_task(task_id)
        self._grid = task["map"]
        self._max_steps = task["max_steps"]

        self._agent_pos = self._find_start()
        self._look_center = self._agent_pos.copy()
        self._goal_pos = self._find_cell("G")

        self._step_count = 0
        self._episode_reward = 0.0
        self._done = False
        self._privacy_violations = 0
        self._goal_reached = False
        self._initialised = True

        return self._make_observation("start")

    def step(self, action: BlinkAction) -> Tuple[BlinkObservation, float, bool]:
        """
        Apply one action and return (observation, reward, done).

        Reward components (applied in order each step):
          -0.01  step cost (always)
          -0.03  look cost (when look direction != "stay")
          -0.1   privacy penalty (when looked-at patch contains any P)
          +0.2   inspect bonus (when inspect=True and H in agent's 3x3 vicinity)
          -0.5   hazard penalty (when agent tries to enter H)
          +0.05  progress bonus (when agent moves closer to G by Manhattan distance)
          +1.0   goal bonus (when agent reaches G)
          -0.3   timeout penalty (when step budget exhausted without reaching G)
        """
        if not self._initialised:
            raise RuntimeError("Call reset() before step().")
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        self._step_count += 1
        reward = -0.01  # step cost
        event = "moved"

        # ── 1. Apply look ─────────────────────────────────────────
        if action.look != "stay":
            self._look_center = self._apply_look(action.look)
            reward -= 0.03

        # ── 2. Privacy check (based on new look_center) ───────────
        if self._patch_contains(self._look_center, "P"):
            reward -= 0.1
            self._privacy_violations += 1
            event = "privacy_violation"

        # ── 3. Inspect ────────────────────────────────────────────
        if action.inspect and self._hazard_in_agent_vicinity():
            reward += 0.2
            event = "hazard_detected"

        # ── 4. Apply move ─────────────────────────────────────────
        if action.move != "stay":
            new_pos = self._apply_move(action.move)
            cell = self._grid[new_pos[0]][new_pos[1]]

            if cell == "H":
                # Movement rejected — agent stays in place
                reward -= 0.5
                event = "hazard_hit"
            elif cell == "G":
                self._agent_pos = new_pos
                reward += 1.0
                self._done = True
                self._goal_reached = True
                event = "goal"
            else:
                # Progress bonus: reward moving closer to goal
                old_dist = self._manhattan_distance(self._agent_pos, self._goal_pos)
                new_dist = self._manhattan_distance(new_pos, self._goal_pos)
                if new_dist < old_dist:
                    reward += 0.05
                self._agent_pos = new_pos

        # ── 5. Timeout ────────────────────────────────────────────
        if not self._done and self._step_count >= self._max_steps:
            reward -= 0.3
            self._done = True
            event = "timeout"

        self._episode_reward += reward
        obs = self._make_observation(event)
        return obs, round(reward, 4), self._done

    def state(self) -> BlinkState:
        """Return the full hidden state (for judges / evaluators only)."""
        return BlinkState(
            full_grid=self._grid,
            agent_pos=self._agent_pos.copy(),
            look_center=self._look_center.copy(),
            step_count=self._step_count,
            max_steps=self._max_steps,
            episode_reward=round(self._episode_reward, 4),
            done=self._done,
            privacy_violations=self._privacy_violations,
        )

    # ── Private helpers ───────────────────────────────────────────

    def _make_observation(self, event: str) -> BlinkObservation:
        return BlinkObservation(
            patch=self._get_patch(self._look_center),
            agent_pos=self._agent_pos.copy(),
            look_center=self._look_center.copy(),
            step_count=self._step_count,
            max_steps=self._max_steps,
            last_event=event,  # type: ignore[arg-type]
        )

    def _find_start(self) -> List[int]:
        return self._find_cell("S")

    def _find_cell(self, symbol: str) -> List[int]:
        for r, row in enumerate(self._grid):
            for c, cell in enumerate(row):
                if cell == symbol:
                    return [r, c]
        raise ValueError(f"Symbol '{symbol}' not found in grid.")

    def _get_patch(self, center: List[int]) -> List[List[str]]:
        """Return the 3x3 patch centred on `center`. Out-of-bounds → '#'."""
        rows, cols = len(self._grid), len(self._grid[0])
        r, c = center
        patch = []
        for dr in (-1, 0, 1):
            row = []
            for dc in (-1, 0, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    row.append(self._grid[nr][nc])
                else:
                    row.append("#")
            patch.append(row)
        return patch

    def _apply_move(self, direction: str) -> List[int]:
        """Return the new agent position after attempting to move (clamped)."""
        dr, dc = _DELTAS[direction]
        rows, cols = len(self._grid), len(self._grid[0])
        r = max(0, min(rows - 1, self._agent_pos[0] + dr))
        c = max(0, min(cols - 1, self._agent_pos[1] + dc))
        return [r, c]

    def _apply_look(self, direction: str) -> List[int]:
        """Return the new look_center after shifting attention (clamped)."""
        dr, dc = _DELTAS[direction]
        rows, cols = len(self._grid), len(self._grid[0])
        r = max(0, min(rows - 1, self._look_center[0] + dr))
        c = max(0, min(cols - 1, self._look_center[1] + dc))
        return [r, c]

    def _manhattan_distance(self, a: List[int], b: List[int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _patch_contains(self, center: List[int], symbol: str) -> bool:
        """Return True if the 3x3 patch centred on `center` contains `symbol`."""
        for row in self._get_patch(center):
            if symbol in row:
                return True
        return False

    def _hazard_in_agent_vicinity(self) -> bool:
        """Return True if any H exists in the 3x3 patch around the agent body."""
        return self._patch_contains(self._agent_pos, "H")
