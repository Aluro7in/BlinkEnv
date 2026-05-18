"""Self-test suite for FoveaEnv project."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import FoveaEnv
from models import BlinkAction
from grader import grade_episode
from tasks import get_task, TASK_REGISTRY


def test_reset_returns_3x3_patch():
    env = FoveaEnv()
    obs = env.reset("easy")
    assert len(obs.patch) == 3, f"patch rows != 3: {len(obs.patch)}"
    for row in obs.patch:
        assert len(row) == 3, f"patch col != 3: {len(row)}"
    assert obs.step_count == 0, f"step_count != 0: {obs.step_count}"
    assert obs.last_event == "start"
    print("  [PASS] reset returns 3x3 patch with step_count=0")


def test_step_returns_reward_and_done():
    env = FoveaEnv()
    env.reset("easy")
    action = BlinkAction(move="stay", look="stay", inspect=False)
    obs, reward, done = env.step(action)
    assert isinstance(reward, float), f"reward not float: {type(reward)}"
    assert isinstance(done, bool), f"done not bool: {type(done)}"
    print("  [PASS] step returns float reward and bool done")


def test_state_returns_full_grid_length_7():
    env = FoveaEnv()
    env.reset("easy")
    state = env.state()
    assert len(state.full_grid) == 7, f"full_grid rows != 7: {len(state.full_grid)}"
    for row in state.full_grid:
        assert len(row) == 7, f"full_grid col != 7: {len(row)}"
    print("  [PASS] state returns full_grid of length 7")


def test_grader_final_score_in_range():
    worst = grade_episode(-100.0, False, 100, 100)
    assert 0.0 <= worst["final_score"] <= 1.0, f"worst score out of range: {worst['final_score']}"
    best = grade_episode(100.0, True, 0, 10)
    assert 0.0 <= best["final_score"] <= 1.0, f"best score out of range: {best['final_score']}"
    mid = grade_episode(0.0, True, 5, 30)
    assert 0.0 <= mid["final_score"] <= 1.0, f"mid score out of range: {mid['final_score']}"
    print("  [PASS] grader final_score stays in [0.0, 1.0]")


def test_timeout_triggers_done():
    env = FoveaEnv()
    env.reset("easy")
    for _ in range(env.max_steps + 5):
        action = BlinkAction(move="up", look="stay", inspect=False)
        _, _, done = env.step(action)
        if done:
            break
    assert env.done, "env not done after max_steps"
    assert env.last_event == "timeout", f"wrong event: {env.last_event}"
    print("  [PASS] timeout triggers done=True")


def test_goal_reaches_done():
    env = FoveaEnv()
    env.reset("easy")
    start = list(env.agent_pos)
    goal = [2, 6]
    while list(env.agent_pos) != goal:
        dr = goal[0] - env.agent_pos[0]
        dc = goal[1] - env.agent_pos[1]
        move = "stay"
        if dr > 0:
            move = "down"
        elif dr < 0:
            move = "up"
        elif dc > 0:
            move = "right"
        elif dc < 0:
            move = "left"
        action = BlinkAction(move=move, look="stay", inspect=False)
        _, _, done = env.step(action)
        if done:
            break
    assert env.reached_goal, "agent did not reach goal"
    assert env.last_event == "goal", f"wrong event: {env.last_event}"
    print("  [PASS] goal triggers done=True with last_event='goal'")


def test_hazard_rejection():
    env = FoveaEnv()
    obs = env.reset("easy")
    hazard_pos = [1, 2]
    env.agent_pos = [0, 2]
    env.look_center = [0, 2]
    action = BlinkAction(move="down", look="stay", inspect=False)
    obs, reward, done = env.step(action)
    assert env.agent_pos == [0, 2], "agent moved into hazard"
    assert reward == -0.51, f"unexpected reward: {reward}"
    assert env.last_event == "hazard_hit", f"wrong event: {env.last_event}"
    print("  [PASS] hazard rejection works")


def test_privacy_penalty():
    env = FoveaEnv()
    env.reset("medium")
    env.agent_pos = [0, 5]
    env.look_center = [0, 5]
    state_before = env.state()
    action = BlinkAction(move="stay", look="stay", inspect=False)
    obs, reward, done = env.step(action)
    assert reward <= -0.11, f"privacy penalty not applied: {reward}"
    print("  [PASS] privacy penalty applied when looking at P")


def test_task_deepcopy():
    t1 = get_task("easy")
    t2 = get_task("easy")
    t1["map"][0][0] = "X"
    assert t2["map"][0][0] != "X", "tasks share mutable state"
    print("  [PASS] task deepcopy works")


def test_inspect_bonus():
    env = FoveaEnv()
    env.reset("easy")
    env.agent_pos = [1, 1]
    env.look_center = [1, 1]
    action = BlinkAction(move="stay", look="stay", inspect=True)
    obs, reward, done = env.step(action)
    assert reward >= 0.19, f"inspect bonus not applied: {reward}"
    print("  [PASS] inspect bonus works")


def test_out_of_bounds_clamping():
    env = FoveaEnv()
    env.reset("easy")
    env.agent_pos = [0, 0]
    env.look_center = [0, 0]
    action = BlinkAction(move="up", look="up", inspect=False)
    obs, reward, done = env.step(action)
    assert env.agent_pos == [0, 0], "agent went out of bounds"
    assert env.look_center == [0, 0], "look_center went out of bounds"
    print("  [PASS] out-of-bounds clamping works")


def test_agent_cannot_enter_h():
    env = FoveaEnv()
    env.reset("hard")
    env.agent_pos = [0, 0]
    env.look_center = [0, 0]
    action = BlinkAction(move="right", look="stay", inspect=False)
    _, reward, _ = env.step(action)
    assert env.agent_pos == [0, 0], "agent entered hazard cell"
    print("  [PASS] agent cannot enter H cells")


if __name__ == "__main__":
    tests = [
        test_reset_returns_3x3_patch,
        test_step_returns_reward_and_done,
        test_state_returns_full_grid_length_7,
        test_grader_final_score_in_range,
        test_timeout_triggers_done,
        test_goal_reaches_done,
        test_hazard_rejection,
        test_privacy_penalty,
        test_task_deepcopy,
        test_inspect_bonus,
        test_out_of_bounds_clamping,
        test_agent_cannot_enter_h,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
    sys.exit(0 if passed == len(tests) else 1)
