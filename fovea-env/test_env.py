# test_env.py
# FoveaEnv — Internal validation test suite.
#
# Run: python test_env.py
# All tests must pass before deployment.

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import FoveaEnv
from models import BlinkAction
from grader import grade_episode

PASS = "✅"
FAIL = "❌"
results = []


def check(name: str, condition: bool, detail: str = ""):
    status = PASS if condition else FAIL
    msg = f"{status} {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    results.append(condition)
    if not condition:
        raise AssertionError(f"FAILED: {name}  {detail}")


print("=" * 55)
print("FoveaEnv — Internal Test Suite")
print("=" * 55)

env = FoveaEnv()

# ── Test 1: reset returns 3x3 patch and step_count=0 ─────────────
obs = env.reset("easy")
check("reset() returns 3x3 patch",
      len(obs.patch) == 3 and all(len(r) == 3 for r in obs.patch))
check("reset() step_count == 0", obs.step_count == 0)
check("reset() last_event == 'start'", obs.last_event == "start")
check("reset() agent_pos == [2, 0]", obs.agent_pos == [2, 0],
      f"got {obs.agent_pos}")

# ── Test 2: step returns reward float and done bool ───────────────
action = BlinkAction(move="right", look="stay", inspect=False)
obs2, reward, done = env.step(action)
check("step() reward is float", isinstance(reward, float))
check("step() done is bool", isinstance(done, bool))
check("step() step_count == 1", obs2.step_count == 1)
check("step() agent moved right", obs2.agent_pos == [2, 1],
      f"got {obs2.agent_pos}")

# ── Test 3: state returns full_grid of length 7 ───────────────────
state = env.state()
check("state() full_grid has 7 rows", len(state.full_grid) == 7)
check("state() full_grid rows have 7 cols",
      all(len(r) == 7 for r in state.full_grid))
check("state() episode_reward is float", isinstance(state.episode_reward, float))

# ── Test 4: hazard hit — movement rejected, penalty applied ───────
env.reset("easy")
env._agent_pos = [1, 1]  # place agent adjacent to H at [1,2]
obs_h, reward_h, _ = env.step(BlinkAction(move="right", look="stay", inspect=False))
check("hazard_hit: reward <= -0.5", reward_h <= -0.5, f"got {reward_h}")
check("hazard_hit: last_event correct", obs_h.last_event == "hazard_hit")
check("hazard_hit: agent did not move", obs_h.agent_pos == [1, 1],
      f"got {obs_h.agent_pos}")

# ── Test 5: goal reached ──────────────────────────────────────────
env.reset("easy")
env._agent_pos = [2, 5]  # one step left of G at [2,6]
obs_g, reward_g, done_g = env.step(BlinkAction(move="right", look="stay", inspect=False))
check("goal: done == True", done_g is True)
check("goal: reward >= 0.9", reward_g >= 0.9, f"got {reward_g}")
check("goal: last_event == 'goal'", obs_g.last_event == "goal")

# ── Test 6: timeout triggers done=True ───────────────────────────
env.reset("easy")
env._max_steps = 2
env.step(BlinkAction(move="stay", look="stay", inspect=False))
_, _, done_t = env.step(BlinkAction(move="stay", look="stay", inspect=False))
check("timeout: done == True after max_steps", done_t is True)

# ── Test 7: grader final_score stays in [0.0, 1.0] ───────────────
for ep_r, goal, priv, steps in [
    (-100.0, False, 9999, 1),
    (2.0, True, 0, 10),
    (0.0, False, 0, 1),
    (0.5, True, 5, 20),
]:
    s = grade_episode(ep_r, goal, priv, steps)
    check(
        f"grader final_score in [0,1] for reward={ep_r}",
        0.0 <= s["final_score"] <= 1.0,
        str(s),
    )

# ── Test 8: all 3 tasks reset correctly ──────────────────────────
for task_id in ["easy", "medium", "hard"]:
    obs_t = env.reset(task_id)
    st = env.state()
    check(f"reset({task_id}) step_count==0", obs_t.step_count == 0)
    check(f"reset({task_id}) full_grid 7x7",
          len(st.full_grid) == 7 and all(len(r) == 7 for r in st.full_grid))

# ── Test 9: privacy violation tracking ───────────────────────────
env.reset("medium")
# Look toward [0,5] which is P in medium map — shift look_center there
env._look_center = [0, 5]
_, _, _ = env.step(BlinkAction(move="stay", look="stay", inspect=False))
st2 = env.state()
check("privacy_violations incremented", st2.privacy_violations >= 1,
      f"got {st2.privacy_violations}")

# ── Test 10: inspect bonus ────────────────────────────────────────
env.reset("easy")
env._agent_pos = [1, 1]  # adjacent to H at [1,2]
_, reward_i, _ = env.step(BlinkAction(move="stay", look="stay", inspect=True))
# Should get inspect bonus (+0.2) minus step cost (-0.01) = +0.19
check("inspect bonus applied", reward_i > 0.0, f"got {reward_i}")

# ── Summary ───────────────────────────────────────────────────────
print()
print("=" * 55)
passed = sum(results)
total = len(results)
if passed == total:
    print(f"🏆 ALL {total} TESTS PASSED — FoveaEnv is ready!")
else:
    print(f"⚠️  {passed}/{total} tests passed.")
print("=" * 55)
