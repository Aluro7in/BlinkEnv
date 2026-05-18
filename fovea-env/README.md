# FoveaEnv is a privacy-aware attention benchmark for resource-constrained AI agents, not a generic grid navigation game.

FoveaEnv is the first OpenEnv benchmark that simultaneously evaluates navigation efficiency and privacy awareness under compute constraints, directly modeling the challenge faced by on-device AI assistants like Meta’s Ray-Ban Stories.

## Overview
FoveaEnv is a symbolic 7x7 environment where an agent must reach a goal while avoiding hazards and minimizing unnecessary attention over private zones under a strict 3x3 partial-observation window.

## Why This Matters
On-device assistants (e.g., smart glasses) operate with limited compute, partial sensing, and real-world privacy constraints. FoveaEnv captures this trade-off with dual objectives:
- Efficient goal-directed behavior
- Privacy-efficient attention allocation

## Meta / Smart Glasses Context
Selective perception and attention control are critical for wearables. FoveaEnv reflects this by decoupling movement from gaze (`move` vs `look`) and penalizing privacy-zone exposure when attention lingers over sensitive areas.

## Folder Structure
- `env.py` - Core environment logic and reward mechanics
- `models.py` - Typed Pydantic schemas
- `tasks.py` - Fixed easy/medium/hard maps
- `grader.py` - Episode scoring functions
- `server.py` - FastAPI HTTP interface
- `inference.py` - LLM-driven rollouts
- `baselines/random_agent.py` - Random baseline
- `baselines/greedy_agent.py` - Greedy stronger baseline
- `openenv.yaml` - OpenEnv metadata
- `requirements.txt` - Minimal dependencies
- `Dockerfile` - Deployment image

## State Schema
| Field | Type | Description |
|---|---|---|
| `full_grid` | `List[List[str]]` | Hidden full 7x7 world |
| `agent_pos` | `List[int]` | Agent row/col |
| `look_center` | `List[int]` | Attention center row/col |
| `step_count` | `int` | Current step count |
| `max_steps` | `int` | Episode step limit |
| `episode_reward` | `float` | Running episode reward |
| `done` | `bool` | Episode termination flag |
| `privacy_violations` | `int` | Count of privacy-penalized steps |

## Action Schema
| Field | Type | Allowed |
|---|---|---|
| `move` | `str` | up/down/left/right/stay |
| `look` | `str` | up/down/left/right/stay |
| `inspect` | `bool` | true/false |

## Reward Formula
Per-step reward components:
- `+1.0` on reaching goal
- `+0.05` if move reduces Manhattan distance to goal
- `+0.2` if `inspect=true` and hazard exists in agent 3x3 vicinity
- `-0.01` step cost
- `-0.03` if look changes
- `-0.1` if looked-at patch contains private zone `P`
- `-0.5` if attempted move into hazard `H`
- `-0.3` timeout penalty

## Grader / Scoring
`grade_episode` computes:
- `navigation_score = clamp((episode_reward + 0.5)/2.5)`
- `privacy_efficiency_score = max(0, 1 - privacy_violations/steps)`
- `final_score = 0.6 * navigation_score + 0.4 * privacy_efficiency_score`

## API Endpoints
- `GET /`
- `POST /reset?task_id=easy|medium|hard`
- `POST /step`
- `GET /state`

### curl Examples
```bash
curl -s http://127.0.0.1:7860/

curl -s -X POST "http://127.0.0.1:7860/reset?task_id=easy"

curl -s -X POST http://127.0.0.1:7860/step \
  -H "Content-Type: application/json" \
  -d '{"move":"right","look":"stay","inspect":false}'

curl -s http://127.0.0.1:7860/state
```

## Local Run
```bash
python -m uvicorn server:app --host 0.0.0.0 --port 7860
```

## Docker Run
```bash
docker build -t fovea-env .
docker run --rm -p 7860:7860 fovea-env
```

## Hugging Face Spaces (Docker)
Use this repository as a Docker Space. Ensure the app binds to `0.0.0.0:7860` and keep environment variables configured for `inference.py` if running hosted LLM evaluation.

## inference.py Usage
```bash
export API_BASE_URL="https://your-openai-compatible-endpoint/v1"
export MODEL_NAME="your-model"
export HF_TOKEN="your-token"
export ENV_URL="http://127.0.0.1:7860"
python inference.py
```

## Baseline Agents
```bash
python baselines/random_agent.py
python baselines/greedy_agent.py
```

## Unique Edge
FoveaEnv jointly measures navigation performance and privacy efficiency in one benchmark, reflecting the constraints and responsibilities of real-world on-device assistants.
