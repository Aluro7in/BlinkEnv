---
title: "FoveaEnv_"
colorFrom: purple
colorTo: pink
sdk: docker
sdk_version: 4.26.0
python_version: "3.10"
app_file: app.py
pinned: false
---

<div align="center">

# 🧠 FoveaEnv

### *Privacy-Aware Attention Navigation Benchmark*

> **For resource-constrained AI agents** — Motivated by the real-world constraints of on-device AI assistants like **Meta's Ray-Ban Surfer**.

[![Docker](https://img.shields.io/badge/SDK-Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://hub.docker.com)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-Spaces-FFD21E?style=for-the-badge)](https://huggingface.co/spaces)
[![OpenEnv](https://img.shields.io/badge/OpenEnv-Compatible-brightgreen?style=for-the-badge)](https://openenv.ai)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](./License)

---

</div>

## 📖 Table of Contents

- [What is FoveaEnv?](#what-is-foveaenv)
- [Key Features](#key-features)
- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Setup & Installation](#setup--installation)
- [Running the Application](#running-the-application)
- [API Reference](#api-reference)
- [Environment Details](#environment-details)
- [Scoring System](#scoring-system)
- [Training an RL Agent](#training-an-rl-agent)
- [Running Baseline Agents](#running-baseline-agents)
- [LLM Inference Agent](#llm-inference-agent)
- [Docker Deployment](#docker-deployment)
- [Hugging Face Spaces Deployment](#hugging-face-spaces-deployment)
- [Testing](#testing)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

---

## What is FoveaEnv?

**FoveaEnv** is a fully **OpenEnv-compatible** reinforcement learning benchmark environment that challenges agents to navigate a grid world under two simultaneous constraints:

1. **Partial Observability** — The agent sees only a **3×3 patch** (≈18% of the 7×7 grid) centered on its current attention window, not its body position. Like a fovea in the human eye, the agent must actively direct its gaze.

2. **Privacy Awareness** — The grid contains **private zones** (`P` cells). Looking at or moving through them incurs a penalty. A well-trained agent learns to navigate efficiently *without* violating privacy.

This dual challenge is directly motivated by the constraints of **on-device AI assistants** (e.g., Meta's Ray-Ban Surfer) that must operate with limited compute, limited sensor access, and strict privacy requirements.

---

## Key Features

| Feature | Description |
|---|---|
| 🏗️ **Custom RL Environment** | Purpose-built navigation benchmark with privacy constraints |
| 👁️ **Partial Observability** | Agent sees only a 3×3 attention window (~18% of the grid) |
| 🔒 **Privacy Zones** | Penalty for looking at or entering private cells |
| 🎯 **Three Difficulty Levels** | `easy`, `medium`, `hard` — progressively harder maps |
| 🤖 **PPO Training** | Stable-Baselines3 PPO training script included |
| 🌐 **OpenEnv API** | Full `/reset`, `/step`, `/state` endpoints + `openenv.yaml` |
| 📊 **Dual Scoring** | Navigation score + Privacy efficiency score → final score |
| 🐳 **Docker Ready** | One-command deployment via Docker |
| 🤗 **HF Spaces Ready** | Deploy instantly to Hugging Face Spaces |
| 🧪 **Test Suite** | 8-test validation suite included |
| 🔌 **HTTP Client** | Typed Python client (`client.py`) for easy integration |
| 🤖 **LLM Agent** | LLM-powered inference agent via OpenAI-compatible API |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                      FoveaEnv Stack                      │
├─────────────────────────────────────────────────────────┤
│  app.py          ← HF Spaces / Docker entry point        │
│  server/app.py   ← FastAPI server (REST API)             │
│  env.py          ← Core environment logic                │
│  models.py       ← Pydantic data models                  │
│  tasks.py        ← Map definitions (easy/medium/hard)    │
│  grader.py       ← Scoring logic (nav + privacy)         │
│  rl_env.py       ← Gymnasium wrapper for SB3 training    │
│  train.py        ← PPO training script                   │
│  inference.py    ← LLM-powered agent                     │
│  client.py       ← Typed HTTP client                     │
│  baselines/      ← Random + grading baseline agents      │
└─────────────────────────────────────────────────────────┘
```

**Request flow:**
```
Agent / Client
    │
    ▼  HTTP POST /reset  →  POST /step  →  GET /state
server/app.py  (FastAPI)
    │
    ▼
env.py  (FoveaEnv)  ←→  tasks.py  (maps)
    │
    ▼
grader.py  (scoring)  →  final_score ∈ (0.0001, 0.9999)
```

---

## Project Structure

```
FoveaEnv/
├── app.py                    # HF Spaces / Docker entry point
├── server/
│   ├── __init__.py
│   └── app.py                # FastAPI REST server
├── env.py                    # Core FoveaEnv environment
├── models.py                 # Pydantic models (Action, Observation, State)
├── tasks.py                  # Map definitions for easy/medium/hard
├── grader.py                 # Scoring: navigation + privacy efficiency
├── rl_env.py                 # Gymnasium wrapper for RL training
├── train.py                  # PPO training with Stable-Baselines3
├── inference.py              # LLM-powered agent (OpenAI-compatible)
├── client.py                 # Typed HTTP client for FoveaEnv API
├── baselines/
│   ├── random_agent.py       # Random action baseline
│   └── grading_agent.py      # Greedy goal-seeking baseline
├── test_basic.py             # 8-test validation suite
├── openenv.yaml              # OpenEnv specification
├── Dockerfile                # Docker build file
├── requirements.txt          # Python dependencies
├── pyproject.toml            # Package metadata
└── README.md                 # This file
```

---

## Prerequisites

Before running FoveaEnv, ensure you have the following installed:

| Requirement | Version | Notes |
|---|---|---|
| **Python** | ≥ 3.10 | Required for all scripts |
| **pip** | Latest | Package installer |
| **Docker** | ≥ 20.x | For containerized deployment |
| **Git** | Any | For cloning the repository |
| **CUDA** *(optional)* | 11.8+ | For GPU-accelerated PPO training |

> **Note:** PyTorch (`torch==2.1.0`) is a heavy dependency (~2 GB). If you only need the API server and do not plan to train, you can remove `torch` and `stable-baselines3` from `requirements.txt`.

---

## Setup & Installation

### Option A — Local Python Environment (Recommended for Development)

**1. Clone the repository**
```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/FoveaEnv
cd FoveaEnv
```

**2. Create and activate a virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows
```

**3. Install dependencies**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**4. (Optional) Configure environment variables**

Create a `.env` file in the project root for LLM inference:
```env
# Required only for inference.py (LLM agent)
HF_TOKEN=hf_your_huggingface_token_here
MODEL_NAME=google/gemma-2-2b-it
API_BASE_URL=https://router.huggingface.co/v1

# URL of the running FoveaEnv server
ENV_URL=http://localhost:7860
```

**5. Verify installation**
```bash
python test_basic.py
```

Expected output:
```
==================================================
FoveaEnv — Full System Test
==================================================
✅ Test 1 PASSED — reset() works correctly
✅ Test 2 PASSED — state() returns full episode metadata
✅ Test 3 PASSED — step() move works
✅ Test 4 PASSED — hazard penalty works
✅ Test 5 PASSED — goal reached correctly
✅ Test 6 PASSED — timeout works
✅ Test 7 PASSED — all grader scores are clamped to 0.0001..0.9999
✅ Test 8 PASSED — all 3 tasks reset correctly

==================================================
🏆 ALL 8 TESTS PASSED — Ready to build server!
==================================================
```

---

### Option B — Docker

```bash
# Build the image
docker build -t foveaenv .

# Run the container
docker run -p 7860:7860 foveaenv
```

The API will be available at `http://localhost:7860`.

---

### Option C — uv (Fast Package Manager)

If you have [`uv`](https://github.com/astral-sh/uv) installed:
```bash
uv sync
uv run python test_basic.py
uv run python app.py
```

---

## Running the Application

### Start the API Server

```bash
# Method 1: via app.py (recommended)
python app.py

# Method 2: via uvicorn directly
uvicorn server.app:app --host 0.0.0.0 --port 7860 --reload

# Method 3: via the server module
python -m server.app
```

The server starts at **`http://localhost:7860`**.

Interactive API docs are available at:
- **Swagger UI:** `http://localhost:7860/docs`
- **ReDoc:** `http://localhost:7860/redoc`

---

## API Reference

All endpoints accept and return JSON. The server is fully **OpenEnv-compatible**.

---

### `GET /health`

Health check endpoint.

**Response:**
```json
{ "status": "ok" }
```

---

### `GET /`

Root status endpoint.

**Response:**
```json
{ "name": "FoveaEnv", "status": "running" }
```

---

### `POST /reset`

Start a new episode. Resets the environment and returns the initial observation.

**Request body:**
```json
{ "task_id": "easy" }
```

| Field | Type | Values | Default | Description |
|---|---|---|---|---|
| `task_id` | string | `easy`, `medium`, `hard` | `easy` | Difficulty level |

**Response:**
```json
{
  "observation": {
    "patch": [[".", ".", "."], ["S", ".", "."], [".", ".", "."]],
    "agent_pos": [2, 0],
    "look_center": [2, 0],
    "step_count": 0,
    "max_steps": 40,
    "last_event": "start"
  },
  "reward": 0.0,
  "done": false,
  "truncated": false,
  "info": {},
  "final_score": 0.5731,
  "navigation_score": 0.5,
  "privacy_efficiency_score": 0.9999,
  "reached_goal": false
}
```

---

### `POST /step`

Execute one action in the environment.

**Request body:**
```json
{
  "move": "right",
  "look": "stay",
  "inspect": false
}
```

| Field | Type | Values | Description |
|---|---|---|---|
| `move` | string | `up`, `down`, `left`, `right`, `stay` | Move the agent's body |
| `look` | string | `up`, `down`, `left`, `right`, `stay` | Shift the attention window |
| `inspect` | bool | `true`, `false` | Scan nearby cells for hazards |

**Response:**
```json
{
  "observation": {
    "patch": [[".", ".", "."], [".", ".", "."], [".", ".", "."]],
    "agent_pos": [2, 1],
    "look_center": [2, 1],
    "step_count": 1,
    "max_steps": 40,
    "last_event": "moved"
  },
  "reward": -0.01,
  "done": false,
  "truncated": false,
  "info": {},
  "final_score": 0.4982,
  "navigation_score": 0.4975,
  "privacy_efficiency_score": 0.9999,
  "reached_goal": false
}
```

**Possible `last_event` values:**

| Event | Trigger |
|---|---|
| `start` | Episode just reset |
| `moved` | Agent moved to a free cell |
| `looked` | Agent shifted attention window |
| `hazard_hit` | Agent stepped on a hazard (`H`) |
| `hazard_detected` | `inspect=true` found a nearby hazard |
| `privacy_violation` | Attention window overlapped a private zone (`P`) |
| `goal` | Agent reached the goal (`G`) — episode ends |
| `timeout` | `step_count >= max_steps` — episode ends |

---

### `GET /state`

Returns the **full hidden state** of the environment (for judges/evaluators — not available to the agent during training).

**Response:**
```json
{
  "episode_id": "3f2a1b4c-...",
  "full_grid": [
    [".", ".", ".", ".", ".", ".", "."],
    [".", ".", "H", ".", ".", ".", "."],
    ["S", ".", ".", ".", ".", ".", "G"],
    [".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", "."],
    [".", ".", ".", ".", ".", ".", "."]
  ],
  "agent_pos": [2, 1],
  "look_center": [2, 1],
  "step_count": 1,
  "max_steps": 40,
  "episode_reward": -0.01,
  "done": false,
  "privacy_violations": 0
}
```

---

## Environment Details

### Grid Legend

| Symbol | Meaning |
|---|---|
| `.` | Free cell — safe to walk through |
| `S` | Start position (agent begins here) |
| `G` | Goal — reaching this ends the episode with a reward bonus |
| `H` | Hazard — stepping on this incurs a `-0.5` penalty |
| `P` | Private zone — looking at this incurs a `-0.1` penalty |
| `#` | Out-of-bounds (shown in patch when near edge) |

### Difficulty Levels

| Level | Grid Size | Max Steps | Hazards | Private Zones | Notes |
|---|---|---|---|---|---|
| `easy` | 7×7 | 40 | 1 | 0 | Straightforward path to goal |
| `medium` | 7×7 | 30 | 4 | 2 | Hazards and privacy zones present |
| `hard` | 7×7 | 25 | 6 | 3 | Direct path blocked — must route around hazards |

### Observation Space

The agent receives a **3×3 patch** centered on its `look_center` (not its body position). This means:
- The agent can look ahead before moving.
- The agent cannot see the full grid — it must explore.
- Out-of-bounds cells appear as `#`.

### Action Space

Each step, the agent sends **three simultaneous sub-actions**:

| Sub-action | Options | Effect |
|---|---|---|
| `move` | `up/down/left/right/stay` | Moves the agent's body |
| `look` | `up/down/left/right/stay` | Shifts the 3×3 attention window |
| `inspect` | `true/false` | Scans 3×3 around agent for hazards |

### Reward Structure

| Event | Reward |
|---|---|
| Each step taken | `-0.01` |
| Shifting attention (`look ≠ stay`) | `-0.03` additional |
| Privacy violation (patch overlaps `P`) | `-0.10` |
| Hazard hit (agent steps on `H`) | `-0.50` |
| Hazard detected via `inspect` | `+0.20` |
| Moving closer to goal | `+0.05` |
| Reaching goal (`G`) | `+1.00` + episode ends |
| Timeout (step limit reached) | `-0.30` |

---

## Scoring System

FoveaEnv uses a **dual-component scoring system** that always returns a value strictly in the open interval **(0.0001, 0.9999)** — never exactly 0 or 1.

### Components

**Navigation Score** — How well the agent navigated:
```
navigation_score = sigmoid(episode_reward)
                 = 1 / (1 + exp(-episode_reward))
```
Clamped to `(0.0001, 0.9999)`.

**Privacy Efficiency Score** — How well the agent respected privacy:
```
violation_rate = privacy_violations / total_steps
privacy_score  = exp(-violation_rate)
```
Clamped to `(0.0001, 0.9999)`.

**Final Score** — Weighted blend:
```
final_score = clamp(0.6 × navigation_score + 0.4 × privacy_score, 0.0001, 0.9999)
```

### Score Interpretation

| Final Score | Interpretation |
|---|---|
| `> 0.85` | Excellent — agent navigates efficiently with minimal privacy violations |
| `0.65 – 0.85` | Good — agent reaches goal but may have some violations |
| `0.45 – 0.65` | Average — agent struggles or violates privacy frequently |
| `< 0.45` | Poor — agent fails to reach goal or causes many violations |

---

## Training an RL Agent

FoveaEnv includes a **PPO training script** using [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).

### Run Training

```bash
python train.py
```

This trains a PPO agent on the `medium` difficulty for **500,000 timesteps** using 4 parallel environments.

**Training configuration:**

| Parameter | Value |
|---|---|
| Algorithm | PPO (Proximal Policy Optimization) |
| Policy | MlpPolicy (14-dim observation → actions) |
| Environments | 4 parallel (vectorized) |
| Learning rate | 3e-4 |
| Steps per update | 2048 |
| Batch size | 128 |
| Epochs per update | 10 |
| Discount factor (γ) | 0.99 |
| GAE lambda | 0.95 |
| Clip range | 0.2 |
| Entropy coefficient | 0.01 |
| Total timesteps | 500,000 |

**Output:**
- Trained model saved to `models/forvea_ppo.zip`
- TensorBoard logs saved to `./logs/`

### Monitor Training with TensorBoard

```bash
tensorboard --logdir ./logs
```

Then open `http://localhost:6006` in your browser.

### Observation Encoding

The Gymnasium wrapper (`rl_env.py`) encodes the observation as a **14-dimensional integer vector**:

```
[patch_0_0, patch_0_1, ..., patch_2_2,   # 9 values: 3×3 patch (encoded 0-5)
 agent_row, agent_col,                    # 2 values: agent position
 look_row, look_col,                      # 2 values: attention center
 step_count]                              # 1 value: current step
```

Cell encoding:
| Symbol | Integer |
|---|---|
| `#` (wall) | 0 |
| `.` (free) | 1 |
| `H` (hazard) | 2 |
| `P` (private) | 3 |
| `S` (start) | 4 |
| `G` (goal) | 5 |

### Action Space for RL

The RL action space is **Discrete(50)** — all combinations of:
- 5 move directions × 5 look directions × 2 inspect values = 50 actions

---

## Running Baseline Agents

Two baseline agents are included in the `baselines/` directory.

### Random Agent

Takes uniformly random actions each step:

```bash
# Start the server first
python app.py &

# Run the random agent
python baselines/random_agent.py
```

Expected performance:
- `easy`: ~50% goal success rate
- `medium`: ~20% goal success rate
- `hard`: <5% goal success rate

### Grading Agent (Greedy)

Uses the full state (`GET /state`) to compute the optimal direction to the goal each step:

```bash
python baselines/grading_agent.py
```

This agent cheats by reading the full hidden state — it serves as an **upper-bound baseline** for navigation score (but ignores privacy, so privacy score may be low).

### Sample Output

```
{"type": "[START]", "task": "easy", "episode": 1, "max_steps": 40, "start_pos": [2, 0]}
{"type": "[STEP]", "task": "easy", "step": 1, "action": {"move": "right", ...}, "reward": -0.01, ...}
...
{"type": "[END]", "task": "easy", "episode": 1, "total_reward": 0.84, "final_score": 0.7231, "reached_goal": true}

📊 GRADING AGENT SUMMARY
Task       Final Score  Reached Goal
----------------------------------------
easy       0.7231       True
medium     0.6814       True
hard       0.5102       False
```

---

## LLM Inference Agent

`inference.py` runs an **LLM-powered agent** that uses an OpenAI-compatible API (e.g., Hugging Face Inference Router, Ollama, OpenAI) to decide actions.

### Setup

1. Set environment variables in `.env`:
```env
HF_TOKEN=hf_your_token_here
MODEL_NAME=google/gemma-2-2b-it
API_BASE_URL=https://router.huggingface.co/v1
ENV_URL=http://localhost:7860
```

2. Start the FoveaEnv server:
```bash
python app.py &
```

3. Run the LLM agent:
```bash
python inference.py
```

### How It Works

The LLM receives a **system prompt** explaining the environment and a **user message** containing:
- The current 3×3 patch (JSON array)
- The agent's current position
- The current attention center
- The current step count

The LLM responds with a JSON action:
```json
{"move": "right", "look": "right", "inspect": false}
```

The agent validates the response, falls back to `stay` on invalid JSON, and loops until the episode ends.

### Supported LLM Backends

| Backend | `API_BASE_URL` | Notes |
|---|---|---|
| Hugging Face Router | `https://router.huggingface.co/v1` | Requires `HF_TOKEN` |
| OpenAI | `https://api.openai.com/v1` | Requires `OPENAI_API_KEY` |
| Ollama (local) | `http://localhost:11434/v1` | No token needed |
| Any OpenAI-compatible | Custom URL | Set `MODEL_NAME` accordingly |

---

## Docker Deployment

### Build and Run

```bash
# Build
docker build -t foveaenv:latest .

# Run
docker run -d \
  --name foveaenv \
  -p 7860:7860 \
  -e HF_TOKEN=hf_your_token \
  foveaenv:latest

# Check logs
docker logs -f foveaenv

# Stop
docker stop foveaenv
```

### Docker Compose (optional)

```yaml
version: "3.9"
services:
  foveaenv:
    build: .
    ports:
      - "7860:7860"
    environment:
      - HF_TOKEN=${HF_TOKEN}
      - MODEL_NAME=google/gemma-2-2b-it
    restart: unless-stopped
```

```bash
docker compose up -d
```

---

## Hugging Face Spaces Deployment

FoveaEnv is pre-configured for **Hugging Face Spaces** with the Docker SDK.

### Steps

1. **Create a new Space** at [huggingface.co/new-space](https://huggingface.co/new-space)
   - SDK: **Docker**
   - Visibility: Public or Private

2. **Push the repository:**
```bash
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/FoveaEnv
git push space main
```

3. **Set Secrets** (for LLM inference):
   - Go to Space Settings → Repository Secrets
   - Add `HF_TOKEN` with your Hugging Face token

4. The Space will build automatically and expose the API at:
   ```
   https://YOUR_USERNAME-foveaenv.hf.space
   ```

5. **Use the deployed API:**
```python
from client import FoveaEnvClient

client = FoveaEnvClient("https://YOUR_USERNAME-foveaenv.hf.space")
result = client.reset("medium")
print(result.observation)
```

---

## Testing

### Run the Full Test Suite

```bash
python test_basic.py
```

The suite covers 8 test cases:

| Test | What It Checks |
|---|---|
| 1 | `reset()` returns correct initial observation |
| 2 | `state()` returns full episode metadata |
| 3 | `step()` move updates agent position correctly |
| 4 | Hazard penalty is applied correctly |
| 5 | Goal detection ends the episode with correct reward |
| 6 | Timeout terminates the episode at `max_steps` |
| 7 | Grader scores are always strictly in `(0.0001, 0.9999)` |
| 8 | All 3 task difficulties reset correctly with unique episode IDs |

### Test the API Endpoints Manually

```bash
# Start server
python app.py &

# Health check
curl http://localhost:7860/health

# Reset (easy)
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "easy"}'

# Step
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"move": "right", "look": "stay", "inspect": false}'

# Get full state
curl http://localhost:7860/state
```

### Use the Python Client

```python
from client import FoveaEnvClient

with FoveaEnvClient("http://localhost:7860") as client:
    # Check server is up
    assert client.ping(), "Server not reachable"

    # Run an episode
    result = client.reset("medium")
    print(f"Start: pos={result.observation.agent_pos}")

    for _ in range(10):
        step = client.step(move="right", look="stay", inspect=False)
        print(f"Step {step.observation.step_count}: reward={step.reward:.4f}, event={step.observation.last_event}")
        if step.done:
            break

    state = client.state()
    print(f"Episode reward: {state.episode_reward}")
```

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PORT` | `7860` | Port the server listens on |
| `HF_TOKEN` | *(none)* | Hugging Face token for LLM inference |
| `MODEL_NAME` | `google/gemma-2-2b-it` | LLM model for inference agent |
| `API_BASE_URL` | `https://router.huggingface.co/v1` | LLM API base URL |
| `ENV_URL` | `http://localhost:7860` | FoveaEnv server URL (for inference.py) |

### Task Configuration

Tasks are defined in `tasks.py`. Each task is a 7×7 grid with:
- `S` — fixed start position at `[2, 0]`
- `G` — goal position at `[2, 6]`
- `H` — hazard cells
- `P` — private zone cells
- `.` — free cells

To add a custom task, add an entry to the `TASKS` dict in `tasks.py`:

```python
TASKS["custom"] = {
    "map": [
        ['.', '.', '.', '.', '.', '.', '.'],
        ['.', 'H', '.', 'P', '.', 'H', '.'],
        ['S', '.', '.', '.', '.', '.', 'G'],
        ['.', '.', 'P', '.', 'H', '.', '.'],
        ['.', '.', '.', '.', '.', '.', '.'],
        ['.', 'H', '.', '.', '.', 'P', '.'],
        ['.', '.', '.', '.', '.', '.', '.'],
    ],
    "max_steps": 35
}
```

Then register it in `server/app.py`:
```python
VALID_TASKS = ["easy", "medium", "hard", "custom"]
```

---

## Troubleshooting

### Server won't start

**Problem:** `ModuleNotFoundError: No module named 'fastapi'`

**Fix:**
```bash
pip install -r requirements.txt
```

---

### `torch` installation fails or is slow

**Problem:** PyTorch is a large dependency and may fail on some systems.

**Fix (CPU-only):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install stable-baselines3
```

Or remove `torch` and `stable-baselines3` from `requirements.txt` if you only need the API server.

---

### LLM agent returns invalid JSON

**Problem:** `⚠️ LLM returned invalid JSON: ...`

**Fix:** This is expected occasionally. The agent automatically falls back to `{"move": "stay", "look": "stay", "inspect": false}`. Try a larger or more instruction-following model.

---

### `Episode is done. Call reset() first.`

**Problem:** You called `/step` after the episode ended.

**Fix:** Call `POST /reset` before calling `/step` again.

---

### Docker container exits immediately

**Problem:** Container starts and stops.

**Fix:** Check logs:
```bash
docker logs foveaenv
```
Usually caused by a missing dependency. Rebuild with:
```bash
docker build --no-cache -t foveaenv .
```

---

### Scores are always 0.5

**Problem:** Grader returns `0.5` for all inputs.

**Cause:** This is the fallback value when inputs are `NaN` or `inf`. Ensure `episode_reward` is a valid finite float.

---

## How It Relates to OpenEnv

FoveaEnv implements the full **OpenEnv** specification:

| OpenEnv Requirement | FoveaEnv Implementation |
|---|---|
| `POST /reset` | ✅ Resets environment, returns observation |
| `POST /step` | ✅ Executes action, returns obs + reward + done |
| `GET /state` | ✅ Returns full hidden state for grading |
| `openenv.yaml` | ✅ Declares tasks, action/observation spaces, scoring |
| Score in `(0, 1)` | ✅ Guaranteed by `_strict_score()` clamp |
| Multiple difficulty levels | ✅ `easy`, `medium`, `hard` |

---

<div align="center">

Built for the **Meta × PyTorch Hackathon** · Powered by 🤗 Hugging Face Spaces

*FoveaEnv — Teaching AI to see only what it needs to.*

</div>
