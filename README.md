# Autonomous Delivery Agent — AI-Based Warehouse Delivery Simulation

A minimalist, browser-based **16-bit top-down pixel-art warehouse delivery game** built with Python, Streamlit, and an HTML5 Canvas renderer for an Artificial Intelligence Lab project.

Players interact directly inside the game viewport: choose a campaign level or **Random Challenge**, click any waiting package (`P1`–`P4`) on the warehouse map or in-game rail, and watch the autonomous delivery agent dynamically plan and execute the pickup and delivery using **Breadth-First Search (BFS)** and **STRIPS-style actions**.

---

## 1. Project Overview

**Autonomous Delivery Agent** demonstrates classical AI planning and search inside a **12×9 (exact 4:3) grid-based warehouse** with square pixel-art tiles. Python handles all environment modeling, level generation, solvability validation, pathfinding, STRIPS-style action validation, and agent execution. JavaScript handles only rendering, animation playback, and forwarding user clicks back to Python via Streamlit Components v2.

---

## 2. Project Objectives

- Model a discrete 2D grid warehouse with obstacles, pickup locations, destinations, and a mobile robot.
- Compute shortest valid, obstacle-free paths dynamically using **Breadth-First Search (BFS)**.
- Represent robot operations (`Move`, `Pick Up`, `Deliver`) as **STRIPS-style actions** with explicit preconditions and effects.
- Support multiple campaign levels (`2`, `3`, and `4` packages) plus reproducible, BFS-validated **Random Challenges**.
- Present the simulation as an integrated, interactive browser game rather than a separate dashboard.

---

## 3. Features

- **12×9 Pixel-Art Warehouse (Exact 4:3 Grid)**: Square tiles rendered with nearest-neighbor scaling, disabled image smoothing, route overlays, directional walking sprites, carrying states, and pickup/delivery effects.
- **3 Predefined Campaign Levels**:
  - **Level 1 — Training**: Easy, `2` packages (`P1`, `P2`)
  - **Level 2 — Advanced**: Medium, `3` packages (`P1`–`P3`)
  - **Level 3 — Expert**: Hard, `4` packages (`P1`–`P4`)
- **Random Challenge Mode**: Independently randomizes difficulty (`Easy`, `Medium`, `Hard`), package count (`2`, `3`, or `4`), obstacle placement, pickups, and destinations with a reproducible integer **seed** and BFS solvability validation.
- **In-Game Bidirectional Controls (`st.components.v2`)**: Click waiting packages directly on the Canvas or side rail to trigger the Python agent automatically, plus `STEP`, `PAUSE`, `RESET`, level buttons (`L1`, `L2`, `L3`, `RANDOM`), and completion actions (`NEXT LEVEL`, `NEW CHALLENGE`, `REPLAY LEVEL`, `REPLAY SEED`).
- **Consecutive Multi-Package Deliveries**: Deliver all packages in any order without resetting; each subsequent mission plans dynamically from the robot's current position.
- **Collapsible AI Details**: Inspect package/planning info, BFS route coordinates, numbered STRIPS-style action plan, execution history, and an explanation of how the planner works inside a single collapsed expander beneath the game.

---

## 4. Technologies Used

- **Python 3** (standard library for all core AI and level modules: `environment.py`, `planner.py`, `agent.py`, `levels.py`)
- **Streamlit** (`>=1.56.0`) — web application, session state, and `st.components.v2.component` bidirectional bridge
- **Pillow** (`>=10.0.0`) — in-memory sprite optimization and RGBA Base64 encoding
- **HTML5 Canvas & JavaScript** — presentation, hit-testing, and one-shot animation playback only (no AI logic in JS)
- **unittest** / **Streamlit AppTest** — automated testing

---

## 5. AI Concepts Implemented

> **Academic Accuracy Note:** This project is **not** a general-purpose STRIPS/PDDL planner (it does not perform domain-independent forward/backward chaining over arbitrary predicate graphs). Instead, it combines **BFS pathfinding** to find shortest routes with **STRIPS-style actions** (explicit preconditions and effects) to represent and validate executable robot operations.

1. **State-Space Representation**: Discrete grid of 0-indexed `(row, col)` coordinates with `PlanningState` tracking robot position, package positions, and package lifecycle statuses (`waiting`, `carried`, `delivered`).
2. **Breadth-First Search (BFS)**: `bfs_shortest_path()` explores orthogonal neighbors (`UP`, `DOWN`, `LEFT`, `RIGHT`) using a FIFO queue (`collections.deque`) and guarantees shortest obstacle-free paths on an unweighted grid.
3. **STRIPS-Style Actions**: `MoveAction`, `PickUpAction`, and `DeliverAction` declare explicit preconditions and effects and raise `PreconditionError` if preconditions are violated.
4. **Sequential Delivery Planning**: `plan_delivery()` dynamically plans two BFS legs (robot → package, pickup → destination), translates them into `MoveAction`s, inserts `PickUpAction` and `DeliverAction`, and simulates every action against `PlanningState`.
5. **Solvability Validation**: Every Random Challenge is verified via `bfs_shortest_path()` so all pickups and destinations are reachable from `robot_start` before the level is accepted.

---

## 6. System Architecture & File Responsibilities

```text
environment.py  ──►  planner.py  ──►  agent.py  ──►  renderer.py  ──►  app.py
 (Grid Model)      (BFS + Actions)   (Execution)    (v2 Canvas)     (Streamlit)
                          ▲                                              ▲
                          └──────────────── levels.py ───────────────────┘
                                   (Campaign + Random Seeds)
```

| File | Responsibility |
| --- | --- |
| `environment.py` | Reusable `Warehouse` grid model (bounds, obstacles, packages, destinations, valid neighbors, text display). Defaults to 10×10 for backward compatibility with `test_agent.py`. |
| `planner.py` | `bfs_shortest_path()`, `PlanningState`, STRIPS-style actions (`MoveAction`, `PickUpAction`, `DeliverAction`), `DeliveryPlan`, and `plan_delivery()`. |
| `agent.py` | `AutonomousDeliveryAgent` managing mission status (`IDLE`, `PLANNING`, `READY`, `RUNNING`, `PAUSED`, `COMPLETED`, `FAILED`), precondition-checked step/auto execution, history, and `Warehouse` sync. |
| `levels.py` | Predefined 12×9 campaign levels (`Level 1`–`3`), `validate_level_solvability()`, and seeded `generate_random_level()`. |
| `renderer.py` | Cached Base64 sprite loader, dynamic 12×9 JSON payload builder, `P1`–`P4` visual colors, and bidirectional `st.components.v2.component` (`render_warehouse_game()`). |
| `app.py` | Streamlit host connecting session state, campaign progression, Random Challenge/Replay Seed, command deduplication (`last_command_seq`), and the collapsed AI details expander. |
| `requirements.txt` | Runtime dependencies (`streamlit>=1.56.0`, `Pillow>=10.0.0`). |
| `test_agent.py` | 12 unit/integration tests for `AutonomousDeliveryAgent`. |
| `test_levels.py` | 8 tests for campaign levels, solvability, seeded reproducibility, and sequential 2/3/4-package deliveries. |
| `test_renderer.py` | Sprite, aspect-ratio, payload, color, metadata, and v2 component verification. |
| `test_app.py` | Stage 6.3 verification for HUD helpers, campaign progression, Random Challenge/Replay Seed, reset behavior, command deduplication, and `AppTest` load. |
| `assets/sprites/` | Extracted RGBA PNG sprites organized into `robot/`, `tiles/`, `packages/`, and `destinations/`. |

---

## 7. Installation & Running Locally

```bash
git clone https://github.com/Ozi0012/autonomous-delivery-agent.git
cd autonomous-delivery-agent
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

If `streamlit` is not on your `PATH`:

```bash
python -m streamlit run app.py
```

---

## 8. Running the Tests

Run all four test suites from the **project root directory**:

```bash
python test_agent.py
python test_levels.py
python test_renderer.py
python test_app.py
```

> **Note:** `AppTest` does not execute JavaScript inside the component viewport. Visual rendering, Canvas click hit-testing, and animations should be verified in a real browser.

---

## 9. Controls & Gameplay

- **Level Bar (`L1`, `L2`, `L3`, `RANDOM`)**: Switch between predefined campaign levels or generate a fresh Random Challenge.
- **Click any waiting package** (directly on the Canvas or in the side rail): The Python agent plans and executes the full pickup and delivery automatically with animations.
- **`STEP`**: Plans the next waiting package if needed and executes exactly one action.
- **`PAUSE`**: Pauses an active or ready mission between steps.
- **`RESET`**: Restarts the **current** level cleanly (for Random Challenge, replays the exact same seed).
- **Completion Overlay**: Shown only after every package in the current level is delivered, offering `NEXT LEVEL` / `REPLAY LEVEL` (campaign), `RANDOM CHALLENGE` (after Level 3), or `NEW CHALLENGE` / `REPLAY SEED` (Random Challenge).

---

## 10. Project Limitations

- **Single robot only**; multi-agent coordination is not implemented.
- **Static obstacles** per level; dynamic mid-mission obstacle changes are not supported.
- **Unweighted grid** (uniform cost = 1); weighted terrain would require Dijkstra or A*.
- **Single-package planning per click** rather than globally optimal multi-goal ordering.
- **Synchronous `execute_all()` vs. visual replay**: Python updates stats/history immediately while JavaScript plays back the movement animation.
- **Unused source sprites preserved**: `carry_left.png` and `carry_up.png` have orientation quirks in the source sheet; `renderer.py` mirrors `carry_right.png` for left-facing carries and composites `package_carried.png` behind `walk_up_*` frames for upward carries.

---

## 11. Possible Future Improvements

- Add **A\*** or **Dijkstra** search and compare node expansions against BFS.
- Add **multi-goal planning** to compute optimal delivery order across all waiting packages.
- Add **dynamic obstacles** with automatic mid-execution replanning.
- Add a standalone `test_planner.py` covering BFS optimality and STRIPS preconditions directly.

---

## 12. Credits & Artwork Attribution

- **Project Design & Implementation**: Individual Artificial Intelligence Lab project (**Autonomous Delivery Agent**).
- **Warehouse Pixel-Art Spritesheet (`assets/warehouse_spritesheet.png`)**: AI-generated artwork created using **Google Gemini**, then extracted into individual sprites under `assets/sprites/` without modifying the source sheet. No separate third-party asset attribution or open-source license has been verified for this artwork.
