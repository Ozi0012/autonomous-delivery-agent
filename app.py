"""Streamlit web interface for the Autonomous Delivery Agent project.

Provides a minimalist Mission Controller dashboard connected directly to the
existing ``Warehouse`` environment, ``planner`` engine, and
``AutonomousDeliveryAgent`` without duplicating pathfinding or planning logic.
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional, Set, Tuple

import streamlit as st

from agent import (
    PACKAGE_CARRIED,
    PACKAGE_DELIVERED,
    PACKAGE_WAITING,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_IDLE,
    STATUS_PAUSED,
    STATUS_READY,
    STATUS_RUNNING,
    AutonomousDeliveryAgent,
)
from environment import Position, Warehouse
from levels import (
    CAMPAIGN_LEVELS,
    LevelDefinition,
    generate_random_level,
    get_campaign_level,
    get_next_campaign_level_id,
)
from planner import DeliverAction, DeliveryPlan, MoveAction, PickUpAction
from renderer import build_animation_frames, render_warehouse_game

# Page configuration must be the first Streamlit command.
st.set_page_config(
    page_title="Autonomous Delivery Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 16-bit retro-industrial styling: flat colors, crisp borders, hard pixel shadows,
# zero gradients, and responsive wrapping for desktop, laptop, and narrow screens.
CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 0.9rem;
    padding-bottom: 1.75rem;
    max-width: 1360px;
}
.game-header {
    background: #0f172a;
    border: 2px solid #334155;
    border-radius: 6px;
    box-shadow: 3px 3px 0 #020617;
    padding: 0.65rem 1.05rem;
    margin-bottom: 0.75rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem 1rem;
}
.app-title {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin: 0;
    color: #f8fafc;
}
.app-subtitle {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.78rem;
    color: #94a3b8;
    margin: 0.1rem 0 0 0;
}
.header-tag {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    padding: 0.2rem 0.55rem;
    border: 2px solid #38bdf8;
    border-radius: 4px;
    background: #0c4a6e;
    color: #e0f2fe;
    white-space: nowrap;
}
.hud-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.45rem;
    margin-bottom: 0.65rem;
}
.hud-tile {
    background: #f8fafc;
    border: 2px solid #334155;
    border-radius: 5px;
    box-shadow: 2px 2px 0 #cbd5e1;
    padding: 0.42rem 0.6rem;
    min-width: 0;
}
.hud-tile-active {
    background: #eff6ff;
    border-color: #1d4ed8;
    box-shadow: 2px 2px 0 #93c5fd;
}
.hud-tile-paused {
    background: #fef3c7;
    border-color: #b45309;
    box-shadow: 2px 2px 0 #fcd34d;
}
.hud-tile-complete {
    background: #dcfce7;
    border-color: #15803d;
    box-shadow: 2px 2px 0 #86efac;
}
.hud-label {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.1rem;
}
.hud-value {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.96rem;
    font-weight: 800;
    color: #0f172a;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.event-banner {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.84rem;
    font-weight: 700;
    padding: 0.55rem 0.85rem;
    border-radius: 5px;
    border: 2px solid #334155;
    box-shadow: 2px 2px 0 #020617;
    margin-bottom: 0.9rem;
}
.event-info {
    background: #e0f2fe;
    border-color: #0284c7;
    color: #0c4a6e;
}
.event-pickup {
    background: #fef3c7;
    border-color: #d97706;
    color: #78350f;
}
.event-delivered, .event-success {
    background: #dcfce7;
    border-color: #16a34a;
    color: #14532d;
}
.event-paused, .event-warning {
    background: #fef9c3;
    border-color: #ca8a04;
    color: #713f12;
}
.event-error {
    background: #fee2e2;
    border-color: #dc2626;
    color: #7f1d1d;
}
.completion-panel {
    background: #052e16;
    border: 3px solid #22c55e;
    border-radius: 6px;
    box-shadow: 4px 4px 0 #020617;
    padding: 1rem 1.25rem;
    margin-bottom: 0.85rem;
    color: #f0fdf4;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.completion-title {
    font-size: 1.2rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    color: #86efac;
    margin: 0 0 0.3rem 0;
}
.completion-text {
    font-size: 0.86rem;
    color: #dcfce7;
    margin: 0 0 0.75rem 0;
}
.completion-stats {
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem 1.5rem;
    font-size: 0.88rem;
    font-weight: 700;
    color: #ffffff;
}
.section-label {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #334155;
    border-bottom: 2px solid #cbd5e1;
    padding-bottom: 0.25rem;
    margin-bottom: 0.55rem;
}
.status-pill {
    display: inline-block;
    padding: 0.16rem 0.55rem;
    border-radius: 3px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    border: 2px solid transparent;
}
.pkg-row {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-top: 0.35rem;
    margin-bottom: 0.75rem;
}
.pkg-chip {
    background: #f8fafc;
    border: 2px solid #334155;
    border-radius: 4px;
    box-shadow: 2px 2px 0 #cbd5e1;
    padding: 0.3rem 0.65rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.78rem;
    color: #0f172a;
}
.pkg-chip-carried {
    background: #dbeafe;
    border-color: #1d4ed8;
    color: #1e3a8a;
}
.pkg-chip-delivered {
    background: #dcfce7;
    border-color: #15803d;
    color: #14532d;
}
.info-card {
    background: #f8fafc;
    border: 2px solid #334155;
    border-radius: 5px;
    box-shadow: 3px 3px 0 #cbd5e1;
    padding: 0.85rem 1rem;
    margin-top: 0.45rem;
    font-size: 0.86rem;
    color: #1e293b;
}
.info-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.45rem 0.75rem;
}
.info-key {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    color: #64748b;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.info-val {
    color: #0f172a;
    font-weight: 700;
    font-size: 0.88rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    word-break: break-word;
}
.plan-list {
    max-height: 210px;
    overflow-y: auto;
    border: 2px solid #334155;
    border-radius: 5px;
    padding: 0.45rem 0.65rem;
    background: #0f172a;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.76rem;
    line-height: 1.6;
}
.plan-step-done {
    color: #64748b;
    text-decoration: line-through;
}
.plan-step-current {
    color: #fef3c7;
    font-weight: 700;
    background: #1e3a8a;
    border-radius: 3px;
    padding: 0 4px;
}
.plan-step-pending {
    color: #e2e8f0;
}
/* Crisp pixel-art inspired buttons with clear primary vs secondary hierarchy */
div.stButton > button {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-weight: 700;
    font-size: 0.82rem;
    letter-spacing: 0.02em;
    border-radius: 4px !important;
    border: 2px solid #334155 !important;
    box-shadow: 2px 2px 0 #0f172a !important;
    transition: transform 0.06s ease;
    padding: 0.45rem 0.6rem;
}
div.stButton > button[kind="primary"] {
    background-color: #1d4ed8 !important;
    border-color: #0f172a !important;
    color: #ffffff !important;
}
div.stButton > button[kind="primary"]:hover:not(:disabled) {
    background-color: #1e40af !important;
}
div.stButton > button[kind="secondary"] {
    background-color: #f8fafc !important;
    color: #0f172a !important;
}
div.stButton > button[kind="secondary"]:hover:not(:disabled) {
    background-color: #e2e8f0 !important;
}
div.stButton > button:active:not(:disabled) {
    transform: translate(1px, 1px);
    box-shadow: 1px 1px 0 #0f172a !important;
}
div.stButton > button:disabled {
    opacity: 0.5 !important;
    box-shadow: none !important;
}
@media (max-width: 900px) {
    .block-container {
        padding-top: 0.9rem;
        padding-left: 0.85rem;
        padding-right: 0.85rem;
    }
    .app-title {
        font-size: 1.25rem;
    }
    .hud-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
"""

STATUS_STYLES: Dict[str, Tuple[str, str, str]] = {
    STATUS_IDLE: ("#f1f5f9", "#334155", "#64748b"),
    STATUS_READY: ("#e0f2fe", "#075985", "#0284c7"),
    STATUS_RUNNING: ("#fef3c7", "#92400e", "#d97706"),
    STATUS_PAUSED: ("#fef9c3", "#713f12", "#ca8a04"),
    STATUS_COMPLETED: ("#dcfce7", "#14532d", "#16a34a"),
    STATUS_FAILED: ("#fee2e2", "#7f1d1d", "#dc2626"),
}


# =============================================================================
# Pure HUD & Mission-State Helpers (Python Source of Truth)
# =============================================================================


def get_carrying_package(agent: AutonomousDeliveryAgent) -> Optional[str]:
    """Return the package ID currently carried by the robot, or ``None``."""
    for pkg_id, status in agent.package_statuses.items():
        if status == PACKAGE_CARRIED:
            return pkg_id
    return None


def is_all_deliveries_completed(agent: AutonomousDeliveryAgent) -> bool:
    """Return ``True`` strictly when every warehouse package is DELIVERED."""
    destinations = agent.warehouse.destinations
    if not destinations:
        return False
    statuses = agent.package_statuses
    return all(statuses.get(pkg_id) == PACKAGE_DELIVERED for pkg_id in destinations)


def get_active_package_label(
    agent: AutonomousDeliveryAgent,
    selected_package: str,
) -> str:
    """Return the package ID most relevant to the current mission state."""
    carrying = get_carrying_package(agent)
    if carrying is not None:
        return carrying
    if agent.current_plan is not None and agent.has_remaining_actions:
        return agent.current_plan.package_id
    if is_all_deliveries_completed(agent):
        return "ALL DONE"
    return selected_package


def build_hud_state(
    agent: AutonomousDeliveryAgent,
    selected_package: str,
) -> Dict[str, Any]:
    """Build a read-only snapshot dictionary for the game-style HUD."""
    total_deliveries = len(agent.warehouse.destinations)
    completed_count = len(agent.completed_deliveries)
    carrying_pkg = get_carrying_package(agent)
    robot_r, robot_c = agent.robot_position
    all_completed = is_all_deliveries_completed(agent)

    return {
        "mission_status": agent.mission_status,
        "completed_count": completed_count,
        "total_count": total_deliveries,
        "deliveries_display": f"{completed_count} / {total_deliveries}",
        "total_steps": agent.total_movement_steps,
        "robot_position": f"({robot_r}, {robot_c})",
        "current_package": get_active_package_label(agent, selected_package),
        "carrying_package": carrying_pkg,
        "is_carrying": carrying_pkg is not None,
        "remaining_actions": len(agent.remaining_actions),
        "all_completed": all_completed,
    }


# =============================================================================
# Session State Management & Callbacks
# =============================================================================


def build_level_meta(
    level: LevelDefinition,
    completed_levels: Set[str],
) -> Dict[str, Any]:
    """Build the ``level_meta`` payload expected by ``render_warehouse_game()``."""
    level_number: Optional[int] = None
    if level.mode == "campaign" and level.level_id.startswith("level_"):
        suffix = level.level_id.split("_")[-1]
        if suffix.isdigit():
            level_number = int(suffix)

    next_level_id = (
        get_next_campaign_level_id(level.level_id)
        if level.mode == "campaign"
        else None
    )

    return {
        "level_id": level.level_id,
        "name": level.name,
        "number": level_number,
        "mode": level.mode,
        "difficulty": level.difficulty,
        "package_count": level.package_count,
        "seed": level.seed,
        "next_level_id": next_level_id,
        "completed_levels": sorted(completed_levels),
    }


def record_level_completion() -> None:
    """Mark the current campaign level cleared when every package is delivered."""
    agent: AutonomousDeliveryAgent = st.session_state["agent"]
    current_level: LevelDefinition = st.session_state["current_level"]
    if current_level.mode == "campaign" and is_all_deliveries_completed(agent):
        completed: Set[str] = st.session_state["completed_levels"]
        completed.add(current_level.level_id)


def load_level(
    level: LevelDefinition,
    *,
    feedback_message: Optional[str] = None,
) -> None:
    """Load ``level`` with a fresh ``Warehouse`` and ``AutonomousDeliveryAgent``."""
    warehouse = level.create_warehouse()
    agent = AutonomousDeliveryAgent(warehouse)
    package_ids = list(warehouse.destinations.keys())

    st.session_state["current_level"] = level
    st.session_state["agent"] = agent
    st.session_state["selected_package"] = package_ids[0] if package_ids else "P1"
    st.session_state["robot_facing"] = "DOWN"
    st.session_state["pending_animation"] = None
    st.session_state["feedback"] = (
        ("info", feedback_message) if feedback_message is not None else None
    )
    for key in [k for k in st.session_state.keys() if k.startswith("package_selector_")]:
        del st.session_state[key]


def init_session_state() -> None:
    """Create the persistent level, agent, and UI state once per browser session."""
    if "completed_levels" not in st.session_state:
        st.session_state["completed_levels"] = set()
    if "current_level" not in st.session_state:
        st.session_state["current_level"] = CAMPAIGN_LEVELS[0]
    if "agent" not in st.session_state:
        level: LevelDefinition = st.session_state["current_level"]
        st.session_state["agent"] = AutonomousDeliveryAgent(level.create_warehouse())
    if "selected_package" not in st.session_state:
        package_ids = list(st.session_state["agent"].warehouse.destinations.keys())
        st.session_state["selected_package"] = package_ids[0] if package_ids else "P1"
    if "feedback" not in st.session_state:
        st.session_state["feedback"] = None
    if "robot_facing" not in st.session_state:
        st.session_state["robot_facing"] = "DOWN"
    if "animation_token" not in st.session_state:
        st.session_state["animation_token"] = 0
    if "pending_animation" not in st.session_state:
        st.session_state["pending_animation"] = None
    if "last_render_payload" not in st.session_state:
        st.session_state["last_render_payload"] = None
    if "last_command_seq" not in st.session_state:
        st.session_state["last_command_seq"] = None


def queue_animation(mode: str, frames: List[dict], step_duration_ms: int) -> None:
    """Queue a one-shot Canvas animation consumed strictly by the next render."""
    st.session_state["animation_token"] += 1
    st.session_state["pending_animation"] = {
        "mode": mode,
        "frames": frames,
        "step_duration_ms": step_duration_ms,
        "token": st.session_state["animation_token"],
    }


def set_feedback(level: str, message: str) -> None:
    """Store a one-line status banner message to display on the current rerun."""
    st.session_state["feedback"] = (level, message)


def handle_generate_plan() -> None:
    """Plan a mission for the selected package using the persistent agent."""
    agent: AutonomousDeliveryAgent = st.session_state["agent"]
    package_id: str = st.session_state["selected_package"]
    st.session_state["pending_animation"] = None
    plan = agent.plan_mission(package_id)

    if plan.success:
        set_feedback(
            "info",
            f"MISSION READY [{package_id}] — {plan.total_moves} movement step(s) planned "
            f"({plan.total_actions} total actions). Press Execute Next Step or Run Automatically.",
        )
    else:
        set_feedback("error", plan.message or f"Could not plan delivery for {package_id}.")


def handle_next_step() -> None:
    """Execute exactly one pending action from the agent's stored plan."""
    agent: AutonomousDeliveryAgent = st.session_state["agent"]
    prev_facing: str = st.session_state.get("robot_facing", "DOWN")
    was_first_action = agent.action_index == 0
    action = agent.execute_next_action()

    if action is None:
        st.session_state["pending_animation"] = None
        if agent.mission_status == STATUS_COMPLETED:
            set_feedback("success", "Mission is already completed.")
        elif agent.last_error:
            set_feedback("error", agent.last_error)
        else:
            set_feedback("warning", "Generate a plan before executing actions.")
        return

    frames = build_animation_frames([action], agent, initial_facing=prev_facing)
    if frames:
        st.session_state["robot_facing"] = frames[-1]["facing"]
        queue_animation("step", frames, step_duration_ms=220)

    if isinstance(action, PickUpAction):
        set_feedback(
            "pickup",
            f"PICKED UP {action.package_id} at {action.location} — Robot is now carrying {action.package_id}.",
        )
    elif isinstance(action, DeliverAction):
        record_level_completion()
        if is_all_deliveries_completed(agent):
            set_feedback(
                "success",
                f"ALL DELIVERIES COMPLETED! Delivered {action.package_id} in "
                f"{agent.total_movement_steps} total movement steps.",
            )
        else:
            set_feedback(
                "delivered",
                f"DELIVERED {action.package_id} at {action.destination}! "
                "Select the next package to continue.",
            )
    elif was_first_action:
        pkg_id = agent.current_plan.package_id if agent.current_plan else "package"
        set_feedback("info", f"MISSION STARTED [{pkg_id}] — Executed: {action.describe()}")
    else:
        set_feedback("info", f"STEP EXECUTED — {action.describe()}")


def handle_run_all() -> None:
    """Execute all remaining actions in the current plan using single-step execution."""
    agent: AutonomousDeliveryAgent = st.session_state["agent"]
    prev_facing: str = st.session_state.get("robot_facing", "DOWN")
    executed = agent.execute_all()

    if not executed:
        st.session_state["pending_animation"] = None
        if agent.mission_status == STATUS_COMPLETED:
            set_feedback("success", "Mission is already completed.")
        elif agent.last_error:
            set_feedback("error", agent.last_error)
        else:
            set_feedback("warning", "Generate a plan before running automatically.")
        return

    frames = build_animation_frames(executed, agent, initial_facing=prev_facing)
    if frames:
        st.session_state["robot_facing"] = frames[-1]["facing"]
        queue_animation("sequence", frames, step_duration_ms=150)

    if agent.mission_status == STATUS_COMPLETED:
        record_level_completion()
        pkg_id = agent.current_plan.package_id if agent.current_plan else "package"
        if is_all_deliveries_completed(agent):
            set_feedback(
                "success",
                f"ALL DELIVERIES COMPLETED! Finished {pkg_id} in {len(executed)} action(s) "
                f"({agent.total_movement_steps} total movement steps).",
            )
        else:
            set_feedback(
                "delivered",
                f"DELIVERED {pkg_id} in {len(executed)} action(s)! "
                "Select the next waiting package to continue.",
            )
    elif agent.mission_status == STATUS_FAILED:
        set_feedback("error", agent.last_error or "Execution stopped due to a failure.")


def handle_pause() -> None:
    """Pause an active or ready mission between actions."""
    agent: AutonomousDeliveryAgent = st.session_state["agent"]
    agent.pause()
    if agent.mission_status == STATUS_PAUSED:
        set_feedback(
            "paused",
            "MISSION PAUSED — Use Execute Next Step or Run Automatically to resume.",
        )


def handle_package_change(
    selector_key: str,
    label_to_id: Dict[str, str],
) -> None:
    """Keep selected_package synchronized when the mission dropdown changes."""
    chosen_label = st.session_state.get(selector_key)
    if chosen_label in label_to_id:
        st.session_state["selected_package"] = label_to_id[chosen_label]


def handle_reset() -> None:
    """Restart the current level with a fresh warehouse and autonomous agent."""
    current_level: LevelDefinition = st.session_state["current_level"]
    if current_level.mode == "random" and current_level.seed is not None:
        fresh_level = generate_random_level(seed=current_level.seed)
    else:
        fresh_level = get_campaign_level(current_level.level_id)
    load_level(fresh_level)


def process_game_command(command: Optional[Dict[str, Any]]) -> bool:
    """Handle a single user-initiated command emitted by the in-game Canvas UI.

    Returns ``True`` if a new command was processed (and Python state changed),
    or ``False`` if ``command`` was empty, unsupported, or already processed.
    """
    if not isinstance(command, dict):
        return False

    cmd_seq = command.get("seq")
    if cmd_seq is not None and cmd_seq == st.session_state.get("last_command_seq"):
        return False

    cmd_type = command.get("type")
    if cmd_type not in (
        "deliver_package",
        "step",
        "pause",
        "reset",
        "replay_level",
        "select_level",
        "new_random",
    ):
        return False

    if cmd_seq is not None:
        st.session_state["last_command_seq"] = cmd_seq

    if cmd_type in ("reset", "replay_level"):
        current_level: LevelDefinition = st.session_state["current_level"]
        if current_level.mode == "random" and current_level.seed is not None:
            fresh = generate_random_level(seed=current_level.seed)
            load_level(
                fresh,
                feedback_message=(
                    f"Replaying Random Challenge ({fresh.difficulty}, "
                    f"{fresh.package_count} packages, Seed #{fresh.seed})."
                ),
            )
        else:
            fresh = get_campaign_level(current_level.level_id)
            load_level(fresh, feedback_message=f"Replaying {fresh.name}.")
        return True

    if cmd_type == "select_level":
        level_id = command.get("level_id")
        if not isinstance(level_id, str) or not level_id:
            set_feedback("error", "Invalid level selection.")
            return True
        if level_id == "random":
            random_level = generate_random_level()
            load_level(
                random_level,
                feedback_message=(
                    f"Random Challenge ready: {random_level.difficulty}, "
                    f"{random_level.package_count} packages (Seed #{random_level.seed})."
                ),
            )
            return True
        try:
            target_level = get_campaign_level(level_id)
        except ValueError as exc:
            set_feedback("error", str(exc))
            return True
        load_level(
            target_level,
            feedback_message=(
                f"Loaded {target_level.name} ({target_level.difficulty}, "
                f"{target_level.package_count} packages)."
            ),
        )
        return True

    if cmd_type == "new_random":
        random_level = generate_random_level()
        load_level(
            random_level,
            feedback_message=(
                f"New Random Challenge: {random_level.difficulty}, "
                f"{random_level.package_count} packages (Seed #{random_level.seed})."
            ),
        )
        return True

    agent: AutonomousDeliveryAgent = st.session_state["agent"]

    if cmd_type == "pause":
        handle_pause()
        return True

    if cmd_type == "deliver_package":
        package_id = command.get("package_id")
        if not isinstance(package_id, str) or not package_id:
            set_feedback("error", "Invalid package selection.")
            return True

        st.session_state["selected_package"] = package_id
        st.session_state["pending_animation"] = None

        plan = agent.plan_mission(package_id)
        if not plan.success:
            set_feedback("error", plan.message or f"Could not plan delivery for {package_id}.")
            return True

        handle_run_all()
        return True

    if cmd_type == "step":
        if not agent.has_remaining_actions:
            # Automatically plan the selected (or next waiting) package before stepping.
            target = st.session_state.get("selected_package", "P1")
            if agent.package_statuses.get(target) != PACKAGE_WAITING:
                waiting = [
                    pid
                    for pid, status in agent.package_statuses.items()
                    if status == PACKAGE_WAITING
                ]
                if not waiting:
                    set_feedback("success", "All packages have already been delivered.")
                    return True
                target = waiting[0]
            st.session_state["selected_package"] = target
            plan = agent.plan_mission(target)
            if not plan.success:
                set_feedback("error", plan.message or f"Could not plan delivery for {target}.")
                return True

        handle_next_step()
        return True

    return False


# =============================================================================
# Rendering Helpers
# =============================================================================


def render_status_badge(status: str) -> str:
    """Return an inline HTML pill badge for an agent or package status."""
    bg, fg, border = STATUS_STYLES.get(status, ("#f1f5f9", "#334155", "#cbd5e1"))
    safe_status = html.escape(status)
    return (
        f'<span class="status-pill" style="background:{bg};color:{fg};'
        f'border-color:{border};">{safe_status}</span>'
    )


def get_remaining_route_cells(agent: AutonomousDeliveryAgent) -> Set[Position]:
    """Collect coordinates of upcoming Move actions for subtle route highlighting."""
    route_cells: Set[Position] = set()
    for action in agent.remaining_actions:
        if isinstance(action, MoveAction):
            route_cells.add(action.to_pos)
    return route_cells


def render_warehouse_grid(agent: AutonomousDeliveryAgent) -> str:
    """Build an HTML table showing the live 10x10 warehouse state."""
    warehouse = agent.warehouse
    statuses = agent.package_statuses
    carried_ids = [
        pkg_id for pkg_id, status in statuses.items() if status == PACKAGE_CARRIED
    ]
    route_cells = get_remaining_route_cells(agent)

    # Map coordinates to waiting packages and destinations directly from live state.
    waiting_by_pos: Dict[Position, str] = {
        pos: pkg_id for pkg_id, pos in warehouse.packages.items()
    }
    destination_by_pos: Dict[Position, str] = {
        pos: pkg_id for pkg_id, pos in warehouse.destinations.items()
    }

    parts: List[str] = ['<div class="warehouse-wrap"><table class="warehouse-grid">']

    # Column coordinate header
    parts.append("<tr><th></th>")
    for col in range(warehouse.cols):
        parts.append(f"<th>{col}</th>")
    parts.append("</tr>")

    for row in range(warehouse.rows):
        parts.append(f'<tr><td class="row-label">{row}</td>')
        for col in range(warehouse.cols):
            pos: Position = (row, col)
            dest_pkg = destination_by_pos.get(pos)
            waiting_pkg = waiting_by_pos.get(pos)
            is_delivered_here = (
                dest_pkg is not None and statuses.get(dest_pkg) == PACKAGE_DELIVERED
            )

            if pos in warehouse.obstacles:
                css_class = "cell cell-obstacle"
                label = "#"
                title = f"({row}, {col}) Obstacle"
            elif pos == agent.robot_position:
                if carried_ids:
                    carried_label = html.escape(",".join(carried_ids))
                    css_class = "cell cell-robot-carrying"
                    label = f"R<br><span style='font-size:0.6rem;'>+{carried_label}</span>"
                    title = f"({row}, {col}) Robot carrying {','.join(carried_ids)}"
                else:
                    css_class = "cell cell-robot"
                    label = "R"
                    title = f"({row}, {col}) Robot"
            elif waiting_pkg is not None:
                css_class = "cell cell-package"
                label = html.escape(waiting_pkg)
                title = f"({row}, {col}) Waiting package {waiting_pkg}"
            elif is_delivered_here and dest_pkg is not None:
                css_class = "cell cell-delivered"
                label = f"{html.escape(dest_pkg)}✓"
                title = f"({row}, {col}) {dest_pkg} delivered"
            elif dest_pkg is not None:
                css_class = "cell cell-destination"
                label = f"D{html.escape(dest_pkg.lstrip('P'))}"
                title = f"({row}, {col}) Destination for {dest_pkg}"
            elif pos in route_cells:
                css_class = "cell cell-route"
                label = "•"
                title = f"({row}, {col}) Planned route"
            else:
                css_class = "cell cell-empty"
                label = ""
                title = f"({row}, {col}) Empty floor"

            parts.append(
                f'<td class="{css_class}" title="{html.escape(title)}">{label}</td>'
            )
        parts.append("</tr>")

    parts.append("</table>")

    # Compact legend matching every tile type rendered above.
    legend_items = [
        ("#0f172a", "Robot (R)"),
        ("#1d4ed8", "Robot Carrying (+P)"),
        ("#fef3c7", "Waiting Package (P1/P2)"),
        ("#e0f2fe", "Destination (D1/D2)"),
        ("#dcfce7", "Delivered (P✓)"),
        ("#334155", "Obstacle (#)"),
        ("#eff6ff", "Planned Route (•)"),
    ]
    parts.append('<div class="legend-row">')
    for color, text in legend_items:
        parts.append(
            f'<span class="legend-item">'
            f'<span class="legend-swatch" style="background:{color};"></span>'
            f"{html.escape(text)}</span>"
        )
    parts.append("</div></div>")

    return "".join(parts)


def get_display_pickup_location(
    agent: AutonomousDeliveryAgent,
    package_id: str,
) -> Optional[Position]:
    """Return the package's pickup coordinate for display in the planning panel."""
    plan = agent.current_plan
    if plan is not None and plan.package_id == package_id and plan.pickup_path:
        return plan.pickup_path[-1]

    if agent.package_statuses.get(package_id) == PACKAGE_WAITING:
        return agent.state.package_positions.get(package_id)

    return None


def render_planned_actions_html(
    plan: DeliveryPlan,
    current_index: int,
) -> str:
    """Render the numbered list of planned actions with live step highlighting."""
    rows: List[str] = ['<div class="plan-list">']
    for idx, action in enumerate(plan.actions):
        text = html.escape(f"{idx + 1:2d}. {action.describe()}")
        if idx < current_index:
            rows.append(f'<div class="plan-step-done">{text}</div>')
        elif idx == current_index:
            rows.append(f'<div class="plan-step-current">→ {text}</div>')
        else:
            rows.append(f'<div class="plan-step-pending">{text}</div>')
    rows.append("</div>")
    return "".join(rows)


def render_route_text(path: List[Position]) -> str:
    """Format a coordinate path concisely for display."""
    return " → ".join(f"({r},{c})" for r, c in path)


# =============================================================================
# Main Page Layout
# =============================================================================


def main() -> None:
    """Render the Autonomous Delivery Agent fullscreen 4:3 game interface."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    agent: AutonomousDeliveryAgent = st.session_state["agent"]
    warehouse: Warehouse = agent.warehouse
    current_level: LevelDefinition = st.session_state["current_level"]
    completed_levels: Set[str] = st.session_state["completed_levels"]
    package_ids: List[str] = list(warehouse.destinations.keys())

    selected_pkg: str = st.session_state["selected_package"]
    hud = build_hud_state(agent, selected_pkg)
    can_pause = (
        agent.mission_status in (STATUS_READY, STATUS_RUNNING)
        and agent.has_remaining_actions
    )
    level_meta = build_level_meta(current_level, completed_levels)

    feedback = st.session_state.get("feedback")
    feedback_text = (
        feedback[1]
        if feedback is not None
        else "Click any waiting package on the map or side rail to deliver."
    )

    # Consume pending animation once so unrelated reruns do not replay movements.
    pending_anim = st.session_state.get("pending_animation")
    st.session_state["pending_animation"] = None

    # Primary fullscreen-style 4:3 interactive game viewport (no separate dashboard column).
    render_payload, game_command = render_warehouse_game(
        agent,
        facing=st.session_state.get("robot_facing", "DOWN"),
        animation=pending_anim,
        feedback_text=feedback_text,
        all_completed=hud["all_completed"],
        deliveries_display=hud["deliveries_display"],
        can_pause=can_pause,
        level_meta=level_meta,
    )
    st.session_state["last_render_payload"] = render_payload

    # Process any genuinely new click command emitted from inside the game UI.
    if process_game_command(game_command):
        st.rerun()

    # Secondary educational & technical AI information tucked into collapsed sections.
    st.markdown("")
    plan = agent.current_plan
    display_pkg = plan.package_id if plan is not None else selected_pkg
    pickup_loc = get_display_pickup_location(agent, display_pkg)
    dest_loc = warehouse.destinations.get(display_pkg)
    pickup_str = f"({pickup_loc[0]}, {pickup_loc[1]})" if pickup_loc else "Picked up / Delivered"
    dest_str = f"({dest_loc[0]}, {dest_loc[1]})" if dest_loc else "—"
    planned_moves = str(plan.total_moves) if plan and plan.success else "—"
    planned_total = str(plan.total_actions) if plan and plan.success else "—"
    current_action_str = (
        agent.current_action.describe() if agent.current_action else "None"
    )

    with st.expander("AI Details, Action Plan & Execution History", expanded=False):
        t_info, t_plan, t_hist, t_how = st.tabs(
            ["Package & Planning Info", "Action Plan & Route", "Execution History", "How AI Works"]
        )

        with t_info:
            chip_parts = ['<div class="pkg-row">']
            for pkg_id in package_ids:
                pkg_status = agent.package_statuses.get(pkg_id, "UNKNOWN")
                dest = warehouse.destinations[pkg_id]
                chip_cls = "pkg-chip"
                if pkg_status == PACKAGE_CARRIED:
                    chip_cls += " pkg-chip-carried"
                elif pkg_status == PACKAGE_DELIVERED:
                    chip_cls += " pkg-chip-delivered"
                chip_parts.append(
                    f'<div class="{chip_cls}"><strong>{html.escape(pkg_id)}</strong>: '
                    f"{html.escape(pkg_status)} · Dest ({dest[0]}, {dest[1]})</div>"
                )
            chip_parts.append("</div>")
            st.markdown("".join(chip_parts), unsafe_allow_html=True)

            seed_label = f"#{current_level.seed}" if current_level.seed is not None else "Fixed"
            st.markdown(
                f'<div class="info-card">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;">'
                f'<span class="info-key">Mission Status</span>'
                f'{render_status_badge(agent.mission_status)}'
                f"</div>"
                f'<div class="info-grid">'
                f'<div><div class="info-key">Level</div><div class="info-val">{html.escape(current_level.name)}</div></div>'
                f'<div><div class="info-key">Grid / Seed</div><div class="info-val">{warehouse.cols}×{warehouse.rows} · {html.escape(seed_label)}</div></div>'
                f'<div><div class="info-key">Selected Package</div><div class="info-val">{html.escape(display_pkg)}</div></div>'
                f'<div><div class="info-key">Remaining Actions</div><div class="info-val">{len(agent.remaining_actions)}</div></div>'
                f'<div><div class="info-key">Pickup Location</div><div class="info-val">{html.escape(pickup_str)}</div></div>'
                f'<div><div class="info-key">Destination</div><div class="info-val">{html.escape(dest_str)}</div></div>'
                f'<div><div class="info-key">Planned Moves</div><div class="info-val">{planned_moves}</div></div>'
                f'<div><div class="info-key">Total Planned Actions</div><div class="info-val">{planned_total}</div></div>'
                f"</div>"
                f'<div style="margin-top:0.65rem;padding-top:0.55rem;border-top:1px solid #e2e8f0;">'
                f'<div class="info-key">Current Action</div>'
                f'<div class="info-val" style="font-size:0.84rem;">{html.escape(current_action_str)}</div>'
                f"</div></div>",
                unsafe_allow_html=True,
            )

        with t_plan:
            if plan is not None and plan.success:
                st.caption("Robot → Pickup (BFS)")
                st.code(render_route_text(plan.pickup_path), language=None)
                st.caption("Pickup → Destination (BFS)")
                st.code(render_route_text(plan.delivery_path), language=None)
                st.markdown(
                    render_planned_actions_html(plan, agent.action_index),
                    unsafe_allow_html=True,
                )
            else:
                st.caption("No active plan yet. Click any waiting package inside the game to generate and run a plan.")

        with t_hist:
            if agent.execution_history:
                history_rows = [
                    {
                        "Step": record.step,
                        "Action": record.action_name,
                        "Details": record.description,
                        "Robot Position": (
                            f"({record.robot_position_before[0]}, {record.robot_position_before[1]})"
                            f" → ({record.robot_position_after[0]}, {record.robot_position_after[1]})"
                        ),
                        "Packages": ", ".join(
                            f"{pkg}: {st_label}"
                            for pkg, st_label in record.package_statuses.items()
                        ),
                    }
                    for record in agent.execution_history
                ]
                st.dataframe(history_rows, width="stretch", hide_index=True)
            else:
                st.caption("No actions executed yet. Click any waiting package inside the game to begin.")

        with t_how:
            st.markdown(
                "This simulation combines **BFS pathfinding** with **STRIPS-style "
                "actions** (explicit preconditions and effects). It is not a "
                "general-purpose STRIPS planner.\n\n"
                "1. Find a shortest path to the package using BFS.\n"
                "2. Pick up the package when the pickup preconditions are satisfied.\n"
                "3. Find a shortest path to the destination using BFS.\n"
                "4. Deliver the package when the delivery preconditions are satisfied."
            )


if __name__ == "__main__":
    main()
