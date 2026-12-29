"""Automated verification for app.py Stage 6.3 (Campaign + Random Challenge)."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from streamlit.testing.v1 import AppTest

from agent import AutonomousDeliveryAgent
from app import (
    build_hud_state,
    build_level_meta,
    get_active_package_label,
    get_carrying_package,
    init_session_state,
    is_all_deliveries_completed,
    process_game_command,
)
from levels import (
    CAMPAIGN_LEVELS,
    DIFFICULTIES,
    LEVEL_COLS,
    LEVEL_ROWS,
    PACKAGE_COUNTS,
    generate_random_level,
)
from planner import PickUpAction
from renderer import _GAME_V2_CSS, _GAME_V2_HTML, _GAME_V2_JS, render_warehouse_game


def test_hud_helpers() -> None:
    """Direct unit tests for Python-side HUD and mission-state helpers."""
    level = CAMPAIGN_LEVELS[0]
    agent = AutonomousDeliveryAgent(level.create_warehouse())

    assert get_carrying_package(agent) is None
    assert is_all_deliveries_completed(agent) is False
    assert get_active_package_label(agent, "P1") == "P1"
    hud = build_hud_state(agent, "P1")
    assert hud["mission_status"] == "IDLE"
    assert hud["deliveries_display"] == "0 / 2"
    assert hud["total_steps"] == 0
    assert hud["robot_position"] == "(0, 0)"
    assert hud["is_carrying"] is False
    assert hud["all_completed"] is False

    # Carrying P1
    agent.plan_mission("P1")
    while not isinstance(agent.current_action, PickUpAction):
        agent.execute_next_action()
    agent.execute_next_action()
    assert get_carrying_package(agent) == "P1"
    assert is_all_deliveries_completed(agent) is False
    assert get_active_package_label(agent, "P2") == "P1"

    # P1 delivered, P2 still waiting -> NOT all completed!
    agent.execute_all()
    assert is_all_deliveries_completed(agent) is False
    assert build_hud_state(agent, "P2")["deliveries_display"] == "1 / 2"

    # P2 delivered -> ALL completed!
    agent.plan_mission("P2")
    agent.execute_all()
    assert is_all_deliveries_completed(agent) is True
    assert build_hud_state(agent, "P2")["deliveries_display"] == "2 / 2"
    assert build_hud_state(agent, "P2")["current_package"] == "ALL DONE"

    agent.reset()
    assert is_all_deliveries_completed(agent) is False
    assert build_hud_state(agent, "P1")["deliveries_display"] == "0 / 2"


def test_campaign_levels_and_progression() -> None:
    """Load, switch, complete, progress, and replay all 3 campaign levels (12x9)."""
    st.session_state.clear()
    init_session_state()

    # Starts on Level 1 (12x9, 2 packages)
    level = st.session_state["current_level"]
    agent: AutonomousDeliveryAgent = st.session_state["agent"]
    assert level.level_id == "level_1"
    assert agent.warehouse.cols == LEVEL_COLS and agent.warehouse.rows == LEVEL_ROWS
    assert len(agent.warehouse.packages) == 2

    meta = build_level_meta(level, st.session_state["completed_levels"])
    assert meta["next_level_id"] == "level_2"
    assert meta["completed_levels"] == []

    # Empty, unknown, and invalid commands are handled safely
    assert process_game_command(None) is False
    assert process_game_command({"type": "unknown", "seq": "u1"}) is False
    assert process_game_command({"type": "select_level", "level_id": "invalid_lvl", "seq": "badlvl"}) is True
    assert st.session_state["current_level"].level_id == "level_1"

    # Step #1 auto-plans P1 and executes exactly ONE action
    assert process_game_command({"type": "step", "seq": "s1"}) is True
    assert agent.action_index == 1
    assert agent.total_movement_steps == 1
    assert st.session_state["pending_animation"]["mode"] == "step"

    # Duplicate/stale command seq MUST NOT re-execute!
    assert process_game_command({"type": "step", "seq": "s1"}) is False
    assert agent.action_index == 1

    # Pause sets PAUSED status
    assert process_game_command({"type": "pause", "seq": "p1"}) is True
    assert agent.mission_status == "PAUSED"

    # Deliver P1 -> NOT completed yet (P2 still waiting)
    assert process_game_command({"type": "deliver_package", "package_id": "P1", "seq": "l1p1"}) is True
    assert agent.package_statuses == {"P1": "DELIVERED", "P2": "WAITING"}
    assert is_all_deliveries_completed(agent) is False
    assert "level_1" not in st.session_state["completed_levels"]

    # Invalid package ID fails gracefully without crashing
    assert process_game_command({"type": "deliver_package", "package_id": "P99", "seq": "badpkg"}) is True
    assert agent.mission_status == "FAILED"
    assert "P99" in st.session_state["feedback"][1]

    # Deliver P2 consecutively -> Level 1 marked completed!
    assert process_game_command({"type": "deliver_package", "package_id": "P2", "seq": "l1p2"}) is True
    assert is_all_deliveries_completed(agent) is True
    assert "level_1" in st.session_state["completed_levels"]
    assert "ALL DELIVERIES COMPLETED!" in st.session_state["feedback"][1]

    # Progress to Level 2 (12x9, 3 packages) — fresh agent, progress preserved
    assert process_game_command({"type": "select_level", "level_id": "level_2", "seq": "gol2"}) is True
    agent = st.session_state["agent"]
    assert st.session_state["current_level"].level_id == "level_2"
    assert agent.warehouse.cols == 12 and agent.warehouse.rows == 9
    assert len(agent.warehouse.packages) == 3
    assert "level_1" in st.session_state["completed_levels"]

    # Complete Level 2 sequentially (P1, P2, P3)
    for pid in ("P1", "P2", "P3"):
        assert process_game_command({"type": "deliver_package", "package_id": pid, "seq": f"l2{pid}"}) is True
        if pid != "P3":
            assert is_all_deliveries_completed(agent) is False
    assert is_all_deliveries_completed(agent) is True
    assert {"level_1", "level_2"}.issubset(st.session_state["completed_levels"])

    # Replay Level 2 keeps Level 2 active with fresh state
    assert process_game_command({"type": "replay_level", "seq": "rep2"}) is True
    agent = st.session_state["agent"]
    assert st.session_state["current_level"].level_id == "level_2"
    assert agent.mission_status == "IDLE"
    assert agent.completed_deliveries == []
    assert len(agent.warehouse.packages) == 3

    # Switch to Level 3 (12x9, 4 packages), confirm next_level_id is None
    assert process_game_command({"type": "select_level", "level_id": "level_3", "seq": "gol3"}) is True
    agent = st.session_state["agent"]
    lvl3 = st.session_state["current_level"]
    assert lvl3.level_id == "level_3"
    assert agent.warehouse.cols == 12 and agent.warehouse.rows == 9
    assert len(agent.warehouse.packages) == 4
    meta3 = build_level_meta(lvl3, st.session_state["completed_levels"])
    assert meta3["next_level_id"] is None

    # Complete Level 3 sequentially (P1..P4)
    for pid in ("P1", "P2", "P3", "P4"):
        assert process_game_command({"type": "deliver_package", "package_id": pid, "seq": f"l3{pid}"}) is True
        if pid != "P4":
            assert is_all_deliveries_completed(agent) is False
    assert is_all_deliveries_completed(agent) is True
    assert st.session_state["completed_levels"] == {"level_1", "level_2", "level_3"}

    # Reset on Level 3 restarts Level 3 (does NOT silently switch to Level 1)
    assert process_game_command({"type": "reset", "seq": "rst3"}) is True
    assert st.session_state["current_level"].level_id == "level_3"
    assert st.session_state["agent"].mission_status == "IDLE"
    assert len(st.session_state["agent"].warehouse.packages) == 4


def test_random_challenge_and_replay_seed() -> None:
    """Random Challenge generates valid 12x9 layouts and Replay Seed reproduces them."""
    st.session_state.clear()
    init_session_state()

    # Generate a new random challenge via command bridge
    assert process_game_command({"type": "new_random", "seq": "rnd1"}) is True
    rnd_level = st.session_state["current_level"]
    rnd_agent: AutonomousDeliveryAgent = st.session_state["agent"]
    assert rnd_level.mode == "random"
    assert rnd_level.difficulty in DIFFICULTIES
    assert rnd_level.package_count in PACKAGE_COUNTS
    assert isinstance(rnd_level.seed, int)
    assert rnd_agent.warehouse.cols == 12 and rnd_agent.warehouse.rows == 9

    orig_seed = rnd_level.seed
    orig_packages = dict(rnd_level.packages)
    orig_destinations = dict(rnd_level.destinations)
    orig_obstacles = set(rnd_level.obstacles)

    # Deliver all packages in the random challenge
    for pid in list(rnd_level.packages.keys()):
        assert process_game_command({"type": "deliver_package", "package_id": pid, "seq": f"r1{pid}"}) is True
    assert is_all_deliveries_completed(rnd_agent) is True
    # Random challenge should not pollute campaign completed_levels
    assert "random" not in st.session_state["completed_levels"]

    # Replay Seed recreates the EXACT SAME layout with a fresh agent
    assert process_game_command({"type": "replay_level", "seq": "reprnd"}) is True
    replayed = st.session_state["current_level"]
    assert replayed.mode == "random"
    assert replayed.seed == orig_seed
    assert replayed.packages == orig_packages
    assert replayed.destinations == orig_destinations
    assert set(replayed.obstacles) == orig_obstacles
    assert st.session_state["agent"].mission_status == "IDLE"

    # Reset on Random Challenge also stays on the same random seed
    assert process_game_command({"type": "reset", "seq": "rstrnd"}) is True
    assert st.session_state["current_level"].seed == orig_seed
    assert st.session_state["current_level"].packages == orig_packages

    # Explicit deterministic check that same seed == identical definition
    assert generate_random_level(seed=orig_seed) == replayed

    # New Challenge generates a fresh valid random level
    assert process_game_command({"type": "new_random", "seq": "rnd2"}) is True
    new_rnd = st.session_state["current_level"]
    assert new_rnd.mode == "random"
    assert isinstance(new_rnd.seed, int)
    assert new_rnd.difficulty in DIFFICULTIES
    assert new_rnd.package_count in PACKAGE_COUNTS


def test_component_definition_and_apptest() -> None:
    """Verify v2 component markup, 12x9 payload, and clean AppTest load."""
    assert "aspect-ratio: 4 / 3" in _GAME_V2_CSS
    assert "image-rendering: pixelated" in _GAME_V2_CSS
    for hook in ("setTriggerValue", "deliver_package", "select_level", "new_random", "replay_level"):
        assert hook in _GAME_V2_JS, f"Missing JS hook: {hook}"
    assert "ada-levelbar" in _GAME_V2_HTML
    assert "ada-complete" in _GAME_V2_HTML
    assert callable(render_warehouse_game)

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Exception on load: {at.exception}"
    assert len(at.button) == 0, "External Streamlit dashboard buttons should remain removed!"
    assert len(at.selectbox) == 0, "External Streamlit selectbox should remain removed!"

    payload = at.session_state["last_render_payload"]
    assert payload is not None
    assert payload["grid"]["cols"] == 12 and payload["grid"]["rows"] == 9
    assert payload["level"]["level_id"] == "level_1"
    assert payload["level"]["package_count"] == 2
    assert payload["level"]["next_level_id"] == "level_2"
    assert payload["animation"]["mode"] == "idle"
    assert len(at.expander) == 1


def main() -> None:
    test_hud_helpers()
    test_campaign_levels_and_progression()
    test_random_challenge_and_replay_seed()
    test_component_definition_and_apptest()
    print("ALL STAGE 6.3 TESTS PASSED")
    print("  [PASS] HUD helper unit tests (IDLE -> CARRYING -> 1/2 -> 2/2 -> RESET)")
    print("  [PASS] Campaign L1 (2 pkg), L2 (3 pkg), L3 (4 pkg) on 12x9 warehouse")
    print("  [PASS] Level switching, completion gating, progression & replay verified")
    print("  [PASS] Reset restarts current level without silently switching")
    print("  [PASS] Random Challenge generation, Replay Seed reproducibility & New Challenge")
    print("  [PASS] Duplicate/stale command seq deduplication verified")
    print("  [PASS] AppTest loads 12x9 Stage 6.3 game cleanly with zero dashboard controls")


if __name__ == "__main__":
    main()
