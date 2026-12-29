"""Verification tests for renderer.py (Stage 2)."""

import base64
import io
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from agent import AutonomousDeliveryAgent
from environment import Warehouse
from planner import PickUpAction
from renderer import (
    ACTOR_SPRITE_FILES,
    FLOOR_SPRITE_FILES,
    OBSTACLE_SPRITE_FILES,
    TILE_SIZE,
    build_animation_frames,
    build_render_payload,
    load_sprite_data_uris,
    render_canvas_html,
)


def decode_data_uri(uri: str) -> Image.Image:
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    return Image.open(io.BytesIO(raw))


def main() -> None:
    # 1. Sprite loading, caching, transparency, and orientation safety
    sprites = load_sprite_data_uris()
    assert load_sprite_data_uris() is sprites, "Sprite loader should be cached"

    expected_keys = set(FLOOR_SPRITE_FILES) | set(OBSTACLE_SPRITE_FILES) | set(ACTOR_SPRITE_FILES)
    assert set(sprites.keys()) == expected_keys

    # Ensure problematic source carrying sprites are NOT loaded blindly
    assert "carry_left" not in sprites
    assert "carry_up" not in sprites
    assert "carry_right" in sprites
    assert "carry_down" in sprites
    assert "package_carried" in sprites
    assert "walk_up_1" in sprites

    total_b64_bytes = sum(len(v) for v in sprites.values())
    assert total_b64_bytes < 500_000, f"Optimized Base64 payload unexpectedly large: {total_b64_bytes}"

    # Verify floor tiles are exact square 56x56 (center cover-cropped, no stretch)
    for k in FLOOR_SPRITE_FILES:
        im = decode_data_uri(sprites[k])
        assert im.mode == "RGBA"
        assert im.size == (TILE_SIZE, TILE_SIZE), f"{k} expected {(TILE_SIZE, TILE_SIZE)}, got {im.size}"

    # Verify obstacle tiles preserve exact original 168:152 (~1.105) / 162:151 (~1.073) aspect ratios
    for k, rel in OBSTACLE_SPRITE_FILES.items():
        orig_path = PROJECT_ROOT / "assets" / "sprites" / Path(*rel.split("/"))
        with Image.open(orig_path) as orig:
            orig_ratio = orig.width / orig.height
        enc = decode_data_uri(sprites[k])
        assert enc.mode == "RGBA"
        enc_ratio = enc.width / enc.height
        assert abs(orig_ratio - enc_ratio) < 0.03, (
            f"{k} aspect ratio distorted: orig={orig_ratio:.3f} vs enc={enc_ratio:.3f}"
        )

    # Verify transparency preserved on robot, packages, and destinations
    for k in ("walk_down_1", "package_p1", "destination_p1", "delivery_completed"):
        im = decode_data_uri(sprites[k])
        a_min, a_max = im.getchannel("A").getextrema()
        assert a_min == 0 and a_max == 255, f"{k} lost transparency: ({a_min}, {a_max})"

    # 2. Initial render payload checks
    wh = Warehouse()
    agent = AutonomousDeliveryAgent(wh)
    p_init = build_render_payload(agent, facing="DOWN")
    # Must be strictly JSON-serializable
    json.dumps(p_init)

    assert p_init["grid"]["rows"] == 10 and p_init["grid"]["cols"] == 10
    assert p_init["grid"]["tile_size"] == 56
    assert len(p_init["grid"]["obstacles"]) == len(wh.obstacles)
    assert {(o["row"], o["col"]) for o in p_init["grid"]["obstacles"]} == wh.obstacles
    assert p_init["robot"] == {
        "row": 0, "col": 0, "facing": "DOWN", "carrying": False, "carrying_package": None
    }
    assert p_init["mission_status"] == "IDLE"
    assert p_init["path"]["remaining"] == []
    assert all(not d["completed"] for d in p_init["destinations"])
    assert {p["id"]: p["status"] for p in p_init["packages"]} == {"P1": "WAITING", "P2": "WAITING"}

    # 3. Planned path appears cleanly after plan_mission("P1")
    plan = agent.plan_mission("P1")
    assert plan.success
    p_ready = build_render_payload(agent, facing="DOWN")
    assert p_ready["mission_status"] == "READY"
    assert len(p_ready["path"]["pickup_leg"]) == len(plan.pickup_path) - 1
    assert len(p_ready["path"]["delivery_leg"]) == len(plan.delivery_path) - 1
    assert len(p_ready["path"]["remaining"]) == plan.total_moves

    # 4. Step through to pickup and verify animation frame + state sync
    while not isinstance(agent.current_action, PickUpAction):
        agent.execute_next_action()
    pickup_action = agent.execute_next_action()
    pickup_frames = build_animation_frames([pickup_action], agent, initial_facing="DOWN")
    assert pickup_frames == [
        {"event": "pickup", "from": [2, 8], "to": [2, 8], "facing": "DOWN", "carrying": "P1"}
    ]

    p_carried = build_render_payload(agent, facing="DOWN")
    assert p_carried["robot"]["carrying"] is True
    assert p_carried["robot"]["carrying_package"] == "P1"
    p1_entry = next(p for p in p_carried["packages"] if p["id"] == "P1")
    assert p1_entry["status"] == "CARRIED"
    assert p1_entry["pickup"] == [2, 8]
    assert p_carried["path"]["pickup_leg"] == []

    # 5. Execute remaining automatically and verify replay sequence + completion
    rest = agent.execute_all()
    seq_frames = build_animation_frames(rest, agent, initial_facing="DOWN")
    assert len(seq_frames) == len(rest)
    assert seq_frames[-1]["event"] == "deliver"
    assert seq_frames[-1]["delivered"] == "P1"

    p_done = build_render_payload(agent, facing=seq_frames[-1]["facing"])
    assert p_done["mission_status"] == "COMPLETED"
    assert p_done["robot"]["carrying"] is False
    assert [
        {k: d[k] for k in ("id", "row", "col", "completed")}
        for d in p_done["destinations"]
    ] == [
        {"id": "P1", "row": 8, "col": 8, "completed": True},
        {"id": "P2", "row": 1, "col": 5, "completed": False},
    ]
    assert all("color" in d for d in p_done["destinations"])

    # 6. HTML generation sanity checks (including Stage 3 visual polish hooks)
    html_doc = render_canvas_html(p_done, sprites=sprites)
    assert "imageSmoothingEnabled = false" in html_doc
    assert "image-rendering: pixelated" in html_doc
    assert "__PAYLOAD_JSON__" not in html_doc
    assert "__SPRITES_JSON__" not in html_doc
    assert "scale(-1, 1)" in html_doc  # mirrored carry_right for left facing
    assert "package_carried" in html_doc  # composite for upward carrying
    assert "canvas-status-tag" in html_doc
    assert "PICKED UP " in html_doc
    assert "DELIVERED " in html_doc
    assert "II  PAUSED" in html_doc
    assert "showPausedOverlay" in html_doc
    assert "drawEventEffect" in html_doc

    # Verify paused status propagates into payload
    p_paused = build_render_payload(agent, facing="DOWN")
    p_paused["mission_status"] = "PAUSED"
    assert '"mission_status": "PAUSED"' in render_canvas_html(p_paused, sprites=sprites)

    # 7. Reset payload returns to exact initial state
    agent.reset()
    p_reset = build_render_payload(agent, facing="DOWN")
    assert p_reset["robot"]["row"] == 0 and p_reset["robot"]["col"] == 0
    assert p_reset["mission_status"] == "IDLE"
    assert all(p["status"] == "WAITING" for p in p_reset["packages"])
    assert all(not d["completed"] for d in p_reset["destinations"])

    # 8. Stage 6.2: Dynamic 12x9 warehouse, 2/3/4 packages, exact 4:3 proportions & metadata
    from levels import CAMPAIGN_LEVELS, generate_random_level
    from renderer import _GAME_V2_HTML, _GAME_V2_JS, get_package_color_meta

    for level in CAMPAIGN_LEVELS:
        lvl_wh = level.create_warehouse()
        lvl_agent = AutonomousDeliveryAgent(lvl_wh)
        meta = {
            "level_id": level.level_id,
            "name": level.name,
            "number": int(level.level_id.split("_")[-1]),
            "mode": level.mode,
            "difficulty": level.difficulty,
            "package_count": level.package_count,
            "seed": level.seed,
            "next_level_id": None,
            "completed_levels": [],
        }
        lp = build_render_payload(lvl_agent, facing="DOWN", level_meta=meta)
        json.dumps(lp)

        assert lp["grid"]["cols"] == 12 and lp["grid"]["rows"] == 9
        # Tile playfield must be exact 4:3 (12*56 / 9*56 = 4/3)
        tile_w = lp["grid"]["cols"] * lp["grid"]["tile_size"]
        tile_h = lp["grid"]["rows"] * lp["grid"]["tile_size"]
        assert abs((tile_w / tile_h) - (4 / 3)) < 1e-9

        assert len(lp["packages"]) == level.package_count
        assert len(lp["destinations"]) == level.package_count
        assert {p["id"] for p in lp["packages"]} == set(level.packages.keys())
        assert lp["level"]["name"] == level.name
        assert lp["level"]["difficulty"] == level.difficulty

        # Distinct visual accent colors for P1..Pn
        borders = [p["color"]["border"] for p in lp["packages"]]
        assert len(borders) == len(set(borders)), f"Duplicate package border colors in {level.level_id}"

    # Verify Random Challenge metadata & colors for 4-package layout
    rnd_level = generate_random_level(seed=777123)
    rnd_agent = AutonomousDeliveryAgent(rnd_level.create_warehouse())
    rnd_meta = {
        "level_id": rnd_level.level_id,
        "name": rnd_level.name,
        "number": None,
        "mode": rnd_level.mode,
        "difficulty": rnd_level.difficulty,
        "package_count": rnd_level.package_count,
        "seed": rnd_level.seed,
        "next_level_id": None,
        "completed_levels": ["level_1"],
    }
    rp = build_render_payload(rnd_agent, facing="DOWN", level_meta=rnd_meta)
    json.dumps(rp)
    assert rp["level"]["mode"] == "random"
    assert rp["level"]["seed"] == 777123
    assert rp["level"]["difficulty"] == rnd_level.difficulty
    assert rp["level"]["package_count"] == rnd_level.package_count
    assert get_package_color_meta("P1")["border"] != get_package_color_meta("P3")["border"]
    assert get_package_color_meta("P2")["border"] != get_package_color_meta("P4")["border"]

    # Verify v2 component supports level switching, replay, and random challenge commands
    for token in ("select_level", "new_random", "replay_level", "ada-levelbar", "hud-seed", "hud-meta"):
        assert token in (_GAME_V2_HTML + _GAME_V2_JS), f"Missing v2 hook: {token}"

    print("ALL RENDERER TESTS PASSED")
    print(f"  [PASS] Loaded {len(sprites)} cached RGBA sprites (total Base64: {total_b64_bytes:,} bytes)")
    print("  [PASS] Floor tiles 56x56 square; obstacle tiles preserve exact aspect ratio")
    print("  [PASS] Transparency preserved on robots, packages, and destination frames")
    print("  [PASS] Unsafe source carry_left.png / carry_up.png excluded")
    print("  [PASS] JSON payload validated across IDLE -> READY -> CARRIED -> COMPLETED -> RESET")
    print("  [PASS] HTML template disables smoothing & includes safe carrying fallbacks")
    print("  [PASS] Dynamic 12x9 (4:3) grid, 2/3/4 packages, distinct P1-P4 colors & Random metadata")


if __name__ == "__main__":
    main()
