"""HTML5 Canvas pixel-art renderer for the Autonomous Delivery Agent project.

This module acts strictly as a presentation and animation layer:
- Loads the extracted RGBA pixel-art sprites from ``assets/sprites/``.
- Creates in-memory nearest-neighbor Base64 data URIs (source PNGs untouched).
- Serializes the current ``AutonomousDeliveryAgent`` state into a JSON payload.
- Renders a 10x10 warehouse via ``st.iframe`` with HTML5
  Canvas and JavaScript animation.

No pathfinding, collision checking, or AI state changes happen in JavaScript.
"""

from __future__ import annotations

import base64
import functools
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import streamlit as st
from PIL import Image

from agent import (
    PACKAGE_CARRIED,
    PACKAGE_DELIVERED,
    PACKAGE_WAITING,
    AutonomousDeliveryAgent,
)
from environment import Position
from planner import DeliverAction, MoveAction, PickUpAction

# Logical grid and layout dimensions (pixels).
# Keeping TILE_SIZE = 56 preserves exact sprite encoding resolution while
# DEFAULT_DISPLAY_SCALE enlarges the crisp pixel-art Canvas display via
# nearest-neighbor CSS scaling.
TILE_SIZE = 56
DEFAULT_DISPLAY_SCALE = 1.25
AXIS_LEFT = 28
AXIS_TOP = 24
PAD_RIGHT = 10
PAD_BOTTOM = 10

DEFAULT_SPRITES_ROOT = Path(__file__).resolve().parent / "assets" / "sprites"

# Full-bleed floor tiles are center-cropped to a square in memory before scaling
# so they fill the entire 56x56 cell seamlessly with zero aspect-ratio distortion.
FLOOR_SPRITE_FILES: Dict[str, str] = {
    "floor": "tiles/floor.png",
    "floor_alt": "tiles/floor_alt.png",
}

# Environment obstacle tiles preserve their exact original aspect ratio (never stretched).
OBSTACLE_SPRITE_FILES: Dict[str, str] = {
    "crate": "tiles/crate.png",
    "shelf": "tiles/shelf.png",
    "metal_obstacle": "tiles/metal_obstacle.png",
    "wall": "tiles/wall.png",
    "corner": "tiles/corner.png",
    "hazard": "tiles/hazard.png",
}

# Actor, package, and destination sprites (exact original aspect ratio preserved).
# Note: carry_left.png is intentionally NOT used because the source artwork faces
# right with the box behind it; JS mirrors carry_right.png horizontally instead.
# Note: carry_up.png is intentionally NOT used because the source artwork draws
# a front visor; JS composites package_carried.png behind walk_up frames instead.
ACTOR_SPRITE_FILES: Dict[str, str] = {
    # Directional walking frames
    "walk_up_1": "robot/walk_up_1.png",
    "walk_up_2": "robot/walk_up_2.png",
    "walk_up_3": "robot/walk_up_3.png",
    "walk_up_4": "robot/walk_up_4.png",
    "walk_down_1": "robot/walk_down_1.png",
    "walk_down_2": "robot/walk_down_2.png",
    "walk_down_3": "robot/walk_down_3.png",
    "walk_down_4": "robot/walk_down_4.png",
    "walk_left_1": "robot/walk_left_1.png",
    "walk_left_2": "robot/walk_left_2.png",
    "walk_left_3": "robot/walk_left_3.png",
    "walk_left_4": "robot/walk_left_4.png",
    "walk_right_1": "robot/walk_right_1.png",
    "walk_right_2": "robot/walk_right_2.png",
    "walk_right_3": "robot/walk_right_3.png",
    "walk_right_4": "robot/walk_right_4.png",
    # Verified carrying poses (left = mirrored carry_right; up = package_carried + walk_up)
    "carry_down": "robot/carry_down.png",
    "carry_right": "robot/carry_right.png",
    # Packages
    "package_p1": "packages/package_p1.png",
    "package_p2": "packages/package_p2.png",
    "package_carried": "packages/package_carried.png",
    # Destinations
    "destination_p1": "destinations/destination_p1.png",
    "destination_p2": "destinations/destination_p2.png",
    "delivery_completed": "destinations/delivery_completed.png",
}


# =============================================================================
# Sprite Loading & In-Memory Base64 Caching
# =============================================================================


def _encode_png_data_uri(img: Image.Image) -> str:
    """Encode a Pillow RGBA image into an inline PNG Base64 data URI."""
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _resize_cover_square(img: Image.Image, size: int) -> Image.Image:
    """Center-crop ``img`` to a square and scale with nearest-neighbor (no stretching)."""
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    return cropped.resize((size, size), Image.NEAREST)


def _resize_contain_max(img: Image.Image, max_side: int) -> Image.Image:
    """Scale ``img`` uniformly with nearest-neighbor so neither dimension exceeds ``max_side``."""
    w, h = img.size
    if w <= max_side and h <= max_side:
        return img
    scale = max_side / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.NEAREST)


@functools.lru_cache(maxsize=4)
def load_sprite_data_uris(
    sprites_root_str: str = str(DEFAULT_SPRITES_ROOT),
    tile_size: int = TILE_SIZE,
) -> Dict[str, str]:
    """Load, optimize in memory, and Base64-encode all sprites used by the Canvas.

    Original PNG files on disk are never modified. All resizing preserves exact
    aspect ratios using nearest-neighbor sampling and retains RGBA transparency.
    """
    sprites_root = Path(sprites_root_str)
    uris: Dict[str, str] = {}

    # Floor tiles: square center crop (no stretching) to fill each grid cell cleanly.
    for key, rel_path in FLOOR_SPRITE_FILES.items():
        with Image.open(sprites_root / rel_path) as im:
            rgba = im.convert("RGBA")
            uris[key] = _encode_png_data_uri(_resize_cover_square(rgba, tile_size))

    # Obstacle tiles: uniform contain scaling so exact original aspect ratio is kept.
    for key, rel_path in OBSTACLE_SPRITE_FILES.items():
        with Image.open(sprites_root / rel_path) as im:
            rgba = im.convert("RGBA")
            uris[key] = _encode_png_data_uri(_resize_contain_max(rgba, tile_size))

    # Robots, packages, and destination frames: uniform contain scaling.
    for key, rel_path in ACTOR_SPRITE_FILES.items():
        with Image.open(sprites_root / rel_path) as im:
            rgba = im.convert("RGBA")
            uris[key] = _encode_png_data_uri(_resize_contain_max(rgba, tile_size))

    return uris


# =============================================================================
# Visual Tile Mapping & Payload Serialization
# =============================================================================


def choose_obstacle_tile(pos: Position, all_obstacles: Set[Position]) -> str:
    """Deterministically assign a pixel-art tile name to an obstacle coordinate.

    This mapping affects only the Canvas appearance; collision checks remain
    exclusively inside ``environment.Warehouse``.
    """
    row, col = pos
    has_left = (row, col - 1) in all_obstacles
    has_right = (row, col + 1) in all_obstacles
    has_up = (row - 1, col) in all_obstacles
    has_down = (row + 1, col) in all_obstacles

    if has_left and has_right:
        return "shelf"
    if has_left or has_right:
        return "shelf" if (row + col) % 2 == 0 else "metal_obstacle"
    if has_up and has_down:
        return "wall"
    if has_up or has_down:
        return "crate" if (row + col) % 2 == 0 else "metal_obstacle"
    return "crate" if (row + col) % 2 == 0 else "corner"


def build_animation_frames(
    executed_actions: List[Any],
    agent: AutonomousDeliveryAgent,
    initial_facing: str = "DOWN",
) -> List[Dict[str, Any]]:
    """Build Canvas playback frames from actions already executed by the agent.

    Uses the tail of ``agent.execution_history`` so every frame mirrors the
    exact transitions recorded by Python (never computed or guessed in JS).
    """
    if not executed_actions:
        return []

    records = agent.execution_history[-len(executed_actions):]
    frames: List[Dict[str, Any]] = []
    facing = initial_facing

    for record in records:
        action = record.action
        carried_ids = [
            pkg_id
            for pkg_id, status in record.package_statuses.items()
            if status == PACKAGE_CARRIED
        ]
        carrying = carried_ids[0] if carried_ids else None

        if isinstance(action, MoveAction):
            facing = action.direction
            frames.append(
                {
                    "event": "move",
                    "from": [record.robot_position_before[0], record.robot_position_before[1]],
                    "to": [record.robot_position_after[0], record.robot_position_after[1]],
                    "facing": facing,
                    "carrying": carrying,
                }
            )
        elif isinstance(action, PickUpAction):
            frames.append(
                {
                    "event": "pickup",
                    "from": [record.robot_position_after[0], record.robot_position_after[1]],
                    "to": [record.robot_position_after[0], record.robot_position_after[1]],
                    "facing": facing,
                    "carrying": action.package_id,
                }
            )
        elif isinstance(action, DeliverAction):
            frames.append(
                {
                    "event": "deliver",
                    "from": [record.robot_position_after[0], record.robot_position_after[1]],
                    "to": [record.robot_position_after[0], record.robot_position_after[1]],
                    "facing": facing,
                    "carrying": None,
                    "delivered": action.package_id,
                }
            )

    return frames


# Distinct high-contrast colors for P1–P4 (and safe fallback for any extra IDs)
PACKAGE_ACCENT_COLORS: Dict[str, Dict[str, str]] = {
    "P1": {"bg": "#15803d", "border": "#4ade80", "pill": "#166534", "text": "#f0fdf4", "sprite": "p1"},
    "P2": {"bg": "#0369a1", "border": "#38bdf8", "pill": "#075985", "text": "#f0f9ff", "sprite": "p2"},
    "P3": {"bg": "#6d28d9", "border": "#c084fc", "pill": "#5b21b6", "text": "#faf5ff", "sprite": "p1"},
    "P4": {"bg": "#be123c", "border": "#fb7185", "pill": "#9f1239", "text": "#fff1f2", "sprite": "p2"},
}


def get_package_color_meta(package_id: str) -> Dict[str, str]:
    """Return consistent visual accent colors and sprite family for ``package_id``."""
    if package_id in PACKAGE_ACCENT_COLORS:
        return PACKAGE_ACCENT_COLORS[package_id]
    keys = list(PACKAGE_ACCENT_COLORS.keys())
    return PACKAGE_ACCENT_COLORS[keys[sum(ord(ch) for ch in package_id) % len(keys)]]


def build_render_payload(
    agent: AutonomousDeliveryAgent,
    facing: str = "DOWN",
    animation: Optional[Dict[str, Any]] = None,
    level_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Serialize the current ``AutonomousDeliveryAgent`` state for the Canvas."""
    warehouse = agent.warehouse
    statuses = agent.package_statuses

    carried_ids = [
        pkg_id for pkg_id, status in statuses.items() if status == PACKAGE_CARRIED
    ]
    carrying_pkg = carried_ids[0] if carried_ids else None

    obstacles = [
        {
            "row": r,
            "col": c,
            "tile": choose_obstacle_tile((r, c), warehouse.obstacles),
        }
        for r, c in sorted(warehouse.obstacles)
    ]

    # Package list tracks live positions and statuses (pickup coordinate included for reference).
    plan = agent.current_plan
    packages: List[Dict[str, Any]] = []
    for pkg_id in sorted(warehouse.destinations.keys()):
        status = statuses.get(pkg_id, PACKAGE_WAITING)
        live_pos = agent.state.package_positions.get(pkg_id)
        pickup_pos = None
        if plan is not None and plan.package_id == pkg_id and plan.pickup_path:
            pickup_pos = [plan.pickup_path[-1][0], plan.pickup_path[-1][1]]
        elif status == PACKAGE_WAITING and live_pos is not None:
            pickup_pos = [live_pos[0], live_pos[1]]

        packages.append(
            {
                "id": pkg_id,
                "status": status,
                "pickup": pickup_pos,
                "position": [live_pos[0], live_pos[1]] if live_pos is not None else None,
                "color": get_package_color_meta(pkg_id),
            }
        )

    destinations = [
        {
            "id": pkg_id,
            "row": pos[0],
            "col": pos[1],
            "completed": statuses.get(pkg_id) == PACKAGE_DELIVERED,
            "color": get_package_color_meta(pkg_id),
        }
        for pkg_id, pos in sorted(warehouse.destinations.items())
    ]

    # Remaining planned movement coordinates split cleanly into pickup vs delivery legs.
    remaining_moves: List[List[int]] = []
    pickup_remaining: List[List[int]] = []
    delivery_remaining: List[List[int]] = []
    seen_pickup = False
    for action in agent.remaining_actions:
        if isinstance(action, PickUpAction):
            seen_pickup = True
        elif isinstance(action, MoveAction):
            coord = [action.to_pos[0], action.to_pos[1]]
            remaining_moves.append(coord)
            if not seen_pickup and carrying_pkg is None:
                pickup_remaining.append(coord)
            else:
                delivery_remaining.append(coord)

    # Determine starting floor variety subtly for empty cells.
    floor_variants: List[List[str]] = [
        [
            "floor_alt" if ((r * 7 + c * 13) % 5 == 0) else "floor"
            for c in range(warehouse.cols)
        ]
        for r in range(warehouse.rows)
    ]

    safe_animation = animation or {
        "mode": "idle",
        "frames": [],
        "step_duration_ms": 170,
        "token": 0,
    }

    safe_level = level_meta or {
        "level_id": "level_1",
        "name": "Warehouse",
        "number": 1,
        "mode": "campaign",
        "difficulty": "Standard",
        "package_count": len(packages),
        "seed": None,
        "next_level_id": None,
        "completed_levels": [],
    }

    return {
        "grid": {
            "rows": warehouse.rows,
            "cols": warehouse.cols,
            "tile_size": TILE_SIZE,
            "obstacles": obstacles,
            "floor": floor_variants,
        },
        "robot": {
            "row": agent.robot_position[0],
            "col": agent.robot_position[1],
            "facing": facing,
            "carrying": carrying_pkg is not None,
            "carrying_package": carrying_pkg,
        },
        "packages": packages,
        "destinations": destinations,
        "path": {
            "remaining": remaining_moves,
            "pickup_leg": pickup_remaining,
            "delivery_leg": delivery_remaining,
        },
        "animation": safe_animation,
        "mission_status": agent.mission_status,
        "level": safe_level,
    }


# =============================================================================
# HTML5 Canvas Template
# =============================================================================

_CANVAS_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  .frame {
    background: #0f172a;
    border: 2px solid #334155;
    border-radius: 6px;
    box-shadow: 4px 4px 0 #020617;
    padding: 12px 12px 10px 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
    position: relative;
  }
  .canvas-topbar {
    width: 100%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    padding-bottom: 6px;
    border-bottom: 1px solid #1e293b;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    color: #94a3b8;
  }
  .canvas-tag {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 7px;
    border: 1px solid #334155;
    border-radius: 3px;
    background: #1e293b;
    color: #e2e8f0;
    font-weight: 700;
    letter-spacing: 0.04em;
  }
  .canvas-tag.paused {
    background: #422006;
    border-color: #f59e0b;
    color: #fef3c7;
  }
  .canvas-tag.carrying {
    background: #172554;
    border-color: #38bdf8;
    color: #bae6fd;
  }
  .canvas-tag.completed {
    background: #052e16;
    border-color: #22c55e;
    color: #bbf7d0;
  }
  .canvas-container {
    width: 100%;
    display: flex;
    justify-content: center;
    align-items: center;
  }
  canvas {
    display: block;
    max-width: 100%;
    height: auto;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
    border-radius: 2px;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 6px 14px;
    width: 100%;
    padding-top: 6px;
    border-top: 1px solid #1e293b;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10.5px;
    color: #cbd5e1;
  }
  .legend-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
  }
  .swatch {
    width: 10px;
    height: 10px;
    border-radius: 2px;
    display: inline-block;
    border: 1px solid rgba(255,255,255,0.28);
  }
  .error-banner {
    color: #fecaca;
    background: #7f1d1d;
    padding: 6px 10px;
    border-radius: 6px;
    font-size: 12px;
    display: none;
  }
</style>
</head>
<body>
<div class="frame">
  <div class="canvas-topbar">
    <span>SECTOR 01 &middot; 10&times;10 WAREHOUSE</span>
    <span id="canvas-status-tag" class="canvas-tag">IDLE</span>
  </div>
  <div class="canvas-container">
    <canvas id="warehouse-canvas"></canvas>
  </div>
  <div id="error-banner" class="error-banner"></div>
  <div class="legend">
    <span class="legend-item"><span class="swatch" style="background:#38bdf8;"></span>Robot</span>
    <span class="legend-item"><span class="swatch" style="background:#d97706;"></span>Waiting Package</span>
    <span class="legend-item"><span class="swatch" style="background:#22c55e;"></span>P1 Dest / Delivered</span>
    <span class="legend-item"><span class="swatch" style="background:#0ea5e9;"></span>P2 Dest</span>
    <span class="legend-item"><span class="swatch" style="background:#64748b;"></span>Obstacle</span>
    <span class="legend-item"><span class="swatch" style="background:#fbbf24;"></span>Pickup Path</span>
    <span class="legend-item"><span class="swatch" style="background:#60a5fa;"></span>Delivery Path</span>
  </div>
</div>

<script>
(function () {
  "use strict";

  const PAYLOAD = __PAYLOAD_JSON__;
  const SPRITES = __SPRITES_JSON__;

  const TILE = PAYLOAD.grid.tile_size;
  const ROWS = PAYLOAD.grid.rows;
  const COLS = PAYLOAD.grid.cols;
  const AXIS_LEFT = __AXIS_LEFT__;
  const AXIS_TOP = __AXIS_TOP__;
  const PAD_RIGHT = __PAD_RIGHT__;
  const PAD_BOTTOM = __PAD_BOTTOM__;

  const LOGICAL_W = AXIS_LEFT + COLS * TILE + PAD_RIGHT;
  const LOGICAL_H = AXIS_TOP + ROWS * TILE + PAD_BOTTOM;

  const canvas = document.getElementById("warehouse-canvas");
  const ctx = canvas.getContext("2d");
  const errorBanner = document.getElementById("error-banner");
  const statusTag = document.getElementById("canvas-status-tag");

  // Update the crisp top-bar status tag inside the Canvas frame.
  (function updateStatusTag() {
    if (!statusTag) return;
    const ms = PAYLOAD.mission_status || "IDLE";
    const carrying = PAYLOAD.robot && PAYLOAD.robot.carrying_package;
    statusTag.className = "canvas-tag";
    if (carrying) {
      statusTag.textContent = "CARRYING " + carrying;
      statusTag.classList.add("carrying");
    } else if (ms === "PAUSED") {
      statusTag.textContent = "PAUSED";
      statusTag.classList.add("paused");
    } else if (ms === "COMPLETED") {
      statusTag.textContent = "DELIVERED";
      statusTag.classList.add("completed");
    } else {
      statusTag.textContent = ms;
    }
  })();

  // HiDPI crisp scaling while keeping pixel-art smoothing disabled.
  const DISPLAY_SCALE = __DISPLAY_SCALE__;
  const DISPLAY_W = Math.round(LOGICAL_W * DISPLAY_SCALE);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(LOGICAL_W * dpr);
  canvas.height = Math.round(LOGICAL_H * dpr);
  canvas.style.width = "100%";
  canvas.style.maxWidth = DISPLAY_W + "px";
  canvas.style.height = "auto";
  canvas.style.aspectRatio = LOGICAL_W + " / " + LOGICAL_H;

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.style.display = "block";
  }

  function cellX(col) { return AXIS_LEFT + col * TILE; }
  function cellY(row) { return AXIS_TOP + row * TILE; }

  // Preload all sprites before rendering so there are no partial frames.
  function loadImages(map) {
    const entries = Object.entries(map);
    const loaded = {};
    return Promise.all(
      entries.map(([key, uri]) => new Promise((resolve) => {
        const img = new Image();
        img.onload = () => { loaded[key] = img; resolve(); };
        img.onerror = () => { resolve(); };
        img.src = uri;
      }))
    ).then(() => loaded);
  }

  function drawContained(img, x, y, boxW, boxH, anchorBottom) {
    if (!img) return;
    const iw = img.naturalWidth || img.width;
    const ih = img.naturalHeight || img.height;
    if (!iw || !ih) return;
    const scale = Math.min(boxW / iw, boxH / ih);
    const dw = iw * scale;
    const dh = ih * scale;
    const dx = x + (boxW - dw) / 2;
    const dy = anchorBottom ? (y + boxH - dh) : (y + (boxH - dh) / 2);
    ctx.drawImage(img, dx, dy, dw, dh);
  }

  function drawFloor(imgs) {
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const variant = (PAYLOAD.grid.floor[r] && PAYLOAD.grid.floor[r][c]) || "floor";
        const img = imgs[variant] || imgs.floor;
        const x = cellX(c);
        const y = cellY(r);
        if (img) {
          ctx.drawImage(img, x, y, TILE, TILE);
        } else {
          ctx.fillStyle = (r + c) % 2 === 0 ? "#475569" : "#3f4c5e";
          ctx.fillRect(x, y, TILE, TILE);
        }
        // Subtle pixel-grid hairline for spatial clarity
        ctx.strokeStyle = "rgba(15, 23, 42, 0.25)";
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 0.5, TILE - 1, TILE - 1);
      }
    }
  }

  function drawAxes() {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let c = 0; c < COLS; c++) {
      ctx.fillText(String(c), cellX(c) + TILE / 2, AXIS_TOP / 2);
    }
    ctx.textAlign = "right";
    for (let r = 0; r < ROWS; r++) {
      ctx.fillText(String(r), AXIS_LEFT - 7, cellY(r) + TILE / 2);
    }
  }

  function drawRouteLeg(coords, color, startCoord) {
    if (!coords || coords.length === 0) return;
    ctx.save();
    const first = startCoord || coords[0];

    // Dark casing stroke underneath dashed route for stronger contrast on floor tiles
    ctx.strokeStyle = "rgba(15, 23, 42, 0.72)";
    ctx.lineWidth = 6;
    ctx.setLineDash([]);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(cellX(first[1]) + TILE / 2, cellY(first[0]) + TILE / 2);
    for (let i = 0; i < coords.length; i++) {
      ctx.lineTo(cellX(coords[i][1]) + TILE / 2, cellY(coords[i][0]) + TILE / 2);
    }
    ctx.stroke();

    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(cellX(first[1]) + TILE / 2, cellY(first[0]) + TILE / 2);
    for (let i = 0; i < coords.length; i++) {
      ctx.lineTo(cellX(coords[i][1]) + TILE / 2, cellY(coords[i][0]) + TILE / 2);
    }
    ctx.stroke();

    ctx.setLineDash([]);
    for (let i = 0; i < coords.length; i++) {
      const cx = cellX(coords[i][1]) + TILE / 2;
      const cy = cellY(coords[i][0]) + TILE / 2;
      ctx.fillStyle = "rgba(15, 23, 42, 0.8)";
      ctx.beginPath();
      ctx.arc(cx, cy, 4.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(cx, cy, 3.0, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function drawEventEffect(row, col, text, color, progress) {
    if (!text || progress <= 0 || progress >= 1) return;
    const cx = cellX(col) + TILE / 2;
    const cy = cellY(row) + TILE / 2;
    const alpha = Math.max(0, 1 - progress * 0.85);
    ctx.save();
    // Crisp expanding pixel-style square ring
    const half = 14 + progress * 24;
    ctx.strokeStyle = color;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = 3;
    ctx.strokeRect(Math.round(cx - half), Math.round(cy - half), Math.round(half * 2), Math.round(half * 2));

    // Floating event tag rising above the tile
    const tagY = cellY(row) - 4 - progress * 18;
    ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    const textW = ctx.measureText(text).width;
    const boxW = Math.ceil(textW + 10);
    const boxX = Math.max(AXIS_LEFT + 2, Math.min(LOGICAL_W - boxW - 2, Math.round(cx - boxW / 2)));
    const boxY = Math.max(2, Math.round(tagY - 12));

    ctx.fillStyle = "#0f172a";
    ctx.fillRect(boxX, boxY, boxW, 15);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(boxX, boxY, boxW, 15);

    ctx.fillStyle = "#f8fafc";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, boxX + boxW / 2, boxY + 8);
    ctx.restore();
  }

  function drawDestinations(imgs, completedOverride, pulsePkgId, pulseAmount) {
    const dests = PAYLOAD.destinations || [];
    for (const d of dests) {
      const x = cellX(d.col);
      const y = cellY(d.row);
      const isDone = completedOverride ? Boolean(completedOverride[d.id]) : d.completed;
      const key = isDone
        ? "delivery_completed"
        : (d.id === "P2" ? "destination_p2" : "destination_p1");
      const img = imgs[key] || imgs.destination_p1;

      if (pulsePkgId === d.id && pulseAmount > 0) {
        ctx.save();
        const cx = x + TILE / 2;
        const cy = y + TILE / 2;
        const scale = 1 + 0.14 * Math.sin(pulseAmount * Math.PI);
        ctx.translate(cx, cy);
        ctx.scale(scale, scale);
        drawContained(img, -TILE / 2 + 2, -TILE / 2 + 2, TILE - 4, TILE - 4, false);
        ctx.restore();
      } else {
        drawContained(img, x + 2, y + 2, TILE - 4, TILE - 4, false);
      }

      // High-contrast corner ID tag so P1 and P2 destinations remain unmistakable
      const tagBg = isDone ? "#166534" : (d.id === "P2" ? "#0369a1" : "#15803d");
      ctx.fillStyle = tagBg;
      ctx.fillRect(x + TILE - 20, y + TILE - 13, 18, 11);
      ctx.fillStyle = "#f8fafc";
      ctx.font = "700 9px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(d.id, x + TILE - 11, y + TILE - 7.2);
    }
  }

  function drawObstacles(imgs) {
    for (const ob of PAYLOAD.grid.obstacles) {
      const img = imgs[ob.tile] || imgs.crate;
      const x = cellX(ob.col);
      const y = cellY(ob.row);
      // Soft contact shadow directly on the floor tile beneath the obstacle
      ctx.fillStyle = "rgba(15, 23, 42, 0.28)";
      ctx.fillRect(x + 2, y + TILE - 5, TILE - 4, 4);
      // Uniform contain scaling preserves exact original 168x152 / 162x151 aspect ratio
      drawContained(img, x, y, TILE, TILE, false);
    }
  }

  function drawWaitingPackages(imgs, hiddenIds) {
    for (const pkg of PAYLOAD.packages) {
      if (pkg.status !== "WAITING" && !hiddenIds) continue;
      if (hiddenIds && hiddenIds.has(pkg.id)) continue;
      const pos = hiddenIds ? pkg.pickup : pkg.position;
      if (!pos) continue;

      const x = cellX(pos[1]);
      const y = cellY(pos[0]);
      const key = pkg.id === "P2" ? "package_p2" : "package_p1";
      const img = imgs[key] || imgs.package_p1;

      // Ground shadow
      ctx.fillStyle = "rgba(15, 23, 42, 0.32)";
      ctx.beginPath();
      ctx.ellipse(x + TILE / 2, y + TILE - 8, 15, 5, 0, 0, Math.PI * 2);
      ctx.fill();

      drawContained(img, x + 7, y + 6, TILE - 14, TILE - 14, true);

      // High-contrast pill label so P1 and P2 are easy to distinguish at a glance
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(x + 3, y + 2, 20, 13);
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 3, y + 2, 20, 13);
      ctx.fillStyle = "#fef3c7";
      ctx.font = "700 9px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(pkg.id, x + 13, y + 9);
    }
  }

  function drawRobot(imgs, row, col, facing, carryingPkg, walkFrame, bouncePx) {
    const x = cellX(col);
    const y = cellY(row) - (bouncePx || 0);
    const frameIdx = ((walkFrame || 0) % 4) + 1;
    const isCarrying = Boolean(carryingPkg);

    // Contact shadow on the tile
    ctx.fillStyle = "rgba(15, 23, 42, 0.34)";
    ctx.beginPath();
    ctx.ellipse(cellX(col) + TILE / 2, cellY(row) + TILE - 6, 16, 5.5, 0, 0, Math.PI * 2);
    ctx.fill();

    const dir = (facing || "DOWN").toLowerCase();

    if (isCarrying) {
      if (dir === "left") {
        // Mirror carry_right.png horizontally so the robot genuinely faces left.
        const img = imgs.carry_right;
        ctx.save();
        ctx.translate(x + TILE, y);
        ctx.scale(-1, 1);
        drawContained(img, 2, 0, TILE - 4, TILE - 4, true);
        ctx.restore();
      } else if (dir === "right") {
        drawContained(imgs.carry_right, x + 2, y, TILE - 4, TILE - 4, true);
      } else if (dir === "up") {
        // Composite carried box behind/above upward walking sprite (true back view).
        const pkgImg = imgs.package_carried;
        const robImg = imgs["walk_up_" + frameIdx] || imgs.walk_up_1;
        drawContained(pkgImg, x + 15, y - 6, TILE - 30, TILE - 30, false);
        drawContained(robImg, x + 4, y + 4, TILE - 8, TILE - 8, true);
      } else {
        drawContained(imgs.carry_down, x + 2, y - 2, TILE - 4, TILE - 2, true);
      }

      // Small carried indicator tag above robot
      ctx.fillStyle = "#1d4ed8";
      ctx.fillRect(x + TILE / 2 - 12, y - 2, 24, 12);
      ctx.strokeStyle = "#bae6fd";
      ctx.lineWidth = 1;
      ctx.strokeRect(x + TILE / 2 - 12, y - 2, 24, 12);
      ctx.fillStyle = "#ffffff";
      ctx.font = "700 8px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(carryingPkg, x + TILE / 2, y + 4.5);
    } else {
      const walkKey = "walk_" + (dir === "up" || dir === "down" || dir === "left" || dir === "right" ? dir : "down") + "_" + frameIdx;
      const img = imgs[walkKey] || imgs.walk_down_1;
      drawContained(img, x + 4, y + 2, TILE - 8, TILE - 6, true);
    }
  }

  function renderScene(imgs, state) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, LOGICAL_W, LOGICAL_H);

    // Background behind axes
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);

    drawAxes();
    drawFloor(imgs);
    drawDestinations(imgs, state.completedMap, state.pulsePkgId, state.pulseAmount);

    // Draw planned path overlay only when idle/showing canonical remaining route
    if (state.showRoute) {
      const pickupLeg = PAYLOAD.path.pickup_leg || [];
      const deliveryLeg = PAYLOAD.path.delivery_leg || [];
      if (pickupLeg.length > 0) {
        drawRouteLeg(pickupLeg, "rgba(251, 191, 36, 0.85)", [state.robotRow, state.robotCol]);
      }
      if (deliveryLeg.length > 0) {
        const start = pickupLeg.length > 0 ? pickupLeg[pickupLeg.length - 1] : [state.robotRow, state.robotCol];
        drawRouteLeg(deliveryLeg, "rgba(96, 165, 250, 0.88)", start);
      }
    }

    drawObstacles(imgs);
    drawWaitingPackages(imgs, state.hiddenPackageIds);
    drawRobot(
      imgs,
      state.robotRow,
      state.robotCol,
      state.facing,
      state.carryingPkg,
      state.walkFrame,
      state.bouncePx
    );

    if (state.effectText) {
      drawEventEffect(
        state.effectRow,
        state.effectCol,
        state.effectText,
        state.effectColor || "#fbbf24",
        state.effectProgress || 0
      );
    }

    // Visually obvious static PAUSED indicator when mission is paused (no timers/loops)
    if (state.showPausedOverlay) {
      ctx.save();
      const bw = 112;
      const bh = 28;
      const bx = Math.round(AXIS_LEFT + (COLS * TILE - bw) / 2);
      const by = AXIS_TOP + 10;
      ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
      ctx.fillRect(bx, by, bw, bh);
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, bw, bh);
      ctx.fillStyle = "#fef3c7";
      ctx.font = "700 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("II  PAUSED", bx + bw / 2, by + bh / 2 + 0.5);
      ctx.restore();
    }
  }

  function drawFinalState(imgs) {
    const completedMap = {};
    for (const d of PAYLOAD.destinations) {
      completedMap[d.id] = Boolean(d.completed);
    }
    renderScene(imgs, {
      robotRow: PAYLOAD.robot.row,
      robotCol: PAYLOAD.robot.col,
      facing: PAYLOAD.robot.facing,
      carryingPkg: PAYLOAD.robot.carrying_package,
      walkFrame: 0,
      bouncePx: 0,
      showRoute: true,
      showPausedOverlay: PAYLOAD.mission_status === "PAUSED",
      completedMap: completedMap,
      hiddenPackageIds: null,
      pulsePkgId: null,
      pulseAmount: 0,
      effectText: null,
    });
  }

  function playAnimation(imgs) {
    const anim = PAYLOAD.animation || { mode: "idle", frames: [], step_duration_ms: 170 };
    const prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const frames = anim.frames || [];

    if (prefersReduced || anim.mode === "idle" || frames.length === 0) {
      drawFinalState(imgs);
      return;
    }

    // Track visual package state strictly for playback of the already-executed sequence.
    const hiddenPackageIds = new Set();
    const completedMap = {};
    for (const p of PAYLOAD.packages) {
      if (p.status !== "WAITING") {
        // Re-show packages that were picked up during this specific playback until their pickup frame.
        const pickedInPlayback = frames.some((f) => f.event === "pickup" && f.carrying === p.id);
        if (!pickedInPlayback) hiddenPackageIds.add(p.id);
      }
    }
    for (const d of PAYLOAD.destinations) {
      const deliveredInPlayback = frames.some((f) => f.event === "deliver" && f.delivered === d.id);
      completedMap[d.id] = deliveredInPlayback ? false : Boolean(d.completed);
    }

    const stepMs = Math.max(80, anim.step_duration_ms || 170);
    let idx = 0;
    let startTime = null;

    function tick(now) {
      if (startTime === null) startTime = now;
      const frame = frames[idx];
      const elapsed = now - startTime;
      const t = Math.min(1, elapsed / stepMs);

      if (frame.event === "move") {
        const curRow = frame.from[0] + (frame.to[0] - frame.from[0]) * t;
        const curCol = frame.from[1] + (frame.to[1] - frame.from[1]) * t;
        const walkFrame = Math.floor(t * 4);
        renderScene(imgs, {
          robotRow: curRow,
          robotCol: curCol,
          facing: frame.facing,
          carryingPkg: frame.carrying,
          walkFrame: walkFrame,
          bouncePx: 0,
          showRoute: false,
          completedMap: completedMap,
          hiddenPackageIds: hiddenPackageIds,
          pulsePkgId: null,
          pulseAmount: 0,
        });
      } else if (frame.event === "pickup") {
        hiddenPackageIds.add(frame.carrying);
        const bounce = Math.sin(t * Math.PI) * 6;
        renderScene(imgs, {
          robotRow: frame.to[0],
          robotCol: frame.to[1],
          facing: frame.facing,
          carryingPkg: frame.carrying,
          walkFrame: 0,
          bouncePx: bounce,
          showRoute: false,
          showPausedOverlay: false,
          completedMap: completedMap,
          hiddenPackageIds: hiddenPackageIds,
          pulsePkgId: null,
          pulseAmount: 0,
          effectRow: frame.to[0],
          effectCol: frame.to[1],
          effectText: "PICKED UP " + frame.carrying,
          effectColor: "#fbbf24",
          effectProgress: t,
        });
      } else if (frame.event === "deliver") {
        completedMap[frame.delivered] = true;
        renderScene(imgs, {
          robotRow: frame.to[0],
          robotCol: frame.to[1],
          facing: frame.facing,
          carryingPkg: null,
          walkFrame: 0,
          bouncePx: 0,
          showRoute: false,
          showPausedOverlay: false,
          completedMap: completedMap,
          hiddenPackageIds: hiddenPackageIds,
          pulsePkgId: frame.delivered,
          pulseAmount: t,
          effectRow: frame.to[0],
          effectCol: frame.to[1],
          effectText: "DELIVERED " + frame.delivered + "!",
          effectColor: "#22c55e",
          effectProgress: t,
        });
      }

      if (t < 1) {
        window.requestAnimationFrame(tick);
      } else {
        idx += 1;
        if (idx < frames.length) {
          startTime = now;
          window.requestAnimationFrame(tick);
        } else {
          drawFinalState(imgs);
        }
      }
    }

    window.requestAnimationFrame(tick);
  }

  loadImages(SPRITES)
    .then((imgs) => {
      playAnimation(imgs);
    })
    .catch((err) => {
      showError("Failed to render warehouse canvas: " + String(err));
    });
})();
</script>
</body>
</html>
"""


def render_canvas_html(
    payload: Dict[str, Any],
    sprites: Optional[Dict[str, str]] = None,
    display_scale: float = DEFAULT_DISPLAY_SCALE,
) -> str:
    """Return the complete self-contained HTML string for the warehouse Canvas."""
    sprite_map = sprites if sprites is not None else load_sprite_data_uris()
    payload_json = json.dumps(payload).replace("</", "<\\/")
    sprites_json = json.dumps(sprite_map).replace("</", "<\\/")

    return (
        _CANVAS_HTML_TEMPLATE
        .replace("__PAYLOAD_JSON__", payload_json)
        .replace("__SPRITES_JSON__", sprites_json)
        .replace("__AXIS_LEFT__", str(AXIS_LEFT))
        .replace("__AXIS_TOP__", str(AXIS_TOP))
        .replace("__PAD_RIGHT__", str(PAD_RIGHT))
        .replace("__PAD_BOTTOM__", str(PAD_BOTTOM))
        .replace("__DISPLAY_SCALE__", str(display_scale))
    )


def render_warehouse_canvas(
    agent: AutonomousDeliveryAgent,
    facing: str = "DOWN",
    animation: Optional[Dict[str, Any]] = None,
    display_scale: float = DEFAULT_DISPLAY_SCALE,
) -> Dict[str, Any]:
    """Build the payload and mount the HTML5 Canvas inside Streamlit.

    Returns the serialized payload dict so callers/tests can inspect what was
    sent to the renderer.
    """
    payload = build_render_payload(agent, facing=facing, animation=animation)
    html_doc = render_canvas_html(payload, display_scale=display_scale)

    logical_h = AXIS_TOP + agent.warehouse.rows * TILE_SIZE + PAD_BOTTOM
    display_h = int(round(logical_h * display_scale))
    # Extra vertical allowance covers top bar, dark frame padding, pixel shadow, and legend.
    st.iframe(html_doc, width="stretch", height=display_h + 104)
    return payload


# =============================================================================
# Stage 5.2: Bidirectional Fullscreen 4:3 Game Component (st.components.v2)
# =============================================================================

_GAME_V2_HTML = """
<div class="ada-shell">
  <div class="ada-topbar">
    <div class="ada-brand">
      <span class="ada-title">AUTONOMOUS DELIVERY AGENT</span>
      <span class="ada-sub" id="hud-level-sub">LEVEL 1 &middot; 12&times;9 WAREHOUSE</span>
    </div>
    <div class="ada-hud-pills">
      <span class="ada-pill" id="hud-meta" hidden></span>
      <span class="ada-pill" id="hud-deliveries">DELIV 0/2</span>
      <span class="ada-pill" id="hud-steps">STEPS 0</span>
      <span class="ada-pill" id="hud-pos">POS (0,0)</span>
      <span class="ada-pill ada-status" id="hud-status">IDLE</span>
    </div>
  </div>

  <div class="ada-levelbar" id="ada-levelbar">
    <button type="button" class="ada-lvl-btn" data-level="level_1">L1</button>
    <button type="button" class="ada-lvl-btn" data-level="level_2">L2</button>
    <button type="button" class="ada-lvl-btn" data-level="level_3">L3</button>
    <button type="button" class="ada-lvl-btn ada-lvl-random" data-level="random">RANDOM</button>
    <span class="ada-seed-badge" id="hud-seed" hidden></span>
  </div>

  <div class="ada-main">
    <div class="ada-stage">
      <canvas id="ada-canvas"></canvas>
      <div class="ada-complete-overlay" id="ada-complete" hidden>
        <div class="ada-complete-card">
          <div class="ada-complete-title" id="ada-complete-title">LEVEL COMPLETED!</div>
          <div class="ada-complete-sub" id="ada-complete-sub">Every package planned and delivered cleanly.</div>
          <div class="ada-complete-stats" id="ada-complete-stats"></div>
          <div class="ada-complete-actions" id="ada-complete-actions"></div>
        </div>
      </div>
    </div>

    <div class="ada-rail">
      <div class="ada-panel">
        <div class="ada-label">MISSIONS (CLICK TO DELIVER)</div>
        <div class="ada-pkg-buttons" id="ada-pkg-buttons"></div>
        <div class="ada-cargo" id="ada-cargo">CARGO: EMPTY</div>
      </div>

      <div class="ada-panel">
        <div class="ada-label">CONTROLS</div>
        <div class="ada-ctrl-grid">
          <button type="button" class="ada-btn" id="btn-step">STEP</button>
          <button type="button" class="ada-btn" id="btn-pause">PAUSE</button>
          <button type="button" class="ada-btn ada-btn-danger ada-span2" id="btn-reset">RESET</button>
        </div>
      </div>

      <div class="ada-panel ada-ticker-panel">
        <div class="ada-label">STATUS</div>
        <div class="ada-ticker" id="ada-ticker">Click any waiting package to deliver.</div>
      </div>

      <div class="ada-panel ada-legend-panel">
        <div class="ada-label">LEGEND</div>
        <div class="ada-legend" id="ada-legend"></div>
      </div>
    </div>
  </div>
</div>
"""

_GAME_V2_CSS = """
:host, * {
  box-sizing: border-box;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
.ada-shell {
  width: 100%;
  max-width: 1120px;
  aspect-ratio: 4 / 3;
  min-height: 520px;
  margin: 0 auto;
  background: #0b1120;
  border: 3px solid #334155;
  border-radius: 8px;
  box-shadow: 5px 5px 0 #020617;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  color: #e2e8f0;
  overflow: hidden;
}
.ada-topbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px 12px;
  padding: 8px 12px;
  background: #0f172a;
  border: 2px solid #334155;
  border-radius: 5px;
  flex-shrink: 0;
}
.ada-brand {
  display: flex;
  flex-direction: column;
  gap: 1px;
}
.ada-title {
  font-size: 16px;
  font-weight: 800;
  letter-spacing: 0.06em;
  color: #f8fafc;
}
.ada-sub {
  font-size: 10.5px;
  color: #94a3b8;
  letter-spacing: 0.05em;
}
.ada-hud-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.ada-pill {
  font-size: 11px;
  font-weight: 700;
  padding: 4px 8px;
  background: #1e293b;
  border: 2px solid #475569;
  border-radius: 4px;
  color: #f1f5f9;
  white-space: nowrap;
}
.ada-status.is-carrying { background: #172554; border-color: #38bdf8; color: #bae6fd; }
.ada-status.is-paused { background: #422006; border-color: #f59e0b; color: #fef3c7; }
.ada-status.is-done { background: #052e16; border-color: #22c55e; color: #bbf7d0; }
.ada-status.is-failed { background: #450a0a; border-color: #ef4444; color: #fecaca; }
.ada-status.is-ready { background: #0c4a6e; border-color: #38bdf8; color: #e0f2fe; }
.ada-levelbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  padding: 5px 8px;
  background: #0f172a;
  border: 2px solid #334155;
  border-radius: 5px;
  flex-shrink: 0;
}
.ada-lvl-btn {
  appearance: none;
  cursor: pointer;
  padding: 4px 10px;
  font-size: 11px;
  font-weight: 800;
  letter-spacing: 0.04em;
  background: #1e293b;
  color: #cbd5e1;
  border: 2px solid #475569;
  border-radius: 4px;
}
.ada-lvl-btn:hover { background: #334155; color: #f8fafc; }
.ada-lvl-btn.is-active { background: #1d4ed8; border-color: #93c5fd; color: #ffffff; }
.ada-lvl-btn.is-cleared { border-color: #22c55e; color: #bbf7d0; }
.ada-lvl-random { margin-left: auto; border-color: #a855f7; color: #e9d5ff; }
.ada-lvl-random.is-active { background: #6d28d9; border-color: #d8b4fe; color: #ffffff; }
.ada-seed-badge {
  font-size: 10.5px;
  font-weight: 700;
  padding: 3px 8px;
  border-radius: 3px;
  background: #1e1b4b;
  border: 1px solid #818cf8;
  color: #e0e7ff;
}
.ada-complete-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  justify-content: center;
}
.ada-complete-actions .ada-btn {
  width: auto;
  min-width: 132px;
}
.ada-pkg-dot {
  display: inline-block;
  width: 9px;
  height: 9px;
  border-radius: 2px;
  margin-right: 6px;
  border: 1px solid rgba(255,255,255,0.4);
  vertical-align: middle;
}
.ada-main {
  flex: 1 1 auto;
  min-height: 0;
  display: flex;
  gap: 12px;
  align-items: stretch;
}
.ada-stage {
  position: relative;
  flex: 1 1 0;
  min-width: 0;
  min-height: 0;
  background: #0f172a;
  border: 2px solid #334155;
  border-radius: 5px;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 8px;
  overflow: hidden;
}
canvas#ada-canvas {
  display: block;
  max-width: 100%;
  max-height: 100%;
  width: auto;
  height: auto;
  image-rendering: pixelated;
  image-rendering: crisp-edges;
}
.ada-complete-overlay {
  position: absolute;
  inset: 0;
  background: rgba(2, 6, 23, 0.78);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 16px;
}
.ada-complete-overlay[hidden] {
  display: none;
}
.ada-complete-card {
  background: #052e16;
  border: 3px solid #22c55e;
  border-radius: 6px;
  box-shadow: 5px 5px 0 #020617;
  padding: 20px 24px;
  text-align: center;
  max-width: 360px;
  width: 100%;
}
.ada-complete-title {
  font-size: 18px;
  font-weight: 800;
  letter-spacing: 0.05em;
  color: #86efac;
  margin-bottom: 6px;
}
.ada-complete-sub {
  font-size: 12px;
  color: #dcfce7;
  margin-bottom: 12px;
}
.ada-complete-stats {
  font-size: 12px;
  font-weight: 700;
  color: #ffffff;
  margin-bottom: 14px;
}
.ada-rail {
  width: 248px;
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-height: 0;
}
.ada-panel {
  background: #0f172a;
  border: 2px solid #334155;
  border-radius: 5px;
  padding: 10px;
}
.ada-label {
  font-size: 10px;
  font-weight: 800;
  letter-spacing: 0.08em;
  color: #94a3b8;
  margin-bottom: 7px;
}
.ada-pkg-buttons {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.ada-btn {
  appearance: none;
  cursor: pointer;
  width: 100%;
  padding: 8px 10px;
  background: #1e293b;
  color: #f8fafc;
  border: 2px solid #475569;
  border-radius: 4px;
  box-shadow: 2px 2px 0 #020617;
  font-size: 11.5px;
  font-weight: 800;
  letter-spacing: 0.03em;
  text-align: center;
  transition: transform 0.06s ease, background 0.1s ease;
}
.ada-btn:hover:not(:disabled) {
  background: #334155;
  border-color: #94a3b8;
}
.ada-btn:active:not(:disabled) {
  transform: translate(1px, 1px);
  box-shadow: 1px 1px 0 #020617;
}
.ada-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
  box-shadow: none;
}
.ada-btn-primary {
  background: #16a34a;
  border-color: #86efac;
  color: #052e16;
}
.ada-btn-primary:hover:not(:disabled) {
  background: #22c55e;
}
.ada-btn-pkg {
  display: flex;
  justify-content: space-between;
  align-items: center;
  text-align: left;
  background: #422006;
  border-color: #f59e0b;
  color: #fef3c7;
}
.ada-btn-pkg:hover:not(:disabled) {
  background: #78350f;
  border-color: #fde68a;
}
.ada-btn-pkg.is-carried {
  background: #172554;
  border-color: #38bdf8;
  color: #bae6fd;
}
.ada-btn-pkg.is-delivered {
  background: #052e16;
  border-color: #22c55e;
  color: #bbf7d0;
  opacity: 0.85;
}
.ada-btn-danger {
  background: #1e293b;
  border-color: #64748b;
  color: #fecaca;
}
.ada-btn-danger:hover:not(:disabled) {
  background: #450a0a;
  border-color: #ef4444;
}
.ada-cargo {
  margin-top: 8px;
  padding: 5px 7px;
  font-size: 10.5px;
  font-weight: 800;
  border-radius: 3px;
  background: #1e293b;
  border: 1px solid #334155;
  color: #cbd5e1;
  text-align: center;
}
.ada-cargo.is-carrying {
  background: #172554;
  border-color: #38bdf8;
  color: #bae6fd;
}
.ada-ctrl-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}
.ada-span2 {
  grid-column: span 2;
}
.ada-ticker-panel {
  flex: 1 1 auto;
  min-height: 54px;
  display: flex;
  flex-direction: column;
}
.ada-ticker {
  font-size: 11px;
  line-height: 1.4;
  color: #cbd5e1;
  word-break: break-word;
}
.ada-legend {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 4px 6px;
  font-size: 9.5px;
  color: #cbd5e1;
}
.ada-legend span {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  white-space: nowrap;
}
.ada-legend i {
  display: inline-block;
  width: 9px;
  height: 9px;
  border-radius: 2px;
  border: 1px solid rgba(255,255,255,0.3);
}
@media (max-width: 820px) {
  .ada-shell {
    aspect-ratio: auto;
    min-height: 0;
  }
  .ada-main {
    flex-direction: column;
  }
  .ada-stage {
    min-height: 320px;
  }
  .ada-rail {
    width: 100%;
  }
  .ada-pkg-buttons {
    flex-direction: row;
  }
}
"""

_GAME_V2_JS = """
export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  if (!data || !data.payload) return;

  const PAYLOAD = data.payload;
  const LEVEL = PAYLOAD.level || {
    level_id: "level_1", name: "Warehouse", number: 1, mode: "campaign",
    difficulty: "Standard", package_count: (PAYLOAD.packages || []).length,
    seed: null, next_level_id: null, completed_levels: [],
  };
  const SPRITES = data.sprites || {};
  const FEEDBACK = data.feedback || "Click any waiting package on the map or side rail to deliver.";
  const ALL_COMPLETED = Boolean(data.all_completed);
  const DELIVERIES_DISPLAY = data.deliveries_display || ("0 / " + (PAYLOAD.packages || []).length);
  const TOTAL_STEPS = Number(data.total_steps || 0);
  const AXIS_LEFT = data.axis_left || 28;
  const AXIS_TOP = data.axis_top || 24;
  const PAD_RIGHT = data.pad_right || 10;
  const PAD_BOTTOM = data.pad_bottom || 10;

  const TILE = PAYLOAD.grid.tile_size;
  const ROWS = PAYLOAD.grid.rows;
  const COLS = PAYLOAD.grid.cols;
  const LOGICAL_W = AXIS_LEFT + COLS * TILE + PAD_RIGHT;
  const LOGICAL_H = AXIS_TOP + ROWS * TILE + PAD_BOTTOM;

  const q = (sel) => parentElement.querySelector(sel);
  const canvas = q("#ada-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  // Cancel any previous animation frame before rendering the new state.
  if (parentElement.__adaRafId) {
    window.cancelAnimationFrame(parentElement.__adaRafId);
    parentElement.__adaRafId = null;
  }

  // Send strictly user-initiated commands back to Python (zero AI logic in JS).
  const sendCommand = (type, extra) => {
    const cmd = Object.assign({ type: type, seq: Date.now() + "-" + Math.random().toString(36).slice(2, 6) }, extra || {});
    setTriggerValue("command", cmd);
  };

  // HiDPI backing buffer matching exact square warehouse proportions.
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(LOGICAL_W * dpr) || canvas.height !== Math.round(LOGICAL_H * dpr)) {
    canvas.width = Math.round(LOGICAL_W * dpr);
    canvas.height = Math.round(LOGICAL_H * dpr);
  }
  canvas.style.aspectRatio = LOGICAL_W + " / " + LOGICAL_H;

  // Update dynamic level subtitle, metadata badges, and top-bar HUD pills.
  const levelSubEl = q("#hud-level-sub");
  if (levelSubEl) {
    const dimLabel = COLS + "\u00d7" + ROWS;
    if (LEVEL.mode === "random") {
      levelSubEl.textContent = "RANDOM CHALLENGE \u00b7 " + LEVEL.difficulty.toUpperCase() + " \u00b7 " + LEVEL.package_count + " PKG \u00b7 " + dimLabel;
    } else {
      const titlePart = (LEVEL.name || ("LEVEL " + (LEVEL.number || ""))).toUpperCase();
      levelSubEl.textContent = titlePart + " \u00b7 " + dimLabel;
    }
  }
  const metaEl = q("#hud-meta");
  if (metaEl) {
    if (LEVEL.mode === "random") {
      metaEl.hidden = false;
      metaEl.textContent = LEVEL.difficulty.toUpperCase() + " \u00b7 " + LEVEL.package_count + " PKG";
    } else {
      metaEl.hidden = false;
      metaEl.textContent = LEVEL.difficulty.toUpperCase();
    }
  }
  const seedEl = q("#hud-seed");
  if (seedEl) {
    if (LEVEL.mode === "random" && LEVEL.seed !== null && LEVEL.seed !== undefined) {
      seedEl.hidden = false;
      seedEl.textContent = "SEED #" + LEVEL.seed;
    } else {
      seedEl.hidden = true;
    }
  }
  const clearedSet = new Set(LEVEL.completed_levels || []);
  for (const lbtn of parentElement.querySelectorAll(".ada-lvl-btn")) {
    const lid = lbtn.getAttribute("data-level");
    lbtn.classList.toggle("is-active", lid === LEVEL.level_id);
    lbtn.classList.toggle("is-cleared", clearedSet.has(lid));
    lbtn.onclick = () => {
      if (lid === "random") sendCommand("new_random");
      else sendCommand("select_level", { level_id: lid });
    };
  }

  const statusEl = q("#hud-status");
  const carrying = PAYLOAD.robot && PAYLOAD.robot.carrying_package;
  const ms = PAYLOAD.mission_status || "IDLE";
  if (statusEl) {
    statusEl.className = "ada-pill ada-status";
    if (ALL_COMPLETED) {
      statusEl.textContent = "ALL DONE";
      statusEl.classList.add("is-done");
    } else if (carrying) {
      statusEl.textContent = "CARRYING " + carrying;
      statusEl.classList.add("is-carrying");
    } else if (ms === "PAUSED") {
      statusEl.textContent = "PAUSED";
      statusEl.classList.add("is-paused");
    } else if (ms === "FAILED") {
      statusEl.textContent = "FAILED";
      statusEl.classList.add("is-failed");
    } else if (ms === "READY") {
      statusEl.textContent = "READY";
      statusEl.classList.add("is-ready");
    } else {
      statusEl.textContent = ms;
    }
  }
  if (q("#hud-deliveries")) q("#hud-deliveries").textContent = "DELIV " + DELIVERIES_DISPLAY;
  if (q("#hud-steps")) q("#hud-steps").textContent = "STEPS " + TOTAL_STEPS;
  if (q("#hud-pos")) q("#hud-pos").textContent = "POS (" + PAYLOAD.robot.row + "," + PAYLOAD.robot.col + ")";

  const cargoEl = q("#ada-cargo");
  if (cargoEl) {
    cargoEl.textContent = carrying ? ("CARGO: CARRYING " + carrying) : "CARGO: EMPTY";
    cargoEl.className = carrying ? "ada-cargo is-carrying" : "ada-cargo";
  }
  if (q("#ada-ticker")) q("#ada-ticker").textContent = FEEDBACK;

  // Populate clickable in-game package mission buttons for arbitrary P1..Pn counts.
  const pkgContainer = q("#ada-pkg-buttons");
  if (pkgContainer) {
    pkgContainer.innerHTML = "";
    for (const pkg of PAYLOAD.packages) {
      const meta = pkg.color || { border: "#f59e0b", pill: "#422006", text: "#fef3c7" };
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ada-btn ada-btn-pkg";
      if (pkg.status === "WAITING") {
        btn.style.borderColor = meta.border;
      } else if (pkg.status === "CARRIED") {
        btn.classList.add("is-carried");
      } else if (pkg.status === "DELIVERED") {
        btn.classList.add("is-delivered");
      }
      btn.disabled = pkg.status !== "WAITING";
      btn.innerHTML = "<span><i class='ada-pkg-dot' style='background:" + meta.border + "'></i>" + pkg.id + "</span><span>" + pkg.status + "</span>";
      btn.onclick = () => sendCommand("deliver_package", { package_id: pkg.id });
      pkgContainer.appendChild(btn);
    }
  }

  // Dynamic legend reflecting all active packages.
  const legendEl = q("#ada-legend");
  if (legendEl) {
    const items = [
      ["#38bdf8", "Robot"],
      ["#64748b", "Obstacle"],
      ["#fbbf24", "Pickup Path"],
      ["#60a5fa", "Delivery Path"],
    ];
    for (const pkg of PAYLOAD.packages) {
      const meta = pkg.color || { border: "#22c55e" };
      items.push([meta.border, pkg.id + " Dest"]);
    }
    items.push(["#22c55e", "Delivered"]);
    legendEl.innerHTML = items
      .map(([col, txt]) => "<span><i style='background:" + col + "'></i>" + txt + "</span>")
      .join("");
  }

  // Wire integrated control buttons.
  const stepBtn = q("#btn-step");
  const pauseBtn = q("#btn-pause");
  const resetBtn = q("#btn-reset");
  const completeOverlay = q("#ada-complete");
  const completeTitle = q("#ada-complete-title");
  const completeSub = q("#ada-complete-sub");
  const completeStats = q("#ada-complete-stats");
  const completeActions = q("#ada-complete-actions");

  if (stepBtn) {
    const anyWaiting = PAYLOAD.packages.some((p) => p.status === "WAITING");
    stepBtn.disabled = ALL_COMPLETED || (!data.has_remaining_actions && !anyWaiting);
    stepBtn.onclick = () => sendCommand("step");
  }
  if (pauseBtn) {
    pauseBtn.disabled = ALL_COMPLETED || !data.can_pause;
    pauseBtn.onclick = () => sendCommand("pause");
  }
  if (resetBtn) {
    resetBtn.onclick = () => sendCommand("replay_level");
  }

  const updateCompleteOverlay = (show) => {
    if (!completeOverlay) return;
    if (show && ALL_COMPLETED) {
      if (LEVEL.mode === "random") {
        if (completeTitle) completeTitle.textContent = "CHALLENGE COMPLETED!";
        if (completeSub) completeSub.textContent = "Random " + LEVEL.difficulty + " challenge solved (Seed #" + LEVEL.seed + ").";
      } else if (LEVEL.next_level_id) {
        if (completeTitle) completeTitle.textContent = "LEVEL COMPLETED!";
        if (completeSub) completeSub.textContent = "Ready for the next warehouse level.";
      } else {
        if (completeTitle) completeTitle.textContent = "ALL DELIVERIES COMPLETED!";
        if (completeSub) completeSub.textContent = "You cleared the final campaign warehouse!";
      }
      if (completeStats) {
        completeStats.textContent = "DELIVERIES: " + DELIVERIES_DISPLAY + "  |  STEPS: " + TOTAL_STEPS;
      }
      if (completeActions) {
        completeActions.innerHTML = "";
        const makeBtn = (label, cls, cmdType, extra) => {
          const b = document.createElement("button");
          b.type = "button";
          b.className = "ada-btn " + cls;
          b.textContent = label;
          b.onclick = () => sendCommand(cmdType, extra);
          return b;
        };
        if (LEVEL.mode === "random") {
          completeActions.appendChild(makeBtn("NEW CHALLENGE", "ada-btn-primary", "new_random"));
          completeActions.appendChild(makeBtn("REPLAY SEED", "", "replay_level"));
        } else if (LEVEL.next_level_id) {
          completeActions.appendChild(makeBtn("NEXT LEVEL", "ada-btn-primary", "select_level", { level_id: LEVEL.next_level_id }));
          completeActions.appendChild(makeBtn("REPLAY LEVEL", "", "replay_level"));
        } else {
          completeActions.appendChild(makeBtn("RANDOM CHALLENGE", "ada-btn-primary", "new_random"));
          completeActions.appendChild(makeBtn("REPLAY LEVEL", "", "replay_level"));
        }
      }
      completeOverlay.hidden = false;
    } else {
      completeOverlay.hidden = true;
    }
  };

  // Hit-testing for clicking waiting packages directly on the Canvas.
  let hoverPkgId = null;
  const getGridCoord = (ev) => {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const lx = ((ev.clientX - rect.left) / rect.width) * LOGICAL_W;
    const ly = ((ev.clientY - rect.top) / rect.height) * LOGICAL_H;
    const col = Math.floor((lx - AXIS_LEFT) / TILE);
    const row = Math.floor((ly - AXIS_TOP) / TILE);
    if (row < 0 || row >= ROWS || col < 0 || col >= COLS) return null;
    return [row, col];
  };
  const findWaitingPackageAt = (coord) => {
    if (!coord) return null;
    for (const pkg of PAYLOAD.packages) {
      if (pkg.status === "WAITING" && pkg.position && pkg.position[0] === coord[0] && pkg.position[1] === coord[1]) {
        return pkg.id;
      }
    }
    return null;
  };

  canvas.onmousemove = (ev) => {
    const hit = findWaitingPackageAt(getGridCoord(ev));
    hoverPkgId = hit;
    canvas.style.cursor = hit ? "pointer" : "default";
  };
  canvas.onmouseleave = () => {
    hoverPkgId = null;
    canvas.style.cursor = "default";
  };
  canvas.onclick = (ev) => {
    const hit = findWaitingPackageAt(getGridCoord(ev));
    if (hit) {
      sendCommand("deliver_package", { package_id: hit });
    }
  };

  // Cache decoded sprite images across reruns so there is zero flicker.
  const ensureImages = () => {
    if (parentElement.__adaSpriteCache) {
      return Promise.resolve(parentElement.__adaSpriteCache);
    }
    const entries = Object.entries(SPRITES);
    const loaded = {};
    return Promise.all(
      entries.map(([key, uri]) => new Promise((resolve) => {
        const img = new Image();
        img.onload = () => { loaded[key] = img; resolve(); };
        img.onerror = () => { resolve(); };
        img.src = uri;
      }))
    ).then(() => {
      parentElement.__adaSpriteCache = loaded;
      return loaded;
    });
  };

  const cellX = (c) => AXIS_LEFT + c * TILE;
  const cellY = (r) => AXIS_TOP + r * TILE;

  const drawContained = (img, x, y, boxW, boxH, anchorBottom) => {
    if (!img) return;
    const iw = img.naturalWidth || img.width;
    const ih = img.naturalHeight || img.height;
    if (!iw || !ih) return;
    const scale = Math.min(boxW / iw, boxH / ih);
    const dw = iw * scale;
    const dh = ih * scale;
    const dx = x + (boxW - dw) / 2;
    const dy = anchorBottom ? (y + boxH - dh) : (y + (boxH - dh) / 2);
    ctx.drawImage(img, dx, dy, dw, dh);
  };

  const drawFloor = (imgs) => {
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const variant = (PAYLOAD.grid.floor[r] && PAYLOAD.grid.floor[r][c]) || "floor";
        const img = imgs[variant] || imgs.floor;
        const x = cellX(c), y = cellY(r);
        if (img) ctx.drawImage(img, x, y, TILE, TILE);
        else { ctx.fillStyle = (r + c) % 2 === 0 ? "#475569" : "#3f4c5e"; ctx.fillRect(x, y, TILE, TILE); }
        ctx.strokeStyle = "rgba(15, 23, 42, 0.25)";
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 0.5, TILE - 1, TILE - 1);
      }
    }
  };

  const drawAxes = () => {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let c = 0; c < COLS; c++) ctx.fillText(String(c), cellX(c) + TILE / 2, AXIS_TOP / 2);
    ctx.textAlign = "right";
    for (let r = 0; r < ROWS; r++) ctx.fillText(String(r), AXIS_LEFT - 7, cellY(r) + TILE / 2);
  };

  const drawRouteLeg = (coords, color, startCoord) => {
    if (!coords || coords.length === 0) return;
    ctx.save();
    const first = startCoord || coords[0];
    ctx.strokeStyle = "rgba(15, 23, 42, 0.72)";
    ctx.lineWidth = 6;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(cellX(first[1]) + TILE / 2, cellY(first[0]) + TILE / 2);
    for (const pt of coords) ctx.lineTo(cellX(pt[1]) + TILE / 2, cellY(pt[0]) + TILE / 2);
    ctx.stroke();

    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(cellX(first[1]) + TILE / 2, cellY(first[0]) + TILE / 2);
    for (const pt of coords) ctx.lineTo(cellX(pt[1]) + TILE / 2, cellY(pt[0]) + TILE / 2);
    ctx.stroke();

    ctx.setLineDash([]);
    for (const pt of coords) {
      const cx = cellX(pt[1]) + TILE / 2, cy = cellY(pt[0]) + TILE / 2;
      ctx.fillStyle = "rgba(15, 23, 42, 0.8)";
      ctx.beginPath(); ctx.arc(cx, cy, 4.4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(cx, cy, 3.0, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  };

  const drawEventEffect = (row, col, text, color, progress) => {
    if (!text || progress <= 0 || progress >= 1) return;
    const cx = cellX(col) + TILE / 2, cy = cellY(row) + TILE / 2;
    const alpha = Math.max(0, 1 - progress * 0.85);
    ctx.save();
    const half = 14 + progress * 24;
    ctx.strokeStyle = color;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = 3;
    ctx.strokeRect(Math.round(cx - half), Math.round(cy - half), Math.round(half * 2), Math.round(half * 2));
    const tagY = cellY(row) - 4 - progress * 18;
    ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    const boxW = Math.ceil(ctx.measureText(text).width + 10);
    const boxX = Math.max(AXIS_LEFT + 2, Math.min(LOGICAL_W - boxW - 2, Math.round(cx - boxW / 2)));
    const boxY = Math.max(2, Math.round(tagY - 12));
    ctx.fillStyle = "#0f172a"; ctx.fillRect(boxX, boxY, boxW, 15);
    ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.strokeRect(boxX, boxY, boxW, 15);
    ctx.fillStyle = "#f8fafc"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(text, boxX + boxW / 2, boxY + 8);
    ctx.restore();
  };

  const drawDestinations = (imgs, completedOverride, pulsePkgId, pulseAmount) => {
    for (const d of PAYLOAD.destinations || []) {
      const x = cellX(d.col), y = cellY(d.row);
      const isDone = completedOverride ? Boolean(completedOverride[d.id]) : d.completed;
      const meta = d.color || { border: "#22c55e", pill: "#15803d", text: "#f8fafc", sprite: "p1" };
      const key = isDone ? "delivery_completed" : (meta.sprite === "p2" ? "destination_p2" : "destination_p1");
      const img = imgs[key] || imgs.destination_p1;
      if (pulsePkgId === d.id && pulseAmount > 0) {
        ctx.save();
        const scale = 1 + 0.14 * Math.sin(pulseAmount * Math.PI);
        ctx.translate(x + TILE / 2, y + TILE / 2);
        ctx.scale(scale, scale);
        drawContained(img, -TILE / 2 + 2, -TILE / 2 + 2, TILE - 4, TILE - 4, false);
        ctx.restore();
      } else {
        drawContained(img, x + 2, y + 2, TILE - 4, TILE - 4, false);
      }
      if (!isDone) {
        ctx.save();
        ctx.strokeStyle = meta.border;
        ctx.lineWidth = 2;
        ctx.strokeRect(x + 3, y + 3, TILE - 6, TILE - 6);
        ctx.restore();
      }
      const tagBg = isDone ? "#166534" : meta.pill;
      ctx.fillStyle = tagBg;
      ctx.fillRect(x + TILE - 20, y + TILE - 13, 18, 11);
      ctx.fillStyle = meta.text || "#f8fafc";
      ctx.font = "700 9px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(d.id, x + TILE - 11, y + TILE - 7.2);
    }
  };

  const drawObstacles = (imgs) => {
    for (const ob of PAYLOAD.grid.obstacles) {
      const x = cellX(ob.col), y = cellY(ob.row);
      ctx.fillStyle = "rgba(15, 23, 42, 0.28)";
      ctx.fillRect(x + 2, y + TILE - 5, TILE - 4, 4);
      drawContained(imgs[ob.tile] || imgs.crate, x, y, TILE, TILE, false);
    }
  };

  const drawWaitingPackages = (imgs, hiddenIds) => {
    for (const pkg of PAYLOAD.packages) {
      if (pkg.status !== "WAITING" && !hiddenIds) continue;
      if (hiddenIds && hiddenIds.has(pkg.id)) continue;
      const pos = hiddenIds ? pkg.pickup : pkg.position;
      if (!pos) continue;
      const x = cellX(pos[1]), y = cellY(pos[0]);
      const meta = pkg.color || { border: "#f59e0b", pill: "#0f172a", text: "#fef3c7", sprite: "p1" };
      // Distinct clickable highlight outline on waiting packages
      ctx.save();
      ctx.strokeStyle = hoverPkgId === pkg.id ? "#fef08a" : meta.border;
      ctx.lineWidth = hoverPkgId === pkg.id ? 2.5 : 1.75;
      ctx.strokeRect(x + 3, y + 3, TILE - 6, TILE - 6);
      ctx.restore();
      ctx.fillStyle = "rgba(15, 23, 42, 0.32)";
      ctx.beginPath(); ctx.ellipse(x + TILE / 2, y + TILE - 8, 15, 5, 0, 0, Math.PI * 2); ctx.fill();
      drawContained(imgs[meta.sprite === "p2" ? "package_p2" : "package_p1"] || imgs.package_p1, x + 7, y + 6, TILE - 14, TILE - 14, true);
      ctx.fillStyle = meta.pill; ctx.fillRect(x + 3, y + 2, 20, 13);
      ctx.strokeStyle = meta.border; ctx.lineWidth = 1; ctx.strokeRect(x + 3, y + 2, 20, 13);
      ctx.fillStyle = meta.text || "#fef3c7"; ctx.font = "700 9px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(pkg.id, x + 13, y + 9);
    }
  };

  const drawRobot = (imgs, row, col, facing, carryingPkg, walkFrame, bouncePx) => {
    const x = cellX(col), y = cellY(row) - (bouncePx || 0);
    const frameIdx = ((walkFrame || 0) % 4) + 1;
    const dir = (facing || "DOWN").toLowerCase();
    ctx.fillStyle = "rgba(15, 23, 42, 0.34)";
    ctx.beginPath(); ctx.ellipse(cellX(col) + TILE / 2, cellY(row) + TILE - 6, 16, 5.5, 0, 0, Math.PI * 2); ctx.fill();
    if (carryingPkg) {
      if (dir === "left") {
        ctx.save(); ctx.translate(x + TILE, y); ctx.scale(-1, 1);
        drawContained(imgs.carry_right, 2, 0, TILE - 4, TILE - 4, true); ctx.restore();
      } else if (dir === "right") {
        drawContained(imgs.carry_right, x + 2, y, TILE - 4, TILE - 4, true);
      } else if (dir === "up") {
        drawContained(imgs.package_carried, x + 15, y - 6, TILE - 30, TILE - 30, false);
        drawContained(imgs["walk_up_" + frameIdx] || imgs.walk_up_1, x + 4, y + 4, TILE - 8, TILE - 8, true);
      } else {
        drawContained(imgs.carry_down, x + 2, y - 2, TILE - 4, TILE - 2, true);
      }
      ctx.fillStyle = "#1d4ed8"; ctx.fillRect(x + TILE / 2 - 12, y - 2, 24, 12);
      ctx.strokeStyle = "#bae6fd"; ctx.lineWidth = 1; ctx.strokeRect(x + TILE / 2 - 12, y - 2, 24, 12);
      ctx.fillStyle = "#ffffff"; ctx.font = "700 8px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(carryingPkg, x + TILE / 2, y + 4.5);
    } else {
      const safeDir = (dir === "up" || dir === "down" || dir === "left" || dir === "right") ? dir : "down";
      drawContained(imgs["walk_" + safeDir + "_" + frameIdx] || imgs.walk_down_1, x + 4, y + 2, TILE - 8, TILE - 6, true);
    }
  };

  const renderScene = (imgs, state) => {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, LOGICAL_W, LOGICAL_H);
    ctx.fillStyle = "#0f172a"; ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);
    drawAxes();
    drawFloor(imgs);
    drawDestinations(imgs, state.completedMap, state.pulsePkgId, state.pulseAmount);
    if (state.showRoute) {
      const pickupLeg = PAYLOAD.path.pickup_leg || [];
      const deliveryLeg = PAYLOAD.path.delivery_leg || [];
      if (pickupLeg.length > 0) drawRouteLeg(pickupLeg, "rgba(251, 191, 36, 0.88)", [state.robotRow, state.robotCol]);
      if (deliveryLeg.length > 0) {
        const start = pickupLeg.length > 0 ? pickupLeg[pickupLeg.length - 1] : [state.robotRow, state.robotCol];
        drawRouteLeg(deliveryLeg, "rgba(96, 165, 250, 0.9)", start);
      }
    }
    drawObstacles(imgs);
    drawWaitingPackages(imgs, state.hiddenPackageIds);
    drawRobot(imgs, state.robotRow, state.robotCol, state.facing, state.carryingPkg, state.walkFrame, state.bouncePx);
    if (state.effectText) {
      drawEventEffect(state.effectRow, state.effectCol, state.effectText, state.effectColor || "#fbbf24", state.effectProgress || 0);
    }
    if (state.showPausedOverlay) {
      ctx.save();
      const bw = 112, bh = 28;
      const bx = Math.round(AXIS_LEFT + (COLS * TILE - bw) / 2), by = AXIS_TOP + 10;
      ctx.fillStyle = "rgba(15, 23, 42, 0.92)"; ctx.fillRect(bx, by, bw, bh);
      ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2; ctx.strokeRect(bx, by, bw, bh);
      ctx.fillStyle = "#fef3c7"; ctx.font = "700 12px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("II  PAUSED", bx + bw / 2, by + bh / 2 + 0.5);
      ctx.restore();
    }
  };

  const drawFinalState = (imgs) => {
    const completedMap = {};
    for (const d of PAYLOAD.destinations) completedMap[d.id] = Boolean(d.completed);
    renderScene(imgs, {
      robotRow: PAYLOAD.robot.row,
      robotCol: PAYLOAD.robot.col,
      facing: PAYLOAD.robot.facing,
      carryingPkg: PAYLOAD.robot.carrying_package,
      walkFrame: 0, bouncePx: 0, showRoute: true,
      showPausedOverlay: PAYLOAD.mission_status === "PAUSED",
      completedMap: completedMap, hiddenPackageIds: null,
      pulsePkgId: null, pulseAmount: 0, effectText: null,
    });
    updateCompleteOverlay(true);
  };

  ensureImages().then((imgs) => {
    const anim = PAYLOAD.animation || { mode: "idle", frames: [], step_duration_ms: 150, token: 0 };
    const frames = anim.frames || [];
    const prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const isNewToken = anim.token > 0 && anim.token !== parentElement.__adaLastAnimToken;

    if (prefersReduced || anim.mode === "idle" || frames.length === 0 || !isNewToken) {
      drawFinalState(imgs);
      return;
    }

    parentElement.__adaLastAnimToken = anim.token;
    updateCompleteOverlay(false);

    const hiddenPackageIds = new Set();
    const completedMap = {};
    for (const p of PAYLOAD.packages) {
      if (p.status !== "WAITING") {
        const pickedInPlayback = frames.some((f) => f.event === "pickup" && f.carrying === p.id);
        if (!pickedInPlayback) hiddenPackageIds.add(p.id);
      }
    }
    for (const d of PAYLOAD.destinations) {
      const deliveredInPlayback = frames.some((f) => f.event === "deliver" && f.delivered === d.id);
      completedMap[d.id] = deliveredInPlayback ? false : Boolean(d.completed);
    }

    const stepMs = Math.max(80, anim.step_duration_ms || 150);
    let idx = 0, startTime = null;

    const tick = (now) => {
      if (startTime === null) startTime = now;
      const frame = frames[idx];
      const t = Math.min(1, (now - startTime) / stepMs);

      if (frame.event === "move") {
        renderScene(imgs, {
          robotRow: frame.from[0] + (frame.to[0] - frame.from[0]) * t,
          robotCol: frame.from[1] + (frame.to[1] - frame.from[1]) * t,
          facing: frame.facing, carryingPkg: frame.carrying,
          walkFrame: Math.floor(t * 4), bouncePx: 0, showRoute: false,
          showPausedOverlay: false, completedMap: completedMap,
          hiddenPackageIds: hiddenPackageIds, pulsePkgId: null, pulseAmount: 0,
        });
      } else if (frame.event === "pickup") {
        hiddenPackageIds.add(frame.carrying);
        renderScene(imgs, {
          robotRow: frame.to[0], robotCol: frame.to[1],
          facing: frame.facing, carryingPkg: frame.carrying,
          walkFrame: 0, bouncePx: Math.sin(t * Math.PI) * 6, showRoute: false,
          showPausedOverlay: false, completedMap: completedMap,
          hiddenPackageIds: hiddenPackageIds, pulsePkgId: null, pulseAmount: 0,
          effectRow: frame.to[0], effectCol: frame.to[1],
          effectText: "PICKED UP " + frame.carrying, effectColor: "#fbbf24", effectProgress: t,
        });
      } else if (frame.event === "deliver") {
        completedMap[frame.delivered] = true;
        renderScene(imgs, {
          robotRow: frame.to[0], robotCol: frame.to[1],
          facing: frame.facing, carryingPkg: null,
          walkFrame: 0, bouncePx: 0, showRoute: false,
          showPausedOverlay: false, completedMap: completedMap,
          hiddenPackageIds: hiddenPackageIds, pulsePkgId: frame.delivered, pulseAmount: t,
          effectRow: frame.to[0], effectCol: frame.to[1],
          effectText: "DELIVERED " + frame.delivered + "!", effectColor: "#22c55e", effectProgress: t,
        });
      }

      if (t < 1) {
        parentElement.__adaRafId = window.requestAnimationFrame(tick);
      } else {
        idx += 1;
        if (idx < frames.length) {
          startTime = now;
          parentElement.__adaRafId = window.requestAnimationFrame(tick);
        } else {
          parentElement.__adaRafId = null;
          drawFinalState(imgs);
        }
      }
    };

    parentElement.__adaRafId = window.requestAnimationFrame(tick);
  });

  return () => {
    if (parentElement.__adaRafId) {
      window.cancelAnimationFrame(parentElement.__adaRafId);
      parentElement.__adaRafId = null;
    }
  };
}
"""

_WAREHOUSE_GAME_COMPONENT = st.components.v2.component(
    "autonomous_delivery_warehouse_game",
    html=_GAME_V2_HTML,
    css=_GAME_V2_CSS,
    js=_GAME_V2_JS,
    isolate_styles=True,
)


def render_warehouse_game(
    agent: AutonomousDeliveryAgent,
    *,
    facing: str = "DOWN",
    animation: Optional[Dict[str, Any]] = None,
    feedback_text: str = "Click any waiting package on the map or side rail to deliver.",
    all_completed: bool = False,
    deliveries_display: Optional[str] = None,
    can_pause: bool = False,
    level_meta: Optional[Dict[str, Any]] = None,
    key: str = "warehouse_game",
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Mount the bidirectional 4:3 fullscreen-style game component in Streamlit.

    Returns ``(payload, command)`` where ``command`` is the latest trigger dict
    emitted by a real user click inside the game (or ``None`` if idle).
    """
    payload = build_render_payload(
        agent,
        facing=facing,
        animation=animation,
        level_meta=level_meta,
    )
    sprites = load_sprite_data_uris()
    total_pkgs = len(agent.warehouse.destinations)
    deliv_text = (
        deliveries_display
        if deliveries_display is not None
        else f"{len(agent.completed_deliveries)} / {total_pkgs}"
    )

    component_data = {
        "payload": payload,
        "sprites": sprites,
        "feedback": feedback_text,
        "all_completed": all_completed,
        "deliveries_display": deliv_text,
        "total_steps": agent.total_movement_steps,
        "has_remaining_actions": agent.has_remaining_actions,
        "can_pause": can_pause,
        "axis_left": AXIS_LEFT,
        "axis_top": AXIS_TOP,
        "pad_right": PAD_RIGHT,
        "pad_bottom": PAD_BOTTOM,
    }

    result = _WAREHOUSE_GAME_COMPONENT(
        key=key,
        data=component_data,
        on_command_change=lambda: None,
    )
    command = getattr(result, "command", None) if result is not None else None
    return payload, command

