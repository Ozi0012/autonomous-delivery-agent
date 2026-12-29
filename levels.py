"""Campaign level definitions and seeded Random Challenge generator (Stage 6.1).

Uses only Python's standard library together with the existing ``Warehouse``
model and ``planner.bfs_shortest_path()`` — no duplicate pathfinding logic.
All predefined and generated levels use a 12-column x 9-row (exact 4:3) grid.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from environment import Position, Warehouse
from planner import bfs_shortest_path

# Approved Stage 6 warehouse grid dimensions (12 cols x 9 rows = exact 4:3 ratio)
LEVEL_COLS = 12
LEVEL_ROWS = 9

# Random Challenge configuration
DIFFICULTIES: Tuple[str, ...] = ("Easy", "Medium", "Hard")
PACKAGE_COUNTS: Tuple[int, ...] = (2, 3, 4)
DIFFICULTY_OBSTACLE_RANGES: Dict[str, Tuple[int, int]] = {
    "Easy": (12, 18),
    "Medium": (20, 26),
    "Hard": (28, 34),
}
DEFAULT_MAX_ATTEMPTS = 100


@dataclass(frozen=True)
class LevelDefinition:
    """Immutable description of a playable 12x9 warehouse level.

    Attributes:
        level_id: Stable identifier (``level_1``, ``level_2``, ``level_3``, or ``random``).
        name: Human-readable level title.
        mode: Either ``"campaign"`` or ``"random"``.
        difficulty: Difficulty label (``"Easy"``, ``"Medium"``, or ``"Hard"``).
        package_count: Number of packages in the level.
        seed: Reproducible integer seed for Random Challenges, or ``None`` for campaign.
        rows: Grid row count (9).
        cols: Grid column count (12).
        robot_start: Robot starting ``(row, col)`` coordinate.
        packages: Mapping of package ID (``P1``..``Pn``) to pickup coordinate.
        destinations: Mapping of package ID (``P1``..``Pn``) to destination coordinate.
        obstacles: Frozen set of blocked obstacle coordinates.
    """

    level_id: str
    name: str
    mode: str
    difficulty: str
    package_count: int
    seed: Optional[int]
    rows: int
    cols: int
    robot_start: Position
    packages: Dict[str, Position]
    destinations: Dict[str, Position]
    obstacles: FrozenSet[Position]

    def create_warehouse(self) -> Warehouse:
        """Instantiate a fresh, independent ``Warehouse`` for this level."""
        return Warehouse(
            rows=self.rows,
            cols=self.cols,
            robot_start=self.robot_start,
            packages=dict(self.packages),
            destinations=dict(self.destinations),
            obstacles=set(self.obstacles),
        )


def validate_level_solvability(warehouse: Warehouse) -> Tuple[bool, str]:
    """Verify every package pickup and destination is reachable via BFS.

    Because the robot starts at ``warehouse.robot_start``, verifying that every
    pickup and every destination is connected to ``robot_start`` guarantees that
    all packages can be picked up and delivered in any sequential order.
    """
    start = warehouse.robot_position

    for pkg_id in sorted(warehouse.packages.keys()):
        pickup_pos = warehouse.packages[pkg_id]
        dest_pos = warehouse.destinations[pkg_id]

        to_pickup = bfs_shortest_path(warehouse, start, pickup_pos)
        if not to_pickup.found:
            return False, f"Package '{pkg_id}' at {pickup_pos} is unreachable from {start}."

        to_dest = bfs_shortest_path(warehouse, start, dest_pos)
        if not to_dest.found:
            return (
                False,
                f"Destination {dest_pos} for package '{pkg_id}' is unreachable from {start}.",
            )

    return True, ""


# =============================================================================
# Predefined 12x9 Campaign Levels
# =============================================================================

LEVEL_1_TRAINING = LevelDefinition(
    level_id="level_1",
    name="Level 1 — Training",
    mode="campaign",
    difficulty="Easy",
    package_count=2,
    seed=None,
    rows=LEVEL_ROWS,
    cols=LEVEL_COLS,
    robot_start=(0, 0),
    packages={
        "P1": (2, 10),
        "P2": (6, 2),
    },
    destinations={
        "P1": (7, 10),
        "P2": (1, 6),
    },
    obstacles=frozenset(
        {
            (1, 3), (2, 3), (3, 3),
            (5, 3), (6, 3),
            (2, 7), (3, 7),
            (4, 6), (4, 7), (4, 8),
            (6, 6), (6, 7),
            (3, 9), (4, 9),
        }
    ),
)

LEVEL_2_ADVANCED = LevelDefinition(
    level_id="level_2",
    name="Level 2 — Advanced",
    mode="campaign",
    difficulty="Medium",
    package_count=3,
    seed=None,
    rows=LEVEL_ROWS,
    cols=LEVEL_COLS,
    robot_start=(0, 0),
    packages={
        "P1": (1, 10),
        "P2": (7, 2),
        "P3": (4, 5),
    },
    destinations={
        "P1": (7, 10),
        "P2": (1, 5),
        "P3": (8, 0),
    },
    obstacles=frozenset(
        {
            (1, 2), (2, 2), (3, 2),
            (5, 1), (5, 2), (5, 3),
            (1, 4), (2, 4),
            (3, 5), (3, 6), (3, 7),
            (5, 6), (6, 6), (7, 6),
            (1, 8), (2, 8), (3, 8),
            (5, 9), (6, 9),
            (7, 4), (7, 8),
        }
    ),
)

LEVEL_3_EXPERT = LevelDefinition(
    level_id="level_3",
    name="Level 3 — Expert",
    mode="campaign",
    difficulty="Hard",
    package_count=4,
    seed=None,
    rows=LEVEL_ROWS,
    cols=LEVEL_COLS,
    robot_start=(0, 0),
    packages={
        "P1": (0, 11),
        "P2": (8, 1),
        "P3": (4, 6),
        "P4": (6, 10),
    },
    destinations={
        "P1": (8, 11),
        "P2": (0, 6),
        "P3": (8, 5),
        "P4": (2, 2),
    },
    obstacles=frozenset(
        {
            (0, 3), (1, 3), (2, 3), (3, 3),
            (1, 5), (2, 5), (3, 5),
            (1, 8), (2, 8), (3, 8),
            (3, 10), (4, 10),
            (5, 1), (5, 2), (5, 3),
            (5, 5), (5, 7), (5, 8),
            (6, 3), (7, 3),
            (6, 7), (7, 7),
            (6, 9), (7, 9),
            (2, 0), (3, 1),
        }
    ),
)

CAMPAIGN_LEVELS: Tuple[LevelDefinition, ...] = (
    LEVEL_1_TRAINING,
    LEVEL_2_ADVANCED,
    LEVEL_3_EXPERT,
)

CAMPAIGN_LEVEL_MAP: Dict[str, LevelDefinition] = {
    level.level_id: level for level in CAMPAIGN_LEVELS
}


def get_campaign_level(level_id: str) -> LevelDefinition:
    """Return a predefined campaign ``LevelDefinition`` by ID."""
    if level_id not in CAMPAIGN_LEVEL_MAP:
        raise ValueError(f"Unknown campaign level ID: '{level_id}'.")
    return CAMPAIGN_LEVEL_MAP[level_id]


def get_next_campaign_level_id(level_id: str) -> Optional[str]:
    """Return the next campaign level ID after ``level_id``, or ``None`` at the end."""
    ids = [level.level_id for level in CAMPAIGN_LEVELS]
    if level_id not in ids:
        return None
    idx = ids.index(level_id)
    if idx + 1 >= len(ids):
        return None
    return ids[idx + 1]


# =============================================================================
# Seeded Random Challenge Generator
# =============================================================================


def generate_random_level(
    seed: Optional[int] = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> LevelDefinition:
    """Generate a reproducible, BFS-validated 12x9 Random Challenge level.

    Every call with ``seed=None`` selects a fresh integer seed using
    ``random.SystemRandom``. Supplying the same integer ``seed`` always
    reproduces the exact same difficulty, package count, obstacles, pickups,
    and destinations without mutating Python's global ``random`` state.
    """
    if max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer.")

    chosen_seed = (
        random.SystemRandom().randint(100_000, 999_999)
        if seed is None
        else int(seed)
    )

    all_cells: List[Position] = [
        (r, c) for r in range(LEVEL_ROWS) for c in range(LEVEL_COLS)
    ]

    for attempt in range(max_attempts):
        # Deterministic per-attempt RNG derived strictly from chosen_seed.
        rng = random.Random(f"{chosen_seed}:{attempt}")

        difficulty = rng.choice(DIFFICULTIES)
        package_count = rng.choice(PACKAGE_COUNTS)
        obs_min, obs_max = DIFFICULTY_OBSTACLE_RANGES[difficulty]
        obstacle_count = rng.randint(obs_min, obs_max)

        pool = list(all_cells)
        rng.shuffle(pool)

        # Allocate unique, non-overlapping tiles for robot, pickups, destinations, obstacles.
        robot_start = pool[0]
        cursor = 1

        packages: Dict[str, Position] = {}
        for i in range(1, package_count + 1):
            packages[f"P{i}"] = pool[cursor]
            cursor += 1

        destinations: Dict[str, Position] = {}
        for i in range(1, package_count + 1):
            destinations[f"P{i}"] = pool[cursor]
            cursor += 1

        obstacles: Set[Position] = set(pool[cursor:cursor + obstacle_count])

        candidate = Warehouse(
            rows=LEVEL_ROWS,
            cols=LEVEL_COLS,
            robot_start=robot_start,
            packages=packages,
            destinations=destinations,
            obstacles=obstacles,
        )

        is_solvable, _reason = validate_level_solvability(candidate)
        if is_solvable:
            return LevelDefinition(
                level_id="random",
                name=f"Random Challenge ({difficulty})",
                mode="random",
                difficulty=difficulty,
                package_count=package_count,
                seed=chosen_seed,
                rows=LEVEL_ROWS,
                cols=LEVEL_COLS,
                robot_start=robot_start,
                packages=packages,
                destinations=destinations,
                obstacles=frozenset(obstacles),
            )

    raise RuntimeError(
        f"Failed to generate a solvable Random Challenge for seed {chosen_seed} "
        f"after {max_attempts} attempts."
    )
