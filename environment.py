"""Warehouse environment model for the Autonomous Delivery Agent project.

This module defines a reusable 10x10 grid-based warehouse representation using
only Python's standard library. Positions use 0-indexed ``(row, col)`` tuples
where ``(0, 0)`` is the top-left corner, rows increase downward, and columns
increase rightward.

It is designed to be imported by future modules such as ``planner.py``,
``agent.py``, and ``app.py`` without running any side effects on import.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Set, Tuple

# Type alias for a grid coordinate: (row, col)
Position = Tuple[int, int]

# Default warehouse dimensions
DEFAULT_ROWS = 10
DEFAULT_COLS = 10

# Tile type symbols
EMPTY = "."
OBSTACLE = "#"
ROBOT = "R"
PACKAGE = "P"
DESTINATION = "D"

TILE_DESCRIPTIONS: Dict[str, str] = {
    EMPTY: "Empty floor",
    OBSTACLE: "Obstacle",
    ROBOT: "Robot",
    PACKAGE: "Package pickup location",
    DESTINATION: "Delivery destination",
}

# Allowed cardinal movement directions: up, down, left, right
DIRECTIONS: Tuple[Position, ...] = (
    (-1, 0),  # Up
    (1, 0),   # Down
    (0, -1),  # Left
    (0, 1),   # Right
)

# Default 10x10 warehouse layout
DEFAULT_ROBOT_START: Position = (0, 0)

DEFAULT_PACKAGES: Dict[str, Position] = {
    "P1": (2, 8),
    "P2": (7, 1),
}

DEFAULT_DESTINATIONS: Dict[str, Position] = {
    "P1": (8, 8),
    "P2": (1, 5),
}

DEFAULT_OBSTACLES: Set[Position] = {
    # Upper shelving
    (0, 3), (1, 3),
    (2, 1), (3, 1),
    (3, 3), (3, 4), (3, 5),
    (2, 7), (3, 7),
    # Lower shelving
    (5, 2), (6, 2),
    (5, 5), (5, 6), (5, 7),
    (7, 4), (8, 4),
    (8, 7),
}


class Warehouse:
    """Represents a 2D grid warehouse with a robot, packages, destinations, and obstacles.

    Attributes:
        rows: Number of rows in the grid (default 10).
        cols: Number of columns in the grid (default 10).
        robot_start: Initial ``(row, col)`` position of the robot.
        robot_position: Current ``(row, col)`` position of the robot.
        packages: Mapping of package ID to its pickup ``(row, col)`` position.
        destinations: Mapping of package ID to its delivery ``(row, col)`` position.
        obstacles: Set of blocked ``(row, col)`` obstacle positions.
    """

    def __init__(
        self,
        rows: int = DEFAULT_ROWS,
        cols: int = DEFAULT_COLS,
        robot_start: Optional[Position] = None,
        packages: Optional[Mapping[str, Position]] = None,
        destinations: Optional[Mapping[str, Position]] = None,
        obstacles: Optional[Iterable[Position]] = None,
    ) -> None:
        """Initialize the warehouse layout.

        If optional layout arguments are omitted, the default 10x10 warehouse
        layout with one robot, two packages, two corresponding destinations,
        and obstacle shelves is loaded. Copies of all collections are stored
        so changes to one ``Warehouse`` instance never affect the defaults.
        """
        self.rows: int = rows
        self.cols: int = cols

        self.robot_start: Position = (
            DEFAULT_ROBOT_START if robot_start is None else tuple(robot_start)
        )
        self.robot_position: Position = self.robot_start

        self._initial_packages: Dict[str, Position] = (
            dict(DEFAULT_PACKAGES)
            if packages is None
            else {pkg_id: tuple(pos) for pkg_id, pos in packages.items()}
        )
        self.packages: Dict[str, Position] = dict(self._initial_packages)

        self.destinations: Dict[str, Position] = (
            dict(DEFAULT_DESTINATIONS)
            if destinations is None
            else {pkg_id: tuple(pos) for pkg_id, pos in destinations.items()}
        )

        self.obstacles: Set[Position] = (
            set(DEFAULT_OBSTACLES)
            if obstacles is None
            else {tuple(pos) for pos in obstacles}
        )

        self._validate_layout()

    def _validate_layout(self) -> None:
        """Validate dimensions, bounds, matching package/destination IDs, and conflicts."""
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("Grid dimensions must be positive integers.")

        # Ensure all obstacles are inside the grid.
        for obstacle in self.obstacles:
            if not self.is_within_bounds(obstacle):
                raise ValueError(f"Obstacle position {obstacle} is outside the grid.")

        # Ensure robot start is valid and unobstructed.
        if not self.is_within_bounds(self.robot_start):
            raise ValueError(
                f"Robot start position {self.robot_start} is outside the grid."
            )
        if self.robot_start in self.obstacles:
            raise ValueError(
                f"Robot start position {self.robot_start} overlaps an obstacle."
            )

        # Ensure every package has a corresponding destination.
        if set(self.packages.keys()) != set(self.destinations.keys()):
            raise ValueError(
                "Package IDs and destination IDs must match exactly."
            )

        # Ensure package and destination positions are valid and unobstructed.
        occupied_markers: Dict[Position, str] = {self.robot_start: "robot start"}

        for pkg_id, pos in self.packages.items():
            if not self.is_within_bounds(pos):
                raise ValueError(
                    f"Package '{pkg_id}' position {pos} is outside the grid."
                )
            if pos in self.obstacles:
                raise ValueError(
                    f"Package '{pkg_id}' position {pos} overlaps an obstacle."
                )
            if pos in occupied_markers:
                raise ValueError(
                    f"Package '{pkg_id}' position {pos} overlaps {occupied_markers[pos]}."
                )
            occupied_markers[pos] = f"package '{pkg_id}'"

        for pkg_id, pos in self.destinations.items():
            if not self.is_within_bounds(pos):
                raise ValueError(
                    f"Destination '{pkg_id}' position {pos} is outside the grid."
                )
            if pos in self.obstacles:
                raise ValueError(
                    f"Destination '{pkg_id}' position {pos} overlaps an obstacle."
                )
            if pos in occupied_markers:
                raise ValueError(
                    f"Destination '{pkg_id}' position {pos} overlaps {occupied_markers[pos]}."
                )
            occupied_markers[pos] = f"destination '{pkg_id}'"

    def is_within_bounds(self, position: Position) -> bool:
        """Return ``True`` if ``position`` lies inside the grid boundaries."""
        row, col = position
        return 0 <= row < self.rows and 0 <= col < self.cols

    def is_blocked(self, position: Position) -> bool:
        """Return ``True`` if ``position`` is outside the grid or holds an obstacle."""
        return not self.is_within_bounds(position) or position in self.obstacles

    def get_valid_neighbors(self, position: Position) -> List[Position]:
        """Return walkable neighboring positions (up, down, left, right).

        Only orthogonal neighbors that are inside the grid and not blocked by
        obstacles are returned. Raises ``ValueError`` if ``position`` itself is
        outside the grid.
        """
        if not self.is_within_bounds(position):
            raise ValueError(f"Position {position} is outside the grid.")

        row, col = position
        neighbors: List[Position] = []
        for d_row, d_col in DIRECTIONS:
            candidate = (row + d_row, col + d_col)
            if not self.is_blocked(candidate):
                neighbors.append(candidate)
        return neighbors

    def get_grid(self) -> List[List[str]]:
        """Build and return the current environment state as a 2D list of tile symbols.

        Overlay priority (from lowest to highest) is: empty floor, obstacle,
        delivery destination, package pickup location, and robot.
        """
        grid: List[List[str]] = [
            [EMPTY for _ in range(self.cols)] for _ in range(self.rows)
        ]

        for row, col in self.obstacles:
            grid[row][col] = OBSTACLE

        for row, col in self.destinations.values():
            grid[row][col] = DESTINATION

        for row, col in self.packages.values():
            grid[row][col] = PACKAGE

        robot_row, robot_col = self.robot_position
        if self.is_within_bounds(self.robot_position):
            grid[robot_row][robot_col] = ROBOT

        return grid

    def display(self) -> str:
        """Return a formatted 2D grid string with row/column indices and a legend."""
        grid = self.get_grid()
        col_width = max(1, len(str(self.cols - 1)))
        row_width = max(1, len(str(self.rows - 1)))

        header = " " * (row_width + 1) + " ".join(
            f"{col:>{col_width}}" for col in range(self.cols)
        )
        lines: List[str] = [header]

        for row_idx, row in enumerate(grid):
            row_cells = " ".join(f"{cell:>{col_width}}" for cell in row)
            lines.append(f"{row_idx:>{row_width}} {row_cells}")

        legend = ", ".join(
            f"{symbol}={description}" for symbol, description in TILE_DESCRIPTIONS.items()
        )
        lines.append("")
        lines.append(f"Legend: {legend}")
        return "\n".join(lines)

    def reset(self) -> None:
        """Reset the robot and packages back to their initial positions."""
        self.robot_position = self.robot_start
        self.packages = dict(self._initial_packages)

    def __str__(self) -> str:
        """Return the formatted grid representation when converted to a string."""
        return self.display()


if __name__ == "__main__":
    warehouse = Warehouse()
    print(warehouse.display())
