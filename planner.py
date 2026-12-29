"""AI planning engine for the Autonomous Delivery Agent project.

This module combines two clearly separated layers using only Python's standard
library:

1. **BFS Pathfinding** — finds the shortest obstacle-free coordinate path
   between two grid positions using ``Warehouse.get_valid_neighbors()``.
2. **STRIPS-Style Action Planning** — models robot state and planning actions
   (``Move``, ``Pick Up``, ``Deliver``) with explicit preconditions and effects,
   then composes a complete delivery plan dynamically for any valid package.

No routes or action sequences are hardcoded.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from environment import Position, Warehouse

# Package lifecycle statuses tracked in PlanningState
STATUS_WAITING = "waiting"
STATUS_CARRIED = "carried"
STATUS_DELIVERED = "delivered"

# Mapping from (d_row, d_col) step delta to a readable cardinal direction name
DELTA_TO_DIRECTION: Dict[Position, str] = {
    (-1, 0): "UP",
    (1, 0): "DOWN",
    (0, -1): "LEFT",
    (0, 1): "RIGHT",
}


class PreconditionError(ValueError):
    """Raised when an action's preconditions are not satisfied in the current state."""


# =============================================================================
# Section 1: BFS Pathfinding
# =============================================================================


@dataclass
class PathResult:
    """Result returned by BFS pathfinding between two warehouse positions.

    Attributes:
        found: ``True`` if a valid path exists, otherwise ``False``.
        path: Ordered list of coordinates from start to goal (inclusive).
        directions: Cardinal movement direction name for each step in ``path``.
    """

    found: bool
    path: List[Position] = field(default_factory=list)
    directions: List[str] = field(default_factory=list)

    @property
    def step_count(self) -> int:
        """Return the number of movement steps along the path."""
        return len(self.directions)


def get_direction_name(from_pos: Position, to_pos: Position) -> str:
    """Return the cardinal direction name (UP/DOWN/LEFT/RIGHT) for a single step.

    Raises ``ValueError`` if ``from_pos`` and ``to_pos`` are not orthogonally adjacent.
    """
    delta = (to_pos[0] - from_pos[0], to_pos[1] - from_pos[1])
    if delta not in DELTA_TO_DIRECTION:
        raise ValueError(
            f"Positions {from_pos} and {to_pos} are not orthogonally adjacent."
        )
    return DELTA_TO_DIRECTION[delta]


def bfs_shortest_path(
    warehouse: Warehouse,
    start: Position,
    goal: Position,
) -> PathResult:
    """Find the shortest valid route between ``start`` and ``goal`` using BFS.

    Uses ``warehouse.get_valid_neighbors()`` so obstacles and out-of-bounds
    tiles are always avoided. If either endpoint is blocked/out of bounds or
    no path exists, returns ``PathResult(found=False)`` instead of raising.
    """
    if warehouse.is_blocked(start) or warehouse.is_blocked(goal):
        return PathResult(found=False)

    if start == goal:
        return PathResult(found=True, path=[start], directions=[])

    # Queue holds positions waiting to be explored in FIFO order (guarantees shortest path).
    queue: deque[Position] = deque([start])

    # Tracks visited tiles and each tile's predecessor so we can reconstruct the route.
    came_from: Dict[Position, Optional[Position]] = {start: None}

    while queue:
        current = queue.popleft()

        for neighbor in warehouse.get_valid_neighbors(current):
            if neighbor in came_from:
                continue

            came_from[neighbor] = current

            if neighbor == goal:
                # Reconstruct the shortest path backward from goal to start.
                path: List[Position] = [goal]
                cursor: Optional[Position] = current
                while cursor is not None:
                    path.append(cursor)
                    cursor = came_from[cursor]
                path.reverse()

                directions = [
                    get_direction_name(path[i], path[i + 1])
                    for i in range(len(path) - 1)
                ]
                return PathResult(found=True, path=path, directions=directions)

            queue.append(neighbor)

    return PathResult(found=False)


# =============================================================================
# Section 2: Planning State
# =============================================================================


@dataclass
class PlanningState:
    """Snapshot of the world state used by the STRIPS-style planner.

    Attributes:
        robot_position: Current ``(row, col)`` location of the robot.
        package_positions: Current ``(row, col)`` location of each package.
        package_statuses: Status of each package (``waiting``, ``carried``, or ``delivered``).
    """

    robot_position: Position
    package_positions: Dict[str, Position]
    package_statuses: Dict[str, str]

    @classmethod
    def from_warehouse(cls, warehouse: Warehouse) -> "PlanningState":
        """Create an initial planning state from a ``Warehouse`` instance."""
        return cls(
            robot_position=warehouse.robot_position,
            package_positions=dict(warehouse.packages),
            package_statuses={pkg_id: STATUS_WAITING for pkg_id in warehouse.packages},
        )

    def copy(self) -> "PlanningState":
        """Return an independent copy of this planning state."""
        return PlanningState(
            robot_position=self.robot_position,
            package_positions=dict(self.package_positions),
            package_statuses=dict(self.package_statuses),
        )


# =============================================================================
# Section 3: STRIPS-Style Action Representation
# =============================================================================


@dataclass
class Action:
    """Base representation of a STRIPS-style planning action.

    Every action declares its name, human-readable preconditions, and
    human-readable effects. Subclasses implement executable precondition
    validation and state transitions.
    """

    name: str
    preconditions: List[str] = field(default_factory=list)
    effects: List[str] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)

    def check_preconditions(
        self,
        state: PlanningState,
        warehouse: Warehouse,
    ) -> Tuple[bool, str]:
        """Check whether this action can legally execute in ``state``.

        Returns a ``(is_valid, reason)`` tuple.
        """
        raise NotImplementedError("Subclasses must implement check_preconditions().")

    def apply(
        self,
        state: PlanningState,
        warehouse: Warehouse,
    ) -> PlanningState:
        """Validate preconditions and return the resulting new ``PlanningState``."""
        raise NotImplementedError("Subclasses must implement apply().")

    def describe(self) -> str:
        """Return a concise one-line description of this action."""
        return self.name


class MoveAction(Action):
    """STRIPS action that moves the robot one step to a valid adjacent tile.

    Preconditions:
        - The robot is at ``from_pos``.
        - ``to_pos`` is inside the warehouse and not blocked.
        - ``to_pos`` is an orthogonal neighbor of ``from_pos``.

    Effects:
        - The robot's position changes from ``from_pos`` to ``to_pos``.
        - Any carried package moves along with the robot.
    """

    def __init__(self, from_pos: Position, to_pos: Position) -> None:
        self.from_pos: Position = tuple(from_pos)
        self.to_pos: Position = tuple(to_pos)
        self.direction: str = get_direction_name(self.from_pos, self.to_pos)

        super().__init__(
            name="Move",
            preconditions=[
                f"Robot is at {self.from_pos}",
                f"Target {self.to_pos} is inside the grid and not blocked",
                f"Target {self.to_pos} is adjacent to {self.from_pos}",
            ],
            effects=[
                f"Robot moves from {self.from_pos} to {self.to_pos}",
                "Any carried package moves with the robot",
            ],
            parameters={
                "from_pos": self.from_pos,
                "to_pos": self.to_pos,
                "direction": self.direction,
            },
        )

    def check_preconditions(
        self,
        state: PlanningState,
        warehouse: Warehouse,
    ) -> Tuple[bool, str]:
        if state.robot_position != self.from_pos:
            return (
                False,
                f"Robot is at {state.robot_position}, expected {self.from_pos}.",
            )
        if not warehouse.is_within_bounds(self.to_pos):
            return False, f"Target position {self.to_pos} is outside the warehouse."
        if warehouse.is_blocked(self.to_pos):
            return False, f"Target position {self.to_pos} is blocked by an obstacle."
        if self.to_pos not in warehouse.get_valid_neighbors(self.from_pos):
            return (
                False,
                f"Target position {self.to_pos} is not a valid neighbor of {self.from_pos}.",
            )
        return True, ""

    def apply(
        self,
        state: PlanningState,
        warehouse: Warehouse,
    ) -> PlanningState:
        is_valid, reason = self.check_preconditions(state, warehouse)
        if not is_valid:
            raise PreconditionError(f"Cannot execute {self.describe()}: {reason}")

        new_state = state.copy()
        new_state.robot_position = self.to_pos

        # Keep carried package coordinates synchronized with the robot.
        for pkg_id, status in new_state.package_statuses.items():
            if status == STATUS_CARRIED:
                new_state.package_positions[pkg_id] = self.to_pos

        return new_state

    def describe(self) -> str:
        return f"Move {self.from_pos} -> {self.to_pos} ({self.direction})"


class PickUpAction(Action):
    """STRIPS action that picks up a waiting package at the robot's location.

    Preconditions:
        - The robot is at the package's pickup location.
        - The package status is ``waiting`` (not yet collected or delivered).

    Effects:
        - The package status becomes ``carried``.
    """

    def __init__(self, package_id: str, location: Position) -> None:
        self.package_id: str = package_id
        self.location: Position = tuple(location)

        super().__init__(
            name="Pick Up",
            preconditions=[
                f"Robot is at package '{self.package_id}' location {self.location}",
                f"Package '{self.package_id}' status is '{STATUS_WAITING}'",
            ],
            effects=[
                f"Package '{self.package_id}' status becomes '{STATUS_CARRIED}'",
            ],
            parameters={
                "package_id": self.package_id,
                "location": self.location,
            },
        )

    def check_preconditions(
        self,
        state: PlanningState,
        warehouse: Warehouse,
    ) -> Tuple[bool, str]:
        if self.package_id not in state.package_statuses:
            return False, f"Unknown package ID '{self.package_id}'."

        package_pos = state.package_positions[self.package_id]
        if state.robot_position != self.location or state.robot_position != package_pos:
            return (
                False,
                f"Robot is at {state.robot_position}, but package '{self.package_id}' "
                f"is at {package_pos}.",
            )

        status = state.package_statuses[self.package_id]
        if status != STATUS_WAITING:
            return (
                False,
                f"Package '{self.package_id}' cannot be picked up because its status "
                f"is '{status}'.",
            )

        return True, ""

    def apply(
        self,
        state: PlanningState,
        warehouse: Warehouse,
    ) -> PlanningState:
        is_valid, reason = self.check_preconditions(state, warehouse)
        if not is_valid:
            raise PreconditionError(f"Cannot execute {self.describe()}: {reason}")

        new_state = state.copy()
        new_state.package_statuses[self.package_id] = STATUS_CARRIED
        return new_state

    def describe(self) -> str:
        return f"Pick Up {self.package_id} at {self.location}"


class DeliverAction(Action):
    """STRIPS action that delivers a carried package at its matching destination.

    Preconditions:
        - The robot is at the package's matching destination.
        - The robot is carrying that package (status is ``carried``).

    Effects:
        - The package status becomes ``delivered``.
    """

    def __init__(self, package_id: str, destination: Position) -> None:
        self.package_id: str = package_id
        self.destination: Position = tuple(destination)

        super().__init__(
            name="Deliver",
            preconditions=[
                f"Robot is at '{self.package_id}' destination {self.destination}",
                f"Package '{self.package_id}' status is '{STATUS_CARRIED}'",
            ],
            effects=[
                f"Package '{self.package_id}' status becomes '{STATUS_DELIVERED}'",
            ],
            parameters={
                "package_id": self.package_id,
                "destination": self.destination,
            },
        )

    def check_preconditions(
        self,
        state: PlanningState,
        warehouse: Warehouse,
    ) -> Tuple[bool, str]:
        if self.package_id not in warehouse.destinations:
            return False, f"No destination registered for package '{self.package_id}'."
        if self.package_id not in state.package_statuses:
            return False, f"Unknown package ID '{self.package_id}'."

        expected_destination = warehouse.destinations[self.package_id]
        if self.destination != expected_destination:
            return (
                False,
                f"Destination {self.destination} does not match expected destination "
                f"{expected_destination} for package '{self.package_id}'.",
            )
        if state.robot_position != expected_destination:
            return (
                False,
                f"Robot is at {state.robot_position}, expected destination "
                f"{expected_destination}.",
            )

        status = state.package_statuses[self.package_id]
        if status != STATUS_CARRIED:
            return (
                False,
                f"Robot is not carrying package '{self.package_id}' "
                f"(current status: '{status}').",
            )

        return True, ""

    def apply(
        self,
        state: PlanningState,
        warehouse: Warehouse,
    ) -> PlanningState:
        is_valid, reason = self.check_preconditions(state, warehouse)
        if not is_valid:
            raise PreconditionError(f"Cannot execute {self.describe()}: {reason}")

        new_state = state.copy()
        new_state.package_statuses[self.package_id] = STATUS_DELIVERED
        new_state.package_positions[self.package_id] = self.destination
        return new_state

    def describe(self) -> str:
        return f"Deliver {self.package_id} at {self.destination}"


def build_move_actions(path: List[Position]) -> List[MoveAction]:
    """Convert a BFS coordinate path into a sequence of STRIPS ``MoveAction`` objects."""
    return [MoveAction(path[i], path[i + 1]) for i in range(len(path) - 1)]


# =============================================================================
# Section 4: Delivery Plan Composition
# =============================================================================


@dataclass
class DeliveryPlan:
    """Complete result of planning a single package delivery.

    Attributes:
        package_id: Identifier of the package planned for delivery.
        success: ``True`` if a full valid plan was constructed.
        actions: Ordered list of STRIPS actions to execute.
        pickup_path: Shortest path from robot start to the package pickup tile.
        delivery_path: Shortest path from the package pickup tile to its destination.
        message: Summary status or error reason if planning failed.
        final_state: Simulated ``PlanningState`` after applying all actions.
    """

    package_id: str
    success: bool
    actions: List[Action] = field(default_factory=list)
    pickup_path: List[Position] = field(default_factory=list)
    delivery_path: List[Position] = field(default_factory=list)
    message: str = ""
    final_state: Optional[PlanningState] = None

    @property
    def full_path(self) -> List[Position]:
        """Return the combined coordinate path across both legs without duplicating pickup."""
        if not self.pickup_path:
            return []
        if not self.delivery_path:
            return list(self.pickup_path)
        return list(self.pickup_path) + list(self.delivery_path[1:])

    @property
    def total_moves(self) -> int:
        """Return the number of ``MoveAction`` steps in the plan."""
        return sum(1 for action in self.actions if isinstance(action, MoveAction))

    @property
    def total_actions(self) -> int:
        """Return the total number of actions (moves, pickup, and delivery)."""
        return len(self.actions)

    def format_plan(self) -> str:
        """Return a readable numbered summary of the delivery plan."""
        lines = [
            f"Delivery Plan for Package {self.package_id} — "
            f"{'SUCCESS' if self.success else 'FAILED'}",
        ]
        if self.message:
            lines.append(f"Summary: {self.message}")
        if not self.actions:
            return "\n".join(lines)

        lines.append(
            f"Total actions: {self.total_actions} ({self.total_moves} moves, "
            "1 pickup, 1 delivery)"
        )
        for index, action in enumerate(self.actions, start=1):
            lines.append(f"  {index:2d}. {action.describe()}")
        return "\n".join(lines)


def plan_delivery(
    warehouse: Warehouse,
    package_id: str,
    initial_state: Optional[PlanningState] = None,
) -> DeliveryPlan:
    """Dynamically build a complete delivery plan for ``package_id``.

    Steps performed:
        1. Find the shortest path from the robot to the selected package.
        2. Convert that path into STRIPS ``MoveAction`` steps.
        3. Append a ``PickUpAction`` for the package.
        4. Find the shortest path from the package location to its destination.
        5. Convert that path into STRIPS ``MoveAction`` steps.
        6. Append a ``DeliverAction`` for the package.

    Every action is applied to a simulated ``PlanningState`` during planning so
    all preconditions are guaranteed to hold. Raises ``ValueError`` if
    ``package_id`` is not present in the warehouse/state. Unreachable targets
    are handled gracefully by returning ``DeliveryPlan(success=False, ...)``.
    """
    state = (
        PlanningState.from_warehouse(warehouse)
        if initial_state is None
        else initial_state.copy()
    )

    if package_id not in state.package_positions or package_id not in warehouse.destinations:
        raise ValueError(f"Invalid package ID: '{package_id}'.")

    current_status = state.package_statuses[package_id]
    if current_status != STATUS_WAITING:
        return DeliveryPlan(
            package_id=package_id,
            success=False,
            message=(
                f"Package '{package_id}' cannot be planned because its status "
                f"is '{current_status}' (expected '{STATUS_WAITING}')."
            ),
            final_state=state,
        )

    pickup_pos = state.package_positions[package_id]
    destination_pos = warehouse.destinations[package_id]

    # Step 1: BFS from the robot's current position to the package location.
    pickup_result = bfs_shortest_path(warehouse, state.robot_position, pickup_pos)
    if not pickup_result.found:
        return DeliveryPlan(
            package_id=package_id,
            success=False,
            message=(
                f"Package '{package_id}' at {pickup_pos} is unreachable from "
                f"{state.robot_position}."
            ),
            final_state=state,
        )

    actions: List[Action] = []

    # Step 2: Generate and simulate Move actions to the package.
    for move_action in build_move_actions(pickup_result.path):
        state = move_action.apply(state, warehouse)
        actions.append(move_action)

    # Step 3: Generate and simulate Pick Up action.
    pickup_action = PickUpAction(package_id=package_id, location=pickup_pos)
    state = pickup_action.apply(state, warehouse)
    actions.append(pickup_action)

    # Step 4: BFS from the package pickup location to its matching destination.
    delivery_result = bfs_shortest_path(warehouse, state.robot_position, destination_pos)
    if not delivery_result.found:
        return DeliveryPlan(
            package_id=package_id,
            success=False,
            pickup_path=pickup_result.path,
            message=(
                f"Destination {destination_pos} for package '{package_id}' is "
                f"unreachable from {state.robot_position}."
            ),
            final_state=state,
        )

    # Step 5: Generate and simulate Move actions to the destination.
    for move_action in build_move_actions(delivery_result.path):
        state = move_action.apply(state, warehouse)
        actions.append(move_action)

    # Step 6: Generate and simulate Deliver action.
    deliver_action = DeliverAction(package_id=package_id, destination=destination_pos)
    state = deliver_action.apply(state, warehouse)
    actions.append(deliver_action)

    return DeliveryPlan(
        package_id=package_id,
        success=True,
        actions=actions,
        pickup_path=pickup_result.path,
        delivery_path=delivery_result.path,
        message=(
            f"Planned delivery of '{package_id}' from {pickup_pos} to "
            f"{destination_pos} in {len(actions)} actions."
        ),
        final_state=state,
    )


if __name__ == "__main__":
    default_warehouse = Warehouse()
    plan = plan_delivery(default_warehouse, "P1")
    print(plan.format_plan())
