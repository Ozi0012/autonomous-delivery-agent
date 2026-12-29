"""Autonomous delivery agent for the Autonomous Delivery Agent project.

This module wraps the ``Warehouse`` environment and the ``planner`` engine to
execute delivery missions step by step or automatically while keeping the
agent's ``PlanningState`` and the warehouse grid synchronized.

Uses only Python's standard library and does not duplicate pathfinding logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from environment import Position, Warehouse
from planner import (
    STATUS_CARRIED as PLANNER_CARRIED,
    STATUS_DELIVERED as PLANNER_DELIVERED,
    STATUS_WAITING as PLANNER_WAITING,
    Action,
    DeliverAction,
    DeliveryPlan,
    MoveAction,
    PlanningState,
    PreconditionError,
    plan_delivery,
)

# Agent execution statuses
STATUS_IDLE = "IDLE"
STATUS_PLANNING = "PLANNING"
STATUS_READY = "READY"
STATUS_RUNNING = "RUNNING"
STATUS_PAUSED = "PAUSED"
STATUS_COMPLETED = "COMPLETED"
STATUS_FAILED = "FAILED"

# Public package status labels exposed by the agent (e.g. for the future UI)
PACKAGE_WAITING = "WAITING"
PACKAGE_CARRIED = "CARRIED"
PACKAGE_DELIVERED = "DELIVERED"

_PLANNER_TO_PUBLIC_PACKAGE_STATUS: Dict[str, str] = {
    PLANNER_WAITING: PACKAGE_WAITING,
    PLANNER_CARRIED: PACKAGE_CARRIED,
    PLANNER_DELIVERED: PACKAGE_DELIVERED,
}


@dataclass
class ExecutionRecord:
    """Record of a single action executed by the autonomous agent.

    Attributes:
        step: 1-based sequence number in the agent's execution history.
        action: The STRIPS action instance that was executed.
        action_name: Short action name (``Move``, ``Pick Up``, or ``Deliver``).
        description: Human-readable action summary.
        robot_position_before: Robot coordinate before applying the action.
        robot_position_after: Robot coordinate after applying the action.
        package_statuses: Snapshot of public package statuses after the action.
    """

    step: int
    action: Action
    action_name: str
    description: str
    robot_position_before: Position
    robot_position_after: Position
    package_statuses: Dict[str, str] = field(default_factory=dict)


class AutonomousDeliveryAgent:
    """Executes delivery missions planned by ``planner.plan_delivery()``.

    Internally, ``self.state`` stores the planner's native ``PlanningState``
    (using lowercase statuses from ``planner.py``), while the public
    ``package_statuses`` property returns uppercase labels (``WAITING``,
    ``CARRIED``, ``DELIVERED``).

    After every executed action, the referenced ``Warehouse`` is synchronized:
    - ``warehouse.robot_position`` matches ``self.state.robot_position``.
    - ``warehouse.packages`` contains only packages that are still ``WAITING``,
      so collected packages disappear from their original pickup tile and
      delivered packages never appear as waiting pickups.
    """

    def __init__(self, warehouse: Warehouse) -> None:
        """Initialize the agent with a reference to a ``Warehouse`` instance."""
        self.warehouse: Warehouse = warehouse
        self.state: PlanningState = PlanningState.from_warehouse(warehouse)
        self.current_plan: Optional[DeliveryPlan] = None
        self.action_index: int = 0
        self.status: str = STATUS_IDLE
        self.execution_history: List[ExecutionRecord] = []
        self.last_error: str = ""

        self._total_movement_steps: int = 0
        self._completed_deliveries: List[str] = []

        self._sync_warehouse()

    # -------------------------------------------------------------------------
    # Internal Synchronization
    # -------------------------------------------------------------------------

    def _sync_warehouse(self) -> None:
        """Keep the warehouse's robot and waiting packages aligned with ``self.state``."""
        self.warehouse.robot_position = self.state.robot_position
        self.warehouse.packages = {
            pkg_id: pos
            for pkg_id, pos in self.state.package_positions.items()
            if self.state.package_statuses.get(pkg_id) == PLANNER_WAITING
        }

    # -------------------------------------------------------------------------
    # Mission Planning
    # -------------------------------------------------------------------------

    def plan_mission(self, package_id: str) -> DeliveryPlan:
        """Plan a delivery mission for ``package_id`` from the agent's current state.

        Valid missions store the resulting ``DeliveryPlan``, reset
        ``action_index`` to ``0``, and move the agent to ``READY``. Invalid,
        already completed, or unreachable missions are rejected gracefully by
        setting the status to ``FAILED`` and returning a failed ``DeliveryPlan``.
        """
        self.status = STATUS_PLANNING
        self.last_error = ""
        self.current_plan = None
        self.action_index = 0

        try:
            plan = plan_delivery(
                self.warehouse,
                package_id,
                initial_state=self.state,
            )
        except ValueError as exc:
            self.last_error = str(exc)
            self.status = STATUS_FAILED
            return DeliveryPlan(
                package_id=package_id,
                success=False,
                message=str(exc),
                final_state=self.state.copy(),
            )

        if not plan.success:
            self.last_error = plan.message
            self.status = STATUS_FAILED
            return plan

        self.current_plan = plan
        self.action_index = 0
        self.status = STATUS_READY
        return plan

    # -------------------------------------------------------------------------
    # Execution Controls
    # -------------------------------------------------------------------------

    def execute_next_action(self) -> Optional[Action]:
        """Validate and execute exactly one pending action from ``current_plan``.

        Returns the executed ``Action``, or ``None`` if no valid action can run
        (no plan loaded, mission already completed, or preconditions failed).
        """
        if self.current_plan is None or not self.current_plan.success:
            return None

        if (
            self.status == STATUS_COMPLETED
            or self.action_index >= len(self.current_plan.actions)
        ):
            self.status = STATUS_COMPLETED
            return None

        action = self.current_plan.actions[self.action_index]

        # Never execute an action if its STRIPS preconditions are not satisfied.
        is_valid, reason = action.check_preconditions(self.state, self.warehouse)
        if not is_valid:
            self.last_error = f"Precondition failed for {action.describe()}: {reason}"
            self.status = STATUS_FAILED
            return None

        robot_before = self.state.robot_position

        try:
            new_state = action.apply(self.state, self.warehouse)
        except PreconditionError as exc:
            self.last_error = str(exc)
            self.status = STATUS_FAILED
            return None

        self.state = new_state
        self._sync_warehouse()

        if isinstance(action, MoveAction):
            self._total_movement_steps += 1
        elif isinstance(action, DeliverAction):
            if action.package_id not in self._completed_deliveries:
                self._completed_deliveries.append(action.package_id)

        record = ExecutionRecord(
            step=len(self.execution_history) + 1,
            action=action,
            action_name=action.name,
            description=action.describe(),
            robot_position_before=robot_before,
            robot_position_after=self.state.robot_position,
            package_statuses=self.package_statuses,
        )
        self.execution_history.append(record)
        self.action_index += 1

        if self.action_index >= len(self.current_plan.actions):
            self.status = STATUS_COMPLETED
        else:
            self.status = STATUS_RUNNING

        return action

    def execute_all(self) -> List[Action]:
        """Execute all remaining actions in ``current_plan`` via ``execute_next_action()``.

        Stops automatically when the mission completes, fails a precondition,
        or is paused.
        """
        if self.current_plan is None or not self.current_plan.success:
            return []

        if self.status == STATUS_COMPLETED or not self.has_remaining_actions:
            return []

        self.status = STATUS_RUNNING
        executed: List[Action] = []

        while self.status == STATUS_RUNNING and self.has_remaining_actions:
            action = self.execute_next_action()
            if action is None:
                break
            executed.append(action)

        return executed

    def pause(self) -> None:
        """Pause an active or ready mission while actions remain."""
        if (
            self.status in (STATUS_RUNNING, STATUS_READY)
            and self.has_remaining_actions
        ):
            self.status = STATUS_PAUSED

    def reset(self) -> None:
        """Reset both the warehouse and the agent back to their initial state."""
        self.warehouse.reset()
        self.state = PlanningState.from_warehouse(self.warehouse)
        self.current_plan = None
        self.action_index = 0
        self.status = STATUS_IDLE
        self.execution_history.clear()
        self.last_error = ""
        self._total_movement_steps = 0
        self._completed_deliveries.clear()
        self._sync_warehouse()

    # -------------------------------------------------------------------------
    # Read-Only Properties for Inspection and Future Streamlit UI
    # -------------------------------------------------------------------------

    @property
    def robot_position(self) -> Position:
        """Return the robot's current ``(row, col)`` coordinate."""
        return self.state.robot_position

    @property
    def package_statuses(self) -> Dict[str, str]:
        """Return a mapping of package ID to uppercase status label."""
        return {
            pkg_id: _PLANNER_TO_PUBLIC_PACKAGE_STATUS.get(status, status.upper())
            for pkg_id, status in self.state.package_statuses.items()
        }

    @property
    def has_remaining_actions(self) -> bool:
        """Return ``True`` if there are unexecuted actions left in ``current_plan``."""
        if self.current_plan is None or not self.current_plan.success:
            return False
        return self.action_index < len(self.current_plan.actions)

    @property
    def current_action(self) -> Optional[Action]:
        """Return the next action scheduled to execute, or ``None`` if none remain."""
        if not self.has_remaining_actions or self.current_plan is None:
            return None
        return self.current_plan.actions[self.action_index]

    @property
    def remaining_actions(self) -> List[Action]:
        """Return a list of all unexecuted actions left in ``current_plan``."""
        if self.current_plan is None or not self.current_plan.success:
            return []
        return list(self.current_plan.actions[self.action_index:])

    @property
    def total_movement_steps(self) -> int:
        """Return the total number of ``MoveAction`` steps executed so far."""
        return self._total_movement_steps

    @property
    def completed_deliveries(self) -> List[str]:
        """Return the IDs of packages delivered so far in completion order."""
        return list(self._completed_deliveries)

    @property
    def mission_status(self) -> str:
        """Return the agent's current execution status."""
        return self.status

    def get_status_summary(self) -> Dict[str, Any]:
        """Return a snapshot dictionary suitable for UI display or logging."""
        return {
            "mission_status": self.mission_status,
            "robot_position": self.robot_position,
            "package_statuses": self.package_statuses,
            "current_action": (
                self.current_action.describe() if self.current_action else None
            ),
            "remaining_count": len(self.remaining_actions),
            "history_count": len(self.execution_history),
            "total_movement_steps": self.total_movement_steps,
            "completed_deliveries": self.completed_deliveries,
            "last_error": self.last_error,
        }


if __name__ == "__main__":
    demo_warehouse = Warehouse()
    demo_agent = AutonomousDeliveryAgent(demo_warehouse)
    demo_plan = demo_agent.plan_mission("P1")
    print(f"Mission status after planning: {demo_agent.mission_status}")
    print(f"Planned actions: {demo_plan.total_actions}")
    demo_agent.execute_all()
    print(f"Mission status after execution: {demo_agent.mission_status}")
    print(f"Package statuses: {demo_agent.package_statuses}")
    print(f"Completed deliveries: {demo_agent.completed_deliveries}")
    print(f"Total movement steps: {demo_agent.total_movement_steps}")
    print()
    print(demo_warehouse.display())
