"""Unit tests for AutonomousDeliveryAgent in agent.py (Step 4).

Run with:
    python test_agent.py
"""

from __future__ import annotations

import unittest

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
from environment import DESTINATION, EMPTY, PACKAGE, ROBOT, Warehouse
from planner import DeliverAction, MoveAction, PickUpAction


class TestAutonomousDeliveryAgent(unittest.TestCase):
    """Test suite verifying mission planning, execution, sync, and reset."""

    def setUp(self) -> None:
        self.warehouse = Warehouse()
        self.agent = AutonomousDeliveryAgent(self.warehouse)

    def test_01_initializes_correctly(self) -> None:
        """Agent initializes in IDLE with synchronized initial warehouse state."""
        self.assertEqual(self.agent.mission_status, STATUS_IDLE)
        self.assertEqual(self.agent.robot_position, (0, 0))
        self.assertEqual(self.warehouse.robot_position, (0, 0))
        self.assertEqual(
            self.agent.package_statuses,
            {"P1": PACKAGE_WAITING, "P2": PACKAGE_WAITING},
        )
        self.assertIsNone(self.agent.current_plan)
        self.assertEqual(self.agent.action_index, 0)
        self.assertIsNone(self.agent.current_action)
        self.assertEqual(self.agent.remaining_actions, [])
        self.assertEqual(self.agent.execution_history, [])
        self.assertEqual(self.agent.total_movement_steps, 0)
        self.assertEqual(self.agent.completed_deliveries, [])
        self.assertEqual(
            self.warehouse.packages,
            {"P1": (2, 8), "P2": (7, 1)},
        )

    def test_02_generates_p1_delivery_plan(self) -> None:
        """Agent plans a valid delivery for P1 and enters READY state."""
        plan = self.agent.plan_mission("P1")

        self.assertTrue(plan.success)
        self.assertEqual(self.agent.mission_status, STATUS_READY)
        self.assertIs(self.agent.current_plan, plan)
        self.assertEqual(self.agent.action_index, 0)
        self.assertEqual(len(self.agent.remaining_actions), plan.total_actions)
        self.assertIsInstance(self.agent.current_action, MoveAction)
        self.assertIsInstance(plan.actions[-1], DeliverAction)
        self.assertEqual(plan.actions[-1].package_id, "P1")

    def test_03_execute_one_action_moves_one_step(self) -> None:
        """Executing a single Move action advances the robot by exactly one tile."""
        self.agent.plan_mission("P1")
        start = self.agent.robot_position

        action = self.agent.execute_next_action()
        self.assertIsInstance(action, MoveAction)

        end = self.agent.robot_position
        manhattan_distance = abs(end[0] - start[0]) + abs(end[1] - start[1])
        self.assertEqual(manhattan_distance, 1)
        self.assertEqual(self.warehouse.robot_position, end)
        self.assertEqual(self.agent.action_index, 1)
        self.assertEqual(self.agent.total_movement_steps, 1)
        self.assertEqual(len(self.agent.execution_history), 1)
        self.assertEqual(self.agent.mission_status, STATUS_RUNNING)

    def test_04_pickup_changes_status_to_carried(self) -> None:
        """Picking up P1 marks it CARRIED and removes it from the pickup tile."""
        self.agent.plan_mission("P1")

        # Execute moves until the next action is Pick Up.
        while not isinstance(self.agent.current_action, PickUpAction):
            self.agent.execute_next_action()

        moves_before_pickup = self.agent.total_movement_steps
        pickup_action = self.agent.execute_next_action()

        self.assertIsInstance(pickup_action, PickUpAction)
        self.assertEqual(self.agent.package_statuses["P1"], PACKAGE_CARRIED)
        self.assertEqual(self.agent.total_movement_steps, moves_before_pickup)
        self.assertNotIn("P1", self.warehouse.packages)
        self.assertEqual(
            self.agent.state.package_positions["P1"],
            self.agent.robot_position,
        )

    def test_05_movement_while_carrying_syncs_package(self) -> None:
        """Moving while carrying P1 keeps P1 synchronized and clears its pickup tile."""
        self.agent.plan_mission("P1")
        pickup_tile = self.warehouse.packages["P1"]

        while self.agent.package_statuses["P1"] != PACKAGE_CARRIED:
            self.agent.execute_next_action()

        move_action = self.agent.execute_next_action()
        self.assertIsInstance(move_action, MoveAction)
        self.assertEqual(self.agent.package_statuses["P1"], PACKAGE_CARRIED)
        self.assertEqual(
            self.agent.state.package_positions["P1"],
            self.agent.robot_position,
        )
        self.assertEqual(self.warehouse.robot_position, self.agent.robot_position)
        self.assertNotIn("P1", self.warehouse.packages)

        grid = self.warehouse.get_grid()
        self.assertEqual(grid[pickup_tile[0]][pickup_tile[1]], EMPTY)
        robot_r, robot_c = self.agent.robot_position
        self.assertEqual(grid[robot_r][robot_c], ROBOT)
        # Uncollected P2 must remain visible at its pickup location.
        self.assertEqual(grid[7][1], PACKAGE)

    def test_06_delivery_changes_status_to_delivered(self) -> None:
        """Final Deliver action marks P1 DELIVERED and records mission completion."""
        plan = self.agent.plan_mission("P1")
        destination = self.warehouse.destinations["P1"]

        while self.agent.has_remaining_actions:
            self.agent.execute_next_action()

        self.assertEqual(self.agent.mission_status, STATUS_COMPLETED)
        self.assertEqual(self.agent.package_statuses["P1"], PACKAGE_DELIVERED)
        self.assertNotEqual(self.agent.package_statuses["P1"], PACKAGE_WAITING)
        self.assertEqual(self.agent.state.package_positions["P1"], destination)
        self.assertNotIn("P1", self.warehouse.packages)
        self.assertEqual(self.agent.completed_deliveries, ["P1"])
        self.assertEqual(self.agent.total_movement_steps, plan.total_moves)
        self.assertEqual(len(self.agent.execution_history), plan.total_actions)

        # Move on to deliver P2 so we can inspect P1's destination tile uncovered.
        self.agent.plan_mission("P2")
        self.agent.execute_all()
        grid = self.warehouse.get_grid()
        self.assertEqual(grid[destination[0]][destination[1]], DESTINATION)
        self.assertEqual(self.agent.completed_deliveries, ["P1", "P2"])

    def test_07_completed_mission_cannot_execute_more_actions(self) -> None:
        """Completed missions ignore extra step/auto calls and reject re-planning."""
        self.agent.plan_mission("P1")
        self.agent.execute_all()

        history_count = len(self.agent.execution_history)
        action_idx = self.agent.action_index

        self.assertEqual(self.agent.mission_status, STATUS_COMPLETED)
        self.assertIsNone(self.agent.execute_next_action())
        self.assertEqual(self.agent.execute_all(), [])
        self.assertEqual(len(self.agent.execution_history), history_count)
        self.assertEqual(self.agent.action_index, action_idx)

        # Re-planning the already delivered package P1 is rejected gracefully.
        replan = self.agent.plan_mission("P1")
        self.assertFalse(replan.success)
        self.assertEqual(self.agent.mission_status, STATUS_FAILED)

    def test_08_invalid_missions_rejected(self) -> None:
        """Unknown package IDs and unreachable destinations fail gracefully."""
        invalid_plan = self.agent.plan_mission("P99")
        self.assertFalse(invalid_plan.success)
        self.assertEqual(self.agent.mission_status, STATUS_FAILED)
        self.assertIn("P99", self.agent.last_error)
        self.assertIsNone(self.agent.execute_next_action())

        # Unreachable destination test
        blocked_wh = Warehouse(
            rows=5,
            cols=5,
            robot_start=(0, 0),
            packages={"P1": (0, 2)},
            destinations={"P1": (4, 4)},
            obstacles={(3, 4), (4, 3)},
        )
        blocked_agent = AutonomousDeliveryAgent(blocked_wh)
        unreachable_plan = blocked_agent.plan_mission("P1")
        self.assertFalse(unreachable_plan.success)
        self.assertEqual(blocked_agent.mission_status, STATUS_FAILED)
        self.assertIn("unreachable", blocked_agent.last_error.lower())

    def test_09_reset_restores_original_state(self) -> None:
        """Reset restores both the agent and warehouse to initial defaults."""
        self.agent.plan_mission("P1")
        self.agent.execute_all()

        self.agent.reset()

        self.assertEqual(self.agent.mission_status, STATUS_IDLE)
        self.assertEqual(self.agent.robot_position, (0, 0))
        self.assertEqual(self.warehouse.robot_position, (0, 0))
        self.assertEqual(
            self.agent.package_statuses,
            {"P1": PACKAGE_WAITING, "P2": PACKAGE_WAITING},
        )
        self.assertEqual(self.warehouse.packages, {"P1": (2, 8), "P2": (7, 1)})
        self.assertIsNone(self.agent.current_plan)
        self.assertEqual(self.agent.action_index, 0)
        self.assertEqual(self.agent.execution_history, [])
        self.assertEqual(self.agent.total_movement_steps, 0)
        self.assertEqual(self.agent.completed_deliveries, [])
        self.assertEqual(self.agent.last_error, "")

    def test_10_automatic_execution_completes_delivery(self) -> None:
        """execute_all() completes a valid mission using single-step execution."""
        plan = self.agent.plan_mission("P2")
        self.assertTrue(plan.success)

        executed = self.agent.execute_all()
        self.assertEqual(len(executed), plan.total_actions)
        self.assertEqual(self.agent.mission_status, STATUS_COMPLETED)
        self.assertEqual(self.agent.package_statuses["P2"], PACKAGE_DELIVERED)
        self.assertEqual(self.agent.package_statuses["P1"], PACKAGE_WAITING)
        self.assertEqual(self.agent.robot_position, self.warehouse.destinations["P2"])
        self.assertEqual(self.agent.completed_deliveries, ["P2"])
        self.assertEqual(self.agent.remaining_actions, [])

        # Confirm status summary dictionary exposes all UI-ready fields.
        summary = self.agent.get_status_summary()
        self.assertEqual(summary["mission_status"], STATUS_COMPLETED)
        self.assertEqual(summary["total_movement_steps"], plan.total_moves)
        self.assertEqual(summary["completed_deliveries"], ["P2"])

    def test_11_pause_and_precondition_guard(self) -> None:
        """pause() sets PAUSED status, and broken preconditions block execution."""
        self.agent.plan_mission("P1")
        self.agent.execute_next_action()
        self.agent.pause()
        self.assertEqual(self.agent.mission_status, STATUS_PAUSED)

        # Tamper with robot position to simulate violated preconditions.
        self.agent.state.robot_position = (9, 9)
        history_len = len(self.agent.execution_history)
        action_idx = self.agent.action_index

        result = self.agent.execute_next_action()
        self.assertIsNone(result)
        self.assertEqual(self.agent.mission_status, STATUS_FAILED)
        self.assertEqual(len(self.agent.execution_history), history_len)
        self.assertEqual(self.agent.action_index, action_idx)

    def test_12_multiple_deliveries_without_reset(self) -> None:
        """Agent can deliver P1 and then P2 sequentially without resetting."""
        warehouse = Warehouse()
        agent = AutonomousDeliveryAgent(warehouse)

        # Plan and execute P1 delivery.
        plan_p1 = agent.plan_mission("P1")
        self.assertTrue(plan_p1.success)
        agent.execute_all()

        self.assertEqual(agent.package_statuses["P1"], PACKAGE_DELIVERED)
        self.assertEqual(agent.package_statuses["P2"], PACKAGE_WAITING)
        self.assertEqual(agent.mission_status, STATUS_COMPLETED)
        self.assertEqual(agent.completed_deliveries, ["P1"])
        self.assertEqual(agent.robot_position, warehouse.destinations["P1"])

        # Without resetting, plan and execute P2 from the robot's current position.
        plan_p2 = agent.plan_mission("P2")
        self.assertTrue(plan_p2.success)
        self.assertEqual(plan_p2.pickup_path[0], warehouse.destinations["P1"])
        agent.execute_all()

        self.assertEqual(
            agent.package_statuses,
            {"P1": PACKAGE_DELIVERED, "P2": PACKAGE_DELIVERED},
        )
        self.assertEqual(warehouse.packages, {})
        self.assertEqual(agent.mission_status, STATUS_COMPLETED)
        self.assertEqual(agent.completed_deliveries, ["P1", "P2"])
        self.assertEqual(agent.robot_position, warehouse.destinations["P2"])
        self.assertEqual(
            agent.total_movement_steps,
            plan_p1.total_moves + plan_p2.total_moves,
        )
        self.assertEqual(
            len(agent.execution_history),
            plan_p1.total_actions + plan_p2.total_actions,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
