"""Unit and integration tests for levels.py (Stage 6.1).

Run with:
    python test_levels.py
"""

from __future__ import annotations

import unittest

from agent import PACKAGE_DELIVERED, STATUS_COMPLETED, AutonomousDeliveryAgent
from levels import (
    CAMPAIGN_LEVELS,
    DIFFICULTIES,
    LEVEL_COLS,
    LEVEL_ROWS,
    PACKAGE_COUNTS,
    generate_random_level,
    get_campaign_level,
    get_next_campaign_level_id,
    validate_level_solvability,
)


class TestLevelsAndRandomGenerator(unittest.TestCase):
    """Validates campaign layouts, random challenge generation, and full delivery."""

    def test_01_campaign_levels_dimensions_and_package_counts(self) -> None:
        """All 3 campaign levels are exact 12x9 with 2, 3, and 4 packages."""
        self.assertEqual(len(CAMPAIGN_LEVELS), 3)
        expected = [
            ("level_1", "Easy", 2),
            ("level_2", "Medium", 3),
            ("level_3", "Hard", 4),
        ]
        for level, (lvl_id, diff, pkg_count) in zip(CAMPAIGN_LEVELS, expected):
            self.assertEqual(level.level_id, lvl_id)
            self.assertEqual(level.mode, "campaign")
            self.assertEqual(level.difficulty, diff)
            self.assertEqual(level.package_count, pkg_count)
            self.assertEqual(len(level.packages), pkg_count)
            self.assertEqual(len(level.destinations), pkg_count)
            self.assertEqual(level.rows, LEVEL_ROWS)
            self.assertEqual(level.cols, LEVEL_COLS)
            self.assertIsNone(level.seed)

            warehouse = level.create_warehouse()
            ok, reason = validate_level_solvability(warehouse)
            self.assertTrue(ok, f"{level.level_id} failed solvability: {reason}")

    def test_02_campaign_sequential_delivery_all_packages(self) -> None:
        """Every campaign level (including 3- and 4-package) completes sequentially."""
        for level in CAMPAIGN_LEVELS:
            warehouse = level.create_warehouse()
            agent = AutonomousDeliveryAgent(warehouse)

            expected_order = list(level.packages.keys())
            for pkg_id in expected_order:
                plan = agent.plan_mission(pkg_id)
                self.assertTrue(
                    plan.success,
                    f"{level.level_id} failed to plan {pkg_id}: {plan.message}",
                )
                agent.execute_all()
                self.assertEqual(agent.package_statuses[pkg_id], PACKAGE_DELIVERED)
                self.assertEqual(agent.mission_status, STATUS_COMPLETED)

            self.assertEqual(agent.completed_deliveries, expected_order)
            self.assertEqual(warehouse.packages, {})

    def test_03_campaign_lookup_and_progression(self) -> None:
        """Campaign lookup and next-level progression behave cleanly."""
        self.assertEqual(get_campaign_level("level_1").level_id, "level_1")
        self.assertEqual(get_next_campaign_level_id("level_1"), "level_2")
        self.assertEqual(get_next_campaign_level_id("level_2"), "level_3")
        self.assertIsNone(get_next_campaign_level_id("level_3"))
        with self.assertRaises(ValueError):
            get_campaign_level("does_not_exist")

    def test_04_random_challenge_reproducible_for_same_seed(self) -> None:
        """Supplying the same seed produces byte-for-byte identical level layouts."""
        a = generate_random_level(seed=424242)
        b = generate_random_level(seed=424242)

        self.assertEqual(a, b)
        self.assertEqual(a.seed, 424242)
        self.assertEqual(a.rows, LEVEL_ROWS)
        self.assertEqual(a.cols, LEVEL_COLS)
        self.assertEqual(a.mode, "random")
        self.assertIn(a.difficulty, DIFFICULTIES)
        self.assertIn(a.package_count, PACKAGE_COUNTS)

    def test_05_random_challenge_batch_validity_and_variety(self) -> None:
        """Multiple generated challenges are valid, solvable, and cover variety."""
        seen_difficulties = set()
        seen_counts = set()
        seen_seeds = set()

        for seed in range(1000, 1025):
            level = generate_random_level(seed=seed)
            self.assertIn(level.difficulty, DIFFICULTIES)
            self.assertIn(level.package_count, PACKAGE_COUNTS)
            self.assertEqual(len(level.packages), level.package_count)
            self.assertEqual(len(level.destinations), level.package_count)

            warehouse = level.create_warehouse()
            ok, reason = validate_level_solvability(warehouse)
            self.assertTrue(ok, f"Seed {seed} failed solvability: {reason}")

            # Verify no overlap across robot, pickups, destinations, and obstacles.
            all_special = (
                [level.robot_start]
                + list(level.packages.values())
                + list(level.destinations.values())
            )
            self.assertEqual(len(all_special), len(set(all_special)))
            self.assertTrue(all(pos not in level.obstacles for pos in all_special))

            seen_difficulties.add(level.difficulty)
            seen_counts.add(level.package_count)
            seen_seeds.add(level.seed)

        self.assertEqual(seen_difficulties, set(DIFFICULTIES))
        self.assertEqual(seen_counts, set(PACKAGE_COUNTS))
        self.assertEqual(len(seen_seeds), 25)

    def test_06_random_challenge_fresh_seeds_when_omitted(self) -> None:
        """Omitting seed produces a valid, reproducible integer seed inside the expected range."""
        generated = generate_random_level()
        self.assertIsInstance(generated.seed, int)
        self.assertGreaterEqual(generated.seed, 100_000)
        self.assertLessEqual(generated.seed, 999_999)

        # Regenerating with the returned seed must reproduce the exact same layout.
        replayed = generate_random_level(seed=generated.seed)
        self.assertEqual(generated, replayed)

    def test_07_random_challenge_sequential_delivery_all_packages(self) -> None:
        """Sequential autonomous delivery completes on random 2-, 3-, and 4-package levels."""
        tested_counts = set()
        for seed in range(2000, 2040):
            level = generate_random_level(seed=seed)
            if level.package_count in tested_counts:
                continue

            warehouse = level.create_warehouse()
            agent = AutonomousDeliveryAgent(warehouse)
            pkg_ids = list(level.packages.keys())

            for pkg_id in pkg_ids:
                plan = agent.plan_mission(pkg_id)
                self.assertTrue(
                    plan.success,
                    f"Seed {seed} failed planning {pkg_id}: {plan.message}",
                )
                agent.execute_all()
                self.assertEqual(agent.package_statuses[pkg_id], PACKAGE_DELIVERED)

            self.assertEqual(agent.completed_deliveries, pkg_ids)
            tested_counts.add(level.package_count)
            if tested_counts == set(PACKAGE_COUNTS):
                break

        self.assertEqual(tested_counts, set(PACKAGE_COUNTS))

    def test_08_invalid_max_attempts_rejected(self) -> None:
        """Zero or negative max_attempts raises ValueError."""
        with self.assertRaises(ValueError):
            generate_random_level(seed=123, max_attempts=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
