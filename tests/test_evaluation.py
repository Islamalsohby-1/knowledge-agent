import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from environment.world import World
from evaluation import (
    EpisodeStatus,
    Evaluator,
    generate_random_worlds,
)


class RandomWorldTests(unittest.TestCase):
    @staticmethod
    def signature(world: World) -> tuple[tuple, tuple]:
        walls = tuple(
            (row, col)
            for row in range(world.rows)
            for col in range(world.cols)
            if world.get_cell(row, col).is_wall
        )
        objects = tuple(
            ((row, col), tuple(sorted(world.get_cell(row, col).objects)))
            for row in range(world.rows)
            for col in range(world.cols)
            if world.get_cell(row, col).objects
        )
        return walls, objects

    def test_seed_reproduces_the_same_worlds(self) -> None:
        options = {
            "count": 3,
            "rows": 5,
            "cols": 5,
            "seed": 17,
            "wall_probability": 0.2,
            "dog_count": 1,
            "grenade_count": 1,
            "mine_count": 1,
            "trap_count": 1,
            "victim_count": 2,
        }

        first = generate_random_worlds(**options)
        second = generate_random_worlds(**options)

        self.assertEqual(
            [self.signature(world) for world in first],
            [self.signature(world) for world in second],
        )

    def test_random_worlds_have_requested_objects_and_valid_endpoints(self) -> None:
        world = generate_random_worlds(
            1,
            rows=5,
            cols=5,
            seed=3,
            dog_count=1,
            grenade_count=1,
            mine_count=1,
            trap_count=1,
            victim_count=2,
        )[0]

        self.assertTrue(world.is_valid_position(world.start))
        self.assertTrue(world.is_valid_position(world.goal))
        self.assertEqual(
            sum("dog" in cell.objects for row in world.grid for cell in row),
            1,
        )
        self.assertEqual(
            sum("victim" in cell.objects for row in world.grid for cell in row),
            2,
        )
        self.assertTrue(
            all(
                len(cell.objects) <= 1
                for row in world.grid
                for cell in row
            )
        )

    def test_random_world_generation_rejects_impossible_object_count(self) -> None:
        with self.assertRaises(ValueError):
            generate_random_worlds(
                1,
                rows=2,
                cols=2,
                dog_count=3,
                grenade_count=0,
                mine_count=0,
                trap_count=0,
                victim_count=0,
            )


class EvaluationTests(unittest.TestCase):
    def test_report_aggregates_success_survival_and_victim_metrics(self) -> None:
        safe_world = World(rows=2, cols=2, start=(0, 0), goal=(0, 1))
        safe_world.add_object(0, 1, "victim")
        hazardous_world = World(rows=2, cols=2, start=(0, 0), goal=(0, 1))
        hazardous_world.add_object(0, 1, "dog")

        report = Evaluator().evaluate([safe_world, hazardous_world])

        self.assertEqual(
            [episode.status for episode in report.episodes],
            [EpisodeStatus.GOAL_REACHED, EpisodeStatus.DIED],
        )
        self.assertEqual(report.success_rate, 0.5)
        self.assertEqual(report.average_path_length, 1.0)
        self.assertEqual(report.average_victims_rescued, 0.5)
        self.assertEqual(report.victim_rescue_rate, 1.0)
        self.assertEqual(report.survival_rate, 0.5)
        self.assertAlmostEqual(report.decision_efficiency, 2 / 3)

    def test_evaluator_reports_step_limit(self) -> None:
        world = World(rows=3, cols=3, start=(0, 0), goal=(2, 2))

        report = Evaluator(max_steps_per_episode=1).evaluate([world])

        self.assertEqual(report.episodes[0].status, EpisodeStatus.STEP_LIMIT)

    def test_evaluator_requires_at_least_one_world(self) -> None:
        with self.assertRaises(ValueError):
            Evaluator().evaluate([])


if __name__ == "__main__":
    unittest.main(verbosity=2)
