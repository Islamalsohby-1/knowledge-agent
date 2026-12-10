import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import Agent
from agent.controller import Controller, RunStatus
from environment.world import World
from search.search import NavigationStatus


class ControllerTests(unittest.TestCase):
    def test_controller_repeats_until_goal_and_returns_run_summary(self) -> None:
        world = World(rows=3, cols=3, start=(0, 0), goal=(2, 2))
        controller = Controller(Agent(world))

        result = controller.run()

        self.assertEqual(result.status, RunStatus.GOAL_REACHED)
        self.assertEqual(result.final_position, world.goal)
        self.assertEqual(result.moves_made, 4)
        self.assertEqual(
            result.steps[-1].status,
            NavigationStatus.AT_GOAL,
        )

    def test_controller_replans_after_blocked_move(self) -> None:
        world = World(rows=3, cols=3, start=(0, 0), goal=(0, 2))
        world.add_wall(0, 1)
        controller = Controller(Agent(world), max_steps=20)

        result = controller.run()

        self.assertEqual(result.status, RunStatus.GOAL_REACHED)
        self.assertEqual(result.final_position, world.goal)
        self.assertIn(
            NavigationStatus.BLOCKED,
            [step.status for step in result.steps],
        )

    def test_controller_stops_when_known_map_has_no_route(self) -> None:
        world = World(rows=3, cols=3, start=(1, 0), goal=(1, 2))
        for row in range(world.rows):
            world.add_wall(row, 1)
        agent = Agent(world)
        for row in range(world.rows):
            agent.knowledge_base.record_wall((row, 1))
        for row in range(world.rows):
            for col in (0, 2):
                agent.knowledge_base.confirm_safe((row, col))

        result = Controller(agent).run()

        self.assertEqual(result.status, RunStatus.NO_PATH)
        self.assertEqual(result.iterations, 1)

    def test_controller_returns_step_limit_for_long_runs(self) -> None:
        world = World(rows=10, cols=10, start=(0, 0), goal=(9, 9))

        result = Controller(Agent(world), max_steps=1).run()

        self.assertEqual(result.status, RunStatus.STEP_LIMIT)
        self.assertEqual(result.iterations, 1)
        self.assertEqual(result.moves_made, 1)

    def test_max_steps_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            Controller(Agent(World()), max_steps=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
