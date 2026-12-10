import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import Agent
from environment.world import World
from knowledge.knowledge_base import KnowledgeBase
from search.heuristics import manhattan_distance
from search.search import NavigationStatus, SearchPlanner


class SearchPlannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.planner = SearchPlanner()
        self.knowledge = KnowledgeBase(rows=3, cols=3)

    def test_bfs_finds_shortest_path_around_known_walls(self) -> None:
        self.knowledge.record_wall((1, 0))
        self.knowledge.record_wall((1, 1))

        result = self.planner.find_path(
            (0, 0), (2, 2), self.knowledge, algorithm="bfs"
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(len(result.path) - 1, 4)
        self.assertTrue(set(result.path).isdisjoint(self.knowledge.known_walls))

    def test_dfs_returns_a_valid_route(self) -> None:
        result = self.planner.find_path(
            (0, 0), (2, 2), self.knowledge, algorithm="dfs"
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.path[0], (0, 0))
        self.assertEqual(result.path[-1], (2, 2))
        for first, second in zip(result.path, result.path[1:]):
            self.assertEqual(
                abs(first[0] - second[0]) + abs(first[1] - second[1]),
                1,
            )

    def test_ucs_prefers_a_detour_over_a_possible_danger(self) -> None:
        self.knowledge.possible_dangers_by_type["dog"].add((1, 1))

        result = self.planner.find_path(
            (1, 0), (1, 2), self.knowledge, algorithm="ucs"
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertNotIn((1, 1), result.path)
        self.assertEqual(result.cost, 4.0)

    def test_astar_and_ucs_find_equal_cost_paths(self) -> None:
        ucs_result = self.planner.find_path(
            (0, 0), (2, 2), self.knowledge, algorithm="ucs"
        )
        astar_result = self.planner.find_path(
            (0, 0), (2, 2), self.knowledge, algorithm="astar"
        )

        self.assertIsNotNone(ucs_result)
        self.assertIsNotNone(astar_result)
        assert ucs_result is not None and astar_result is not None
        self.assertEqual(astar_result.cost, ucs_result.cost)
        self.assertEqual(astar_result.cost, 4.0)

    def test_known_dangers_are_not_entered(self) -> None:
        self.knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset({"dog"}),
            clues=frozenset(),
        )

        result = self.planner.find_path(
            (1, 0), (1, 2), self.knowledge, algorithm="astar"
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertNotIn((1, 1), result.path)

    def test_known_wall_barrier_has_no_route(self) -> None:
        for row in range(self.knowledge.rows):
            self.knowledge.record_wall((row, 1))

        result = self.planner.find_path(
            (1, 0), (1, 2), self.knowledge, algorithm="bfs"
        )

        self.assertIsNone(result)

    def test_start_equal_to_goal_returns_zero_cost_path(self) -> None:
        result = self.planner.find_path(
            (1, 1), (1, 1), self.knowledge, algorithm="astar"
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.path, ((1, 1),))
        self.assertEqual(result.cost, 0.0)

    def test_unknown_algorithm_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.planner.find_path(
                (0, 0), (2, 2), self.knowledge, algorithm="greedy"  # type: ignore[arg-type]
            )

    def test_manhattan_distance_counts_cardinal_steps(self) -> None:
        self.assertEqual(manhattan_distance((1, 2), (4, 6)), 7)


class DynamicReplanningTests(unittest.TestCase):
    def test_agent_replans_after_it_discovers_a_wall(self) -> None:
        world = World(rows=3, cols=3, start=(0, 0), goal=(0, 2))
        world.add_wall(0, 1)
        agent = Agent(world)

        blocked_step = agent.step_toward_goal("bfs")
        self.assertEqual(blocked_step.status, NavigationStatus.BLOCKED)
        self.assertIn((0, 1), agent.knowledge_base.known_walls)

        rerouted_step = agent.step_toward_goal("bfs")
        self.assertEqual(rerouted_step.status, NavigationStatus.MOVED)
        self.assertEqual(agent.position, (1, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
