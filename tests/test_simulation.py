import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import Agent
from agent.sensors import Sensor
from environment.geometry import valid_neighbors_8
from environment.world import World, build_world
from knowledge.knowledge_base import KnowledgeBase


class WorldTests(unittest.TestCase):
    def test_build_world_creates_expected_cells(self) -> None:
        world = build_world()

        self.assertEqual((world.rows, world.cols), (10, 10))
        self.assertTrue(world.get_cell(0, 4).is_wall)
        self.assertIn("dog", world.get_cell(1, 2).objects)
        self.assertIn("grenade", world.get_cell(2, 6).objects)
        self.assertIn("mine", world.get_cell(3, 3).objects)

    def test_get_cell_rejects_out_of_bounds_coordinates(self) -> None:
        world = World()

        with self.assertRaises(IndexError):
            world.get_cell(10, 0)


class SensorTests(unittest.TestCase):
    def test_moore_neighbors_stay_inside_grid_at_corner(self) -> None:
        neighbors = valid_neighbors_8((0, 0), rows=3, cols=3)

        self.assertEqual(set(neighbors), {(0, 1), (1, 0), (1, 1)})

    def test_moore_neighbors_reject_invalid_dimensions_and_positions(self) -> None:
        with self.assertRaises(ValueError):
            valid_neighbors_8((0, 0), rows=0, cols=3)
        with self.assertRaises(ValueError):
            valid_neighbors_8((-1, 0), rows=3, cols=3)

    def test_sensor_reports_diagonal_dog_and_adjacent_grenade(self) -> None:
        world = World(rows=3, cols=3, goal=(2, 2))
        world.add_object(1, 1, "dog")
        world.add_object(0, 1, "grenade")

        reading = Sensor(world).perceive((0, 0))

        self.assertEqual(
            reading.clues,
            frozenset({"dog nearby", "grenade nearby"}),
        )

    def test_sensor_hides_mines_in_current_cell(self) -> None:
        world = World(rows=3, cols=3, goal=(2, 2))
        world.add_object(0, 0, "mine")

        reading = Sensor(world).perceive((0, 0))

        self.assertNotIn("mine", reading.objects)


class KnowledgeBaseTests(unittest.TestCase):
    def test_separates_known_possible_and_unknown_locations(self) -> None:
        knowledge = KnowledgeBase(rows=4, cols=4)
        position = (1, 1)

        knowledge.update_observation(
            position=position,
            terrain="floor",
            objects=frozenset({"dog"}),
            clues=frozenset({"grenade nearby"}),
        )

        self.assertIn(position, knowledge.known_dangers_by_type["dog"])
        self.assertIn((2, 2), knowledge.possible_dangers_by_type["grenade"])
        self.assertNotIn((2, 2), knowledge.unknown_locations)
        self.assertIn((3, 3), knowledge.unknown_locations)

    def test_remembers_visits_clues_dangers_and_victims(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        position = (1, 1)

        knowledge.update_observation(
            position=position,
            terrain="floor",
            objects=frozenset({"victim"}),
            clues=frozenset({"dog nearby"}),
        )

        self.assertIn(position, knowledge.visited_locations)
        self.assertIn(position, knowledge.discovered_victims)
        self.assertEqual(
            knowledge.environmental_clues[position],
            {"dog nearby"},
        )
        self.assertEqual(
            knowledge.possible_dangers_by_type["dog"],
            set(valid_neighbors_8(position, rows=3, cols=3)),
        )

    def test_unknown_locations_exclude_visited_walls_and_confirmed_safe(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.update_observation(
            position=(0, 0),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset(),
        )
        knowledge.record_wall((0, 1))
        knowledge.confirm_safe((2, 2))

        self.assertEqual(len(knowledge.unknown_locations), 6)
        self.assertNotIn((0, 1), knowledge.unknown_locations)
        self.assertNotIn((2, 2), knowledge.unknown_locations)

    def test_unobserved_cell_is_not_assumed_safe(self) -> None:
        knowledge = KnowledgeBase(rows=2, cols=2)
        knowledge.update_observation(
            position=(0, 0),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset(),
        )

        self.assertNotIn((0, 0), knowledge.confirmed_safe_locations)

        knowledge.confirm_safe((0, 0))
        self.assertIn((0, 0), knowledge.confirmed_safe_locations)

    def test_agent_remembers_walls_but_not_grid_edges(self) -> None:
        world = World(rows=2, cols=2, goal=(1, 1))
        world.add_wall(0, 1)
        agent = Agent(world)

        self.assertFalse(agent.act("right"))
        self.assertFalse(agent.act("up"))

        self.assertIn((0, 1), agent.knowledge_base.known_walls)
        self.assertNotIn((-1, 0), agent.knowledge_base.known_walls)


class AgentTests(unittest.TestCase):
    def test_agent_receives_sensor_clue_after_moving(self) -> None:
        agent = Agent(build_world())

        self.assertEqual(agent.perceive().clues, frozenset())
        self.assertTrue(agent.act("right"))

        observation = agent.perceive()
        self.assertEqual(observation.position, (0, 1))
        self.assertIn("dog nearby", observation.clues)
        self.assertIn((0, 1), agent.knowledge_base.visited_locations)
        self.assertIn(
            (1, 2), agent.knowledge_base.possible_dangers_by_type["dog"]
        )

    def test_agent_infers_candidates_from_remembered_clues(self) -> None:
        agent = Agent(build_world())
        self.assertTrue(agent.act("right"))
        agent.perceive()

        result = agent.infer()

        self.assertIn((1, 2), result.possible_locations_by_type["dog"])

    def test_agent_cannot_move_into_wall(self) -> None:
        world = World(rows=2, cols=2, goal=(1, 1))
        world.add_wall(0, 1)
        agent = Agent(world)

        self.assertFalse(agent.act("right"))
        self.assertEqual(agent.position, (0, 0))

    def test_agent_rejects_unknown_action(self) -> None:
        agent = Agent(World())

        with self.assertRaises(ValueError):
            agent.act("jump")

    def test_agent_reports_when_at_goal(self) -> None:
        world = World(rows=2, cols=2, start=(0, 0), goal=(0, 0))
        agent = Agent(world)

        self.assertTrue(agent.perceive().at_goal)


def show_demo() -> None:
    agent = Agent(build_world())
    print("\nDemo observation at the start:")
    print(agent.perceive())
    print("\nMove down:", agent.act("down"))
    print("Observation after moving down:")
    print(agent.perceive())


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        show_demo()
    raise SystemExit(not result.wasSuccessful())
