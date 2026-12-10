import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import Agent
from search.search import NavigationStatus
from visualizer import build_demo_world


class VisualizerDemoTests(unittest.TestCase):
    def test_demo_world_contains_map_features_to_visualize(self) -> None:
        world = build_demo_world()
        objects = {
            object_name
            for row in world.grid
            for cell in row
            for object_name in cell.objects
        }

        self.assertEqual((world.rows, world.cols), (7, 7))
        self.assertEqual(objects, {"victim", "dog", "grenade", "mine", "trap"})
        self.assertTrue(world.get_cell(2, 3).is_wall)

    def test_demo_agent_reaches_goal_and_rescues_victim_without_hazard_entry(
        self,
    ) -> None:
        world = build_demo_world()
        agent = Agent(world)
        hazards = {"dog", "grenade", "mine", "trap"}

        for _ in range(100):
            step = agent.step_by_decision()
            self.assertFalse(world.get_cell(*agent.position).objects & hazards)
            if step.status == NavigationStatus.AT_GOAL:
                break
            self.assertNotEqual(step.status, NavigationStatus.NO_PATH)
        else:
            self.fail("Demo agent did not finish within 100 decisions")

        self.assertEqual(agent.position, world.goal)
        self.assertEqual(agent.knowledge_base.rescued_victims, {(1, 1)})


if __name__ == "__main__":
    unittest.main(verbosity=2)
