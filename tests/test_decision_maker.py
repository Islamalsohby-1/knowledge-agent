import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import Agent
from agent.decision_maker import DecisionMaker
from environment.geometry import Coordinate
from environment.world import World
from knowledge.inference import InferenceEngine
from knowledge.knowledge_base import DangerType, KnowledgeBase
from search.search import SearchPlanner


class ProbabilityTests(unittest.TestCase):
    def test_corner_clue_probabilities_count_satisfying_layouts(self) -> None:
        knowledge = KnowledgeBase(rows=2, cols=2)
        knowledge.update_observation(
            position=(0, 0),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset({"dog nearby"}),
        )

        probabilities = InferenceEngine().estimate_probabilities(knowledge)

        for candidate in {(0, 1), (1, 0), (1, 1)}:
            self.assertAlmostEqual(
                probabilities["dog"][candidate],
                4 / 7,
            )

    def test_known_danger_has_probability_one(self) -> None:
        knowledge = KnowledgeBase(rows=2, cols=2)
        knowledge.update_observation(
            position=(0, 0),
            terrain="floor",
            objects=frozenset({"dog"}),
            clues=frozenset(),
        )

        probabilities = InferenceEngine().estimate_probabilities(knowledge)

        self.assertEqual(probabilities["dog"][(0, 0)], 1.0)

    def test_overlapping_clues_change_candidate_probabilities(self) -> None:
        knowledge = KnowledgeBase(rows=2, cols=2)
        for position in ((0, 0), (1, 1)):
            knowledge.update_observation(
                position=position,
                terrain="floor",
                objects=frozenset(),
                clues=frozenset({"dog nearby"}),
            )

        probabilities = InferenceEngine().estimate_probabilities(knowledge)

        self.assertAlmostEqual(probabilities["dog"][(0, 1)], 2 / 3)
        self.assertAlmostEqual(probabilities["dog"][(1, 0)], 2 / 3)


class DecisionMakerTests(unittest.TestCase):
    def test_rescuing_a_victim_resolves_its_nearby_clue_hypotheses(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.update_observation(
            position=(0, 0),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset({"victim nearby"}),
        )
        self.assertTrue(knowledge.possible_victims)

        knowledge.update_observation(
            position=(0, 1),
            terrain="floor",
            objects=frozenset({"victim"}),
            clues=frozenset(),
        )

        self.assertEqual(knowledge.possible_victims, set())

    def test_agent_prioritizes_a_nearby_victim_and_rescues_on_arrival(self) -> None:
        world = World(rows=4, cols=4, start=(0, 0), goal=(3, 3))
        world.add_object(0, 1, "victim")
        agent = Agent(world)

        step = agent.step_by_decision()

        self.assertEqual(step.decision.objective, "victim")
        self.assertEqual(agent.position, (0, 1))
        self.assertIn((0, 1), agent.knowledge_base.rescued_victims)
        self.assertEqual(step.status.value, "moved")

    def test_high_risk_objectives_cause_a_retreat_decision(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.update_observation(
            position=(0, 0),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset(),
        )
        knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset({"dog nearby"}),
        )
        inference = InferenceEngine().infer(knowledge)
        probabilities = InferenceEngine().estimate_probabilities(knowledge)
        decision_maker = DecisionMaker(risk_threshold=0.4)

        decision = decision_maker.decide(
            position=(1, 1),
            goal=(0, 1),
            knowledge=knowledge,
            inference=inference,
            danger_probabilities=probabilities,
            planner=SearchPlanner(),
        )

        self.assertEqual(decision.objective, "retreat")
        self.assertEqual(decision.target, (0, 0))

    def test_agent_explores_when_the_goal_step_is_too_risky(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset(),
        )
        probabilities: dict[DangerType, dict[Coordinate, float]] = {
            "dog": {(1, 2): 0.9},
            "grenade": {},
            "mine": {},
            "trap": {},
        }
        inference = InferenceEngine().infer(knowledge)

        decision = DecisionMaker(risk_threshold=0.5).decide(
            position=(1, 1),
            goal=(1, 2),
            knowledge=knowledge,
            inference=inference,
            danger_probabilities=probabilities,
            planner=SearchPlanner(),
        )

        self.assertEqual(decision.objective, "explore")
        self.assertNotEqual(decision.action, "right")

    def test_agent_chooses_goal_when_no_victim_or_risk_changes_priority(self) -> None:
        world = World(rows=3, cols=3, start=(0, 0), goal=(2, 2))
        agent = Agent(world)

        decision = agent.decide()

        self.assertEqual(decision.objective, "goal")
        self.assertEqual(decision.target, world.goal)
        self.assertIn(decision.action, Agent._MOVES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
