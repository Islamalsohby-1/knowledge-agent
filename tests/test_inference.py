import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from knowledge.inference import InferenceEngine, InconsistentKnowledgeError
from knowledge.knowledge_base import KnowledgeBase


class InferenceEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = InferenceEngine()

    @staticmethod
    def observe_clue(
        knowledge: KnowledgeBase,
        position: tuple[int, int],
        clue: str,
    ) -> None:
        knowledge.update_observation(
            position=position,
            terrain="floor",
            objects=frozenset(),
            clues=frozenset({clue}),
        )

    def test_example_constraints_remove_wall_safe_and_observed_cells(self) -> None:
        knowledge = KnowledgeBase(rows=5, cols=5)
        self.observe_clue(knowledge, (2, 2), "dog nearby")
        self.observe_clue(knowledge, (2, 3), "dog nearby")
        knowledge.record_wall((1, 2))
        knowledge.confirm_safe((3, 2))

        result = self.engine.infer(knowledge)
        possible_dogs = result.possible_locations_by_type["dog"]

        self.assertNotIn((1, 2), possible_dogs)
        self.assertNotIn((3, 2), possible_dogs)
        self.assertNotIn((2, 2), possible_dogs)
        self.assertNotIn((2, 3), possible_dogs)
        self.assertIn((1, 3), possible_dogs)
        self.assertIn((3, 3), possible_dogs)

    def test_no_fixed_count_does_not_assume_one_shared_dog(self) -> None:
        knowledge = KnowledgeBase(rows=5, cols=5)
        self.observe_clue(knowledge, (2, 2), "dog nearby")
        self.observe_clue(knowledge, (2, 3), "dog nearby")

        result = self.engine.infer(knowledge)

        self.assertIn((1, 1), result.possible_locations_by_type["dog"])
        self.assertIn((1, 4), result.possible_locations_by_type["dog"])
        self.assertEqual(result.entailed_locations_by_type["dog"], frozenset())

    def test_single_remaining_candidate_is_logically_entailed(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        self.observe_clue(knowledge, (1, 1), "dog nearby")
        candidates = {
            (0, 0), (0, 1), (0, 2), (1, 0),
            (1, 2), (2, 0), (2, 1), (2, 2),
        }
        for safe_position in candidates - {(0, 0)}:
            knowledge.confirm_safe(safe_position)

        result = self.engine.infer(knowledge)

        self.assertEqual(
            result.entailed_locations_by_type["dog"],
            frozenset({(0, 0)}),
        )

    def test_clue_with_no_possible_source_is_inconsistent(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        self.observe_clue(knowledge, (1, 1), "dog nearby")
        for position in (
            (0, 0), (0, 1), (0, 2), (1, 0),
            (1, 2), (2, 0), (2, 1), (2, 2),
        ):
            knowledge.confirm_safe(position)

        with self.assertRaises(InconsistentKnowledgeError):
            self.engine.infer(knowledge)

    def test_directly_observed_dog_is_entailed(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset({"dog"}),
            clues=frozenset(),
        )

        result = self.engine.infer(knowledge)

        self.assertEqual(
            result.entailed_locations_by_type["dog"],
            frozenset({(1, 1)}),
        )

    def test_previously_observed_empty_cell_is_excluded(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.update_observation(
            position=(0, 0),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset(),
        )
        self.observe_clue(knowledge, (1, 1), "dog nearby")

        result = self.engine.infer(knowledge)

        self.assertNotIn((0, 0), result.possible_locations_by_type["dog"])
        self.assertIn((0, 0), result.impossible_locations_by_type["dog"])

    def test_clues_create_hypotheses_for_their_own_danger_type(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        self.observe_clue(knowledge, (0, 0), "dog nearby")
        self.observe_clue(knowledge, (2, 2), "grenade nearby")

        result = self.engine.infer(knowledge)

        self.assertEqual(
            result.candidate_locations_by_type["dog"],
            frozenset({(0, 1), (1, 0), (1, 1)}),
        )
        self.assertEqual(
            result.candidate_locations_by_type["grenade"],
            frozenset({(1, 1), (1, 2), (2, 1)}),
        )

    def test_corner_clue_candidates_are_bounded_by_grid(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        self.observe_clue(knowledge, (0, 0), "dog nearby")

        result = self.engine.infer(knowledge)

        self.assertEqual(
            result.candidate_locations_by_type["dog"],
            frozenset({(0, 1), (1, 0), (1, 1)}),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
