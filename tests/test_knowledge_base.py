import sys
import unittest
from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from knowledge.knowledge_base import KnowledgeBase


class KnowledgeBaseTests(unittest.TestCase):
    def test_grid_dimensions_must_be_positive_integers(self) -> None:
        for rows, cols in ((0, 3), (3, 0), (-1, 3), (3, -1), (True, 3)):
            with self.subTest(rows=rows, cols=cols):
                with self.assertRaises(ValueError):
                    KnowledgeBase(rows=rows, cols=cols)

    def test_unknown_terrain_is_rejected_without_state_change(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        before = deepcopy(knowledge.__dict__)

        with self.assertRaises(ValueError):
            knowledge.update_observation(
                position=(1, 1),
                terrain="water",
                objects=frozenset(),
                clues=frozenset(),
            )

        self.assertEqual(knowledge.__dict__, before)

    def test_dog_clue_creates_only_dog_hypotheses(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)

        knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset({"dog nearby"}),
        )

        self.assertEqual(len(knowledge.possible_dangers_by_type["dog"]), 8)
        self.assertEqual(knowledge.possible_dangers_by_type["grenade"], set())

    def test_grenade_clue_creates_only_grenade_hypotheses(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)

        knowledge.update_observation(
            position=(0, 0),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset({"grenade nearby"}),
        )

        self.assertEqual(
            knowledge.possible_dangers_by_type["grenade"],
            {(0, 1), (1, 0), (1, 1)},
        )
        self.assertEqual(knowledge.possible_dangers_by_type["dog"], set())

    def test_directly_observed_danger_is_known_not_hypothesized(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)

        knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset({"trap"}),
            clues=frozenset(),
        )

        self.assertIn((1, 1), knowledge.known_dangers_by_type["trap"])
        self.assertNotIn((1, 1), knowledge.possible_dangers_by_type["trap"])

    def test_unknown_locations_exclude_known_and_possible_facts(self) -> None:
        knowledge = KnowledgeBase(rows=4, cols=4)
        knowledge.record_wall((0, 0))
        knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset({"dog nearby"}),
        )

        self.assertNotIn((0, 0), knowledge.unknown_locations)
        self.assertNotIn((2, 2), knowledge.unknown_locations)
        self.assertIn((3, 3), knowledge.unknown_locations)

    def test_confirm_safe_resolves_possible_hypotheses_of_each_type(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.update_observation(
            position=(0, 0),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset({"dog nearby"}),
        )
        knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset({"grenade nearby"}),
        )

        knowledge.confirm_safe((0, 1))

        self.assertIn((0, 1), knowledge.confirmed_safe_locations)
        self.assertNotIn((0, 1), knowledge.possible_dangers_by_type["dog"])
        self.assertNotIn((0, 1), knowledge.possible_dangers_by_type["grenade"])

    def test_confirm_safe_rejects_known_wall_or_danger(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.record_wall((0, 0))
        knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset({"dog"}),
            clues=frozenset(),
        )

        with self.assertRaises(ValueError):
            knowledge.confirm_safe((0, 0))
        with self.assertRaises(ValueError):
            knowledge.confirm_safe((1, 1))

    def test_contradictory_hazard_observation_is_atomic(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.confirm_safe((1, 1))
        before = deepcopy(knowledge.__dict__)

        with self.assertRaises(ValueError):
            knowledge.update_observation(
                position=(1, 1),
                terrain="floor",
                objects=frozenset({"dog", "victim"}),
                clues=frozenset({"dog nearby"}),
            )

        self.assertEqual(knowledge.__dict__, before)

    def test_conflicting_object_observation_is_atomic(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset(),
        )
        before = deepcopy(knowledge.__dict__)

        with self.assertRaises(ValueError):
            knowledge.update_observation(
                position=(1, 1),
                terrain="floor",
                objects=frozenset({"dog"}),
                clues=frozenset({"dog nearby"}),
            )

        self.assertEqual(knowledge.__dict__, before)

    def test_wall_observation_conflict_is_atomic(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.update_observation(
            position=(1, 1),
            terrain="floor",
            objects=frozenset({"victim"}),
            clues=frozenset({"dog nearby"}),
        )
        before = deepcopy(knowledge.__dict__)

        with self.assertRaises(ValueError):
            knowledge.update_observation(
                position=(1, 1),
                terrain="wall",
                objects=frozenset(),
                clues=frozenset(),
            )

        self.assertEqual(knowledge.__dict__, before)

    def test_wall_removes_location_from_each_possible_danger_set(self) -> None:
        knowledge = KnowledgeBase(rows=3, cols=3)
        knowledge.update_observation(
            position=(0, 0),
            terrain="floor",
            objects=frozenset(),
            clues=frozenset({"dog nearby", "grenade nearby"}),
        )

        knowledge.record_wall((0, 1))

        self.assertNotIn((0, 1), knowledge.possible_dangers_by_type["dog"])
        self.assertNotIn((0, 1), knowledge.possible_dangers_by_type["grenade"])
        self.assertIn((0, 1), knowledge.known_walls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
