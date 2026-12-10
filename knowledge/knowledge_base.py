from dataclasses import dataclass, field
from typing import Literal

from environment.geometry import valid_neighbors_8

Coordinate = tuple[int, int]
DangerType = Literal["dog", "grenade", "mine", "trap"]

DANGER_TYPES: tuple[DangerType, ...] = ("dog", "grenade", "mine", "trap")
_VISIBLE_DANGER_TYPES = frozenset({"dog", "grenade", "trap"})
CLUE_TO_DANGER: dict[str, DangerType] = {
    "dog nearby": "dog",
    "grenade nearby": "grenade",
}
_VALID_TERRAINS = frozenset({"floor", "wall"})


def _empty_hypotheses() -> dict[DangerType, set[Coordinate]]:
    return {danger_type: set() for danger_type in DANGER_TYPES}


@dataclass
class KnowledgeBase:
    """Keep observed facts, type-specific hypotheses, and unknowns distinct."""

    rows: int
    cols: int
    visited_locations: set[Coordinate] = field(default_factory=set)
    known_walls: set[Coordinate] = field(default_factory=set)
    confirmed_safe_locations: set[Coordinate] = field(default_factory=set)
    known_dangers_by_type: dict[DangerType, set[Coordinate]] = field(
        default_factory=_empty_hypotheses
    )
    possible_dangers_by_type: dict[DangerType, set[Coordinate]] = field(
        default_factory=_empty_hypotheses
    )
    observed_objects_by_location: dict[Coordinate, frozenset[str]] = field(
        default_factory=dict
    )
    environmental_clues: dict[Coordinate, set[str]] = field(default_factory=dict)
    possible_victims: set[Coordinate] = field(default_factory=set)
    discovered_victims: set[Coordinate] = field(default_factory=set)
    rescued_victims: set[Coordinate] = field(default_factory=set)

    def __post_init__(self) -> None:
        if type(self.rows) is not int or self.rows <= 0:
            raise ValueError(f"rows must be a positive integer, got {self.rows!r}")
        if type(self.cols) is not int or self.cols <= 0:
            raise ValueError(f"cols must be a positive integer, got {self.cols!r}")

        for danger_type in DANGER_TYPES:
            self.known_dangers_by_type.setdefault(danger_type, set())
            self.possible_dangers_by_type.setdefault(danger_type, set())

    @property
    def unknown_locations(self) -> set[Coordinate]:
        all_locations = {
            (row, col)
            for row in range(self.rows)
            for col in range(self.cols)
        }
        known_dangers = self._locations_by_type(self.known_dangers_by_type)
        possible_dangers = self._locations_by_type(self.possible_dangers_by_type)
        return (
            all_locations
            - self.visited_locations
            - self.known_walls
            - self.confirmed_safe_locations
            - known_dangers
            - possible_dangers
        )

    def update_observation(
        self,
        *,
        position: Coordinate,
        terrain: str,
        objects: frozenset[str],
        clues: frozenset[str],
    ) -> None:
        self._validate_position(position)
        if not isinstance(terrain, str) or terrain not in _VALID_TERRAINS:
            raise ValueError(f"Unknown terrain {terrain!r} at {position}")

        observed_dangers = set(objects) & set(DANGER_TYPES)

        if terrain == "wall":
            if objects:
                raise ValueError(f"Wall observation contains objects at {position}")
            self._validate_wall_consistency(position)
            self.known_walls.add(position)
            for hypotheses in self.possible_dangers_by_type.values():
                hypotheses.discard(position)
            self._refresh_possible_victims()
            return

        if position in self.known_walls:
            raise ValueError(f"Known wall reported as traversable: {position}")
        previous_objects = self.observed_objects_by_location.get(position)
        if previous_objects is not None and previous_objects != objects:
            raise ValueError(
                f"Conflicting object observations at {position}: "
                f"{previous_objects} vs {objects}"
            )
        if observed_dangers and position in self.confirmed_safe_locations:
            raise ValueError(
                f"Confirmed safe location contains a danger: {position}"
            )

        inferred_candidates: dict[DangerType, set[Coordinate]] = {}
        for clue in clues:
            danger_type = CLUE_TO_DANGER.get(clue)
            if danger_type is not None:
                inferred_candidates.setdefault(danger_type, set()).update(
                    candidate
                    for candidate in valid_neighbors_8(position, self.rows, self.cols)
                    if candidate not in self.known_walls
                    and candidate not in self.confirmed_safe_locations
                    and candidate not in self.known_dangers_by_type[danger_type]
                    and (
                        danger_type not in _VISIBLE_DANGER_TYPES
                        or candidate not in self.observed_objects_by_location
                        or danger_type
                        in self.observed_objects_by_location.get(
                            candidate, frozenset()
                        )
                    )
                )

        self.visited_locations.add(position)
        self.observed_objects_by_location[position] = objects
        self.environmental_clues.setdefault(position, set()).update(clues)

        if "victim" in objects:
            self.discovered_victims.add(position)
            self.rescued_victims.add(position)

        for danger_type in _VISIBLE_DANGER_TYPES:
            if danger_type not in objects:
                self.possible_dangers_by_type[danger_type].discard(position)

        for danger_type in observed_dangers:
            self.known_dangers_by_type[danger_type].add(position)
            self.possible_dangers_by_type[danger_type].discard(position)

        for danger_type, candidates in inferred_candidates.items():
            self.possible_dangers_by_type[danger_type].update(candidates)
        self._refresh_possible_victims()

    def record_wall(self, position: Coordinate) -> None:
        self._validate_position(position)
        self._validate_wall_consistency(position)

        self.known_walls.add(position)
        for hypotheses in self.possible_dangers_by_type.values():
            hypotheses.discard(position)
        self._refresh_possible_victims()

    def _refresh_possible_victims(self) -> None:
        possible_victims: set[Coordinate] = set()
        for clue_position, clues in self.environmental_clues.items():
            if "victim nearby" not in clues:
                continue
            neighbors = valid_neighbors_8(clue_position, self.rows, self.cols)
            if not self.discovered_victims.isdisjoint(neighbors):
                continue
            possible_victims.update(
                candidate
                for candidate in neighbors
                if candidate not in self.known_walls
                and candidate not in self.discovered_victims
                and (
                    candidate not in self.observed_objects_by_location
                    or "victim"
                    in self.observed_objects_by_location[candidate]
                )
            )
        self.possible_victims = possible_victims

    def confirm_safe(self, position: Coordinate) -> None:
        self._validate_position(position)
        if position in self.known_walls:
            raise ValueError(f"Known wall cannot be confirmed safe: {position}")
        if self._is_known_danger(position):
            raise ValueError(f"Known danger location cannot be safe: {position}")

        self.confirmed_safe_locations.add(position)
        for hypotheses in self.possible_dangers_by_type.values():
            hypotheses.discard(position)

    def _validate_wall_consistency(self, position: Coordinate) -> None:
        if position in self.visited_locations:
            raise ValueError(f"Visited location cannot also be a wall: {position}")
        if position in self.confirmed_safe_locations:
            raise ValueError(f"Confirmed safe location cannot be a wall: {position}")
        if self._is_known_danger(position):
            raise ValueError(f"Known danger location cannot be a wall: {position}")

    def _is_known_danger(self, position: Coordinate) -> bool:
        return any(
            position in locations
            for locations in self.known_dangers_by_type.values()
        )

    @staticmethod
    def _locations_by_type(
        locations_by_type: dict[DangerType, set[Coordinate]],
    ) -> set[Coordinate]:
        return set().union(*locations_by_type.values())

    def _validate_position(self, position: Coordinate) -> None:
        if (
            not isinstance(position, tuple)
            or len(position) != 2
            or any(type(value) is not int for value in position)
        ):
            raise ValueError(f"Invalid grid position: {position!r}")

        row, col = position
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError(f"Position outside knowledge grid: {position}")
