from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from environment.geometry import valid_neighbors_8
from knowledge.knowledge_base import (
    CLUE_TO_DANGER,
    DANGER_TYPES,
    DangerType,
    KnowledgeBase,
)

Coordinate = tuple[int, int]
Literal = tuple[Coordinate, bool]
Clause = tuple[Literal, ...]
CNF = tuple[Clause, ...]


class InconsistentKnowledgeError(ValueError):
    pass


@dataclass(frozen=True)
class InferenceResult:
    candidate_locations_by_type: dict[DangerType, frozenset[Coordinate]]
    possible_locations_by_type: dict[DangerType, frozenset[Coordinate]]
    entailed_locations_by_type: dict[DangerType, frozenset[Coordinate]]
    impossible_locations_by_type: dict[DangerType, frozenset[Coordinate]]


class InferenceEngine:
    def infer(self, knowledge: KnowledgeBase) -> InferenceResult:
        candidates_by_type: dict[DangerType, frozenset[Coordinate]] = {}
        possible_by_type: dict[DangerType, frozenset[Coordinate]] = {}
        entailed_by_type: dict[DangerType, frozenset[Coordinate]] = {}
        impossible_by_type: dict[DangerType, frozenset[Coordinate]] = {}

        for danger_type in DANGER_TYPES:
            candidates, cnf = self._build_cnf(knowledge, danger_type)
            if not self._is_satisfiable(cnf):
                raise InconsistentKnowledgeError(
                    f"No model satisfies the {danger_type!r} constraints"
                )

            possible: set[Coordinate] = set()
            entailed: set[Coordinate] = set()
            impossible: set[Coordinate] = set()
            for position in candidates:
                if not self._is_satisfiable(cnf, (position, True)):
                    impossible.add(position)
                    continue

                possible.add(position)
                if not self._is_satisfiable(cnf, (position, False)):
                    entailed.add(position)

            candidates_by_type[danger_type] = frozenset(candidates)
            possible_by_type[danger_type] = frozenset(possible)
            entailed_by_type[danger_type] = frozenset(entailed)
            impossible_by_type[danger_type] = frozenset(impossible)

        return InferenceResult(
            candidate_locations_by_type=candidates_by_type,
            possible_locations_by_type=possible_by_type,
            entailed_locations_by_type=entailed_by_type,
            impossible_locations_by_type=impossible_by_type,
        )

    def estimate_probabilities(
        self, knowledge: KnowledgeBase
    ) -> dict[DangerType, dict[Coordinate, float]]:
        """Return marginals under a uniform distribution over satisfying models."""
        probabilities: dict[DangerType, dict[Coordinate, float]] = {}
        for danger_type in DANGER_TYPES:
            candidates, cnf = self._build_cnf(knowledge, danger_type)
            variables = frozenset(candidates)
            model_counter = self._model_counter(variables)
            model_count = model_counter(cnf)
            if model_count == 0:
                raise InconsistentKnowledgeError(
                    f"No model satisfies the {danger_type!r} constraints"
                )

            type_probabilities = {}
            for position in candidates:
                positive_models = model_counter(cnf + (((position, True),),))
                type_probabilities[position] = positive_models / model_count
            probabilities[danger_type] = type_probabilities

        return probabilities

    def _build_cnf(
        self, knowledge: KnowledgeBase, danger_type: DangerType
    ) -> tuple[set[Coordinate], CNF]:
        clue_clauses: list[Clause] = []
        candidates: set[Coordinate] = set(
            knowledge.known_dangers_by_type[danger_type]
        )

        for clue_position, clues in knowledge.environmental_clues.items():
            if not any(CLUE_TO_DANGER.get(clue) == danger_type for clue in clues):
                continue
            neighbors = valid_neighbors_8(
                clue_position, knowledge.rows, knowledge.cols
            )
            candidates.update(neighbors)
            clue_clauses.append(tuple((neighbor, True) for neighbor in neighbors))

        clauses: list[Clause] = list(clue_clauses)
        for position in knowledge.known_walls | knowledge.confirmed_safe_locations:
            if position in candidates:
                clauses.append(((position, False),))

        for position in candidates & knowledge.observed_objects_by_location.keys():
            if (
                danger_type in {"dog", "grenade", "trap"}
                and danger_type
                not in knowledge.observed_objects_by_location[position]
            ):
                clauses.append(((position, False),))

        for position in knowledge.known_dangers_by_type[danger_type]:
            clauses.append(((position, True),))

        return candidates, tuple(clauses)

    @classmethod
    def _is_satisfiable(
        cls, cnf: CNF, assumption: Literal | None = None
    ) -> bool:
        clauses = cnf if assumption is None else cnf + ((assumption,),)
        return cls._search(clauses, {})

    @staticmethod
    def _model_counter(
        variables: frozenset[Coordinate],
    ) -> Callable[[CNF], int]:
        @lru_cache(maxsize=None)
        def count_models(
            clauses: CNF,
            remaining_variables: frozenset[Coordinate],
        ) -> int:

            while True:
                simplified: list[Clause] = []
                units: list[Literal] = []
                for clause in clauses:
                    if not clause:
                        return 0
                    if len(clause) == 1:
                        units.append(clause[0])
                    else:
                        simplified.append(clause)

                if units:
                    forced: dict[Coordinate, bool] = {}
                    for position, value in units:
                        if position in forced and forced[position] != value:
                            return 0
                        forced[position] = value

                    for position, value in forced.items():
                        if position not in remaining_variables:
                            return 0
                        remaining_variables = remaining_variables - {position}
                        reduced: list[Clause] = []
                        for clause in clauses:
                            if (position, value) in clause:
                                continue
                            new_clause = tuple(
                                literal
                                for literal in clause
                                if literal[0] != position
                            )
                            if not new_clause:
                                return 0
                            reduced.append(new_clause)
                        clauses = tuple(reduced)
                    continue

                if not simplified:
                    return 1 << len(remaining_variables)

                active_variables = frozenset(
                    position
                    for clause in simplified
                    for position, _ in clause
                )
                free_variables = remaining_variables - active_variables
                parents = {position: position for position in active_variables}

                def find(position: Coordinate) -> Coordinate:
                    while parents[position] != position:
                        parents[position] = parents[parents[position]]
                        position = parents[position]
                    return position

                for clause in simplified:
                    first = find(clause[0][0])
                    for position, _ in clause[1:]:
                        other = find(position)
                        if first != other:
                            parents[other] = first

                component_variables: dict[Coordinate, set[Coordinate]] = {}
                for position in active_variables:
                    component_variables.setdefault(find(position), set()).add(
                        position
                    )

                component_clauses: dict[Coordinate, list[Clause]] = {
                    root: [] for root in component_variables
                }
                for clause in simplified:
                    component_clauses[find(clause[0][0])].append(clause)

                if len(component_variables) > 1:
                    component_count = 1
                    for root, component in component_variables.items():
                        component_count *= count_models(
                            tuple(component_clauses[root]),
                            frozenset(component),
                        )
                    return (1 << len(free_variables)) * component_count

                position = min(simplified, key=len)[0][0]
                total = 0
                for value in (True, False):
                    branch_clauses: list[Clause] = []
                    branch_is_valid = True
                    for clause in simplified:
                        if (position, value) in clause:
                            continue
                        remaining = tuple(
                            literal
                            for literal in clause
                            if literal[0] != position
                        )
                        if not remaining:
                            branch_is_valid = False
                            break
                        branch_clauses.append(remaining)
                    if not branch_is_valid:
                        continue
                    total += count_models(
                        tuple(branch_clauses),
                        active_variables - {position},
                    )
                return (1 << len(free_variables)) * total

        def count(cnf: CNF) -> int:
            return count_models(cnf, variables)

        return count

    @classmethod
    def _search(
        cls,
        clauses: CNF,
        assignment: dict[Coordinate, bool],
    ) -> bool:
        while True:
            simplified: list[Clause] = []
            units: list[Literal] = []

            for clause in clauses:
                remaining: list[Literal] = []
                satisfied = False
                for position, value in clause:
                    assigned_value = assignment.get(position)
                    if assigned_value is None:
                        remaining.append((position, value))
                    elif assigned_value == value:
                        satisfied = True
                        break

                if satisfied:
                    continue
                if not remaining:
                    return False
                if len(remaining) == 1:
                    units.append(remaining[0])
                else:
                    simplified.append(tuple(remaining))

            if units:
                changed = False
                for position, value in units:
                    assigned_value = assignment.get(position)
                    if assigned_value is not None and assigned_value != value:
                        return False
                    if assigned_value is None:
                        assignment[position] = value
                        changed = True
                if changed:
                    continue
                return False

            if not simplified:
                return True

            position = min(simplified, key=len)[0][0]
            for value in (True, False):
                branch = assignment.copy()
                branch[position] = value
                if cls._search(clauses, branch):
                    return True
            return False
