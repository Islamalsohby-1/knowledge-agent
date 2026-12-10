from collections import deque
from dataclasses import dataclass
from enum import Enum
from heapq import heappop, heappush
from itertools import count
import math
from typing import Literal

from environment.geometry import Coordinate
from knowledge.knowledge_base import KnowledgeBase
from .heuristics import manhattan_distance

SearchAlgorithm = Literal["bfs", "dfs", "ucs", "astar"]

_ALGORITHMS: tuple[SearchAlgorithm, ...] = ("bfs", "dfs", "ucs", "astar")
_CARDINAL_OFFSETS: tuple[Coordinate, ...] = (
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
)


@dataclass(frozen=True)
class SearchResult:
    path: tuple[Coordinate, ...]
    cost: float
    algorithm: SearchAlgorithm
    expanded_nodes: int


class NavigationStatus(str, Enum):
    MOVED = "moved"
    AT_GOAL = "at_goal"
    NO_PATH = "no_path"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class NavigationStep:
    status: NavigationStatus
    plan: SearchResult | None


class SearchPlanner:
    """Plan with the agent's known map; unobserved cells are optimistically open."""

    def __init__(self, possible_danger_penalty: float = 4.0) -> None:
        if (
            not isinstance(possible_danger_penalty, (int, float))
            or not math.isfinite(possible_danger_penalty)
            or possible_danger_penalty < 0
        ):
            raise ValueError("possible_danger_penalty must be a finite non-negative number")
        self.possible_danger_penalty = float(possible_danger_penalty)

    def find_path(
        self,
        start: Coordinate,
        goal: Coordinate,
        knowledge: KnowledgeBase,
        algorithm: SearchAlgorithm = "astar",
    ) -> SearchResult | None:
        if algorithm not in _ALGORITHMS:
            choices = ", ".join(_ALGORITHMS)
            raise ValueError(f"Unknown search algorithm {algorithm!r}; choose from {choices}")

        self._validate_position(start, knowledge)
        self._validate_position(goal, knowledge)

        known_dangers = set().union(*knowledge.known_dangers_by_type.values())
        possible_dangers = set().union(*knowledge.possible_dangers_by_type.values())

        if start in knowledge.known_walls:
            return None
        if start == goal:
            return SearchResult((start,), 0.0, algorithm, 0)
        if goal in knowledge.known_walls or goal in known_dangers:
            return None

        if algorithm in ("bfs", "dfs"):
            came_from, expanded_nodes = self._unweighted_search(
                start, goal, knowledge, known_dangers, algorithm
            )
            if goal not in came_from:
                return None
            path = self._reconstruct_path(came_from, goal)
            return SearchResult(
                path=path,
                cost=float(len(path) - 1),
                algorithm=algorithm,
                expanded_nodes=expanded_nodes,
            )

        came_from, costs, expanded_nodes = self._weighted_search(
            start,
            goal,
            knowledge,
            known_dangers,
            possible_dangers,
            algorithm,
        )
        if goal not in came_from:
            return None
        return SearchResult(
            path=self._reconstruct_path(came_from, goal),
            cost=costs[goal],
            algorithm=algorithm,
            expanded_nodes=expanded_nodes,
        )

    def _unweighted_search(
        self,
        start: Coordinate,
        goal: Coordinate,
        knowledge: KnowledgeBase,
        known_dangers: set[Coordinate],
        algorithm: SearchAlgorithm,
    ) -> tuple[dict[Coordinate, Coordinate | None], int]:
        came_from: dict[Coordinate, Coordinate | None] = {start: None}
        if algorithm == "bfs":
            frontier: deque[Coordinate] | list[Coordinate] = deque([start])
        else:
            frontier = [start]

        expanded_nodes = 0
        while frontier:
            current = frontier.popleft() if isinstance(frontier, deque) else frontier.pop()
            expanded_nodes += 1
            if current == goal:
                break

            neighbors = self._neighbors(current, knowledge, known_dangers, start)
            if algorithm == "dfs":
                neighbors.reverse()
            for neighbor in neighbors:
                if neighbor in came_from:
                    continue
                came_from[neighbor] = current
                frontier.append(neighbor)

        return came_from, expanded_nodes

    def _weighted_search(
        self,
        start: Coordinate,
        goal: Coordinate,
        knowledge: KnowledgeBase,
        known_dangers: set[Coordinate],
        possible_dangers: set[Coordinate],
        algorithm: SearchAlgorithm,
    ) -> tuple[
        dict[Coordinate, Coordinate | None],
        dict[Coordinate, float],
        int,
    ]:
        came_from: dict[Coordinate, Coordinate | None] = {start: None}
        costs: dict[Coordinate, float] = {start: 0.0}
        tie_breaker = count()
        frontier: list[tuple[float, int, float, Coordinate]] = [
            (0.0, next(tie_breaker), 0.0, start)
        ]
        expanded_nodes = 0

        while frontier:
            _, _, current_cost, current = heappop(frontier)
            if current_cost > costs[current]:
                continue
            expanded_nodes += 1
            if current == goal:
                break

            for neighbor in self._neighbors(current, knowledge, known_dangers, start):
                step_cost = 1.0
                if neighbor in possible_dangers:
                    step_cost += self.possible_danger_penalty
                new_cost = current_cost + step_cost
                if new_cost >= costs.get(neighbor, math.inf):
                    continue

                costs[neighbor] = new_cost
                came_from[neighbor] = current
                priority = new_cost
                if algorithm == "astar":
                    priority += manhattan_distance(neighbor, goal)
                heappush(
                    frontier,
                    (priority, next(tie_breaker), new_cost, neighbor),
                )

        return came_from, costs, expanded_nodes

    @staticmethod
    def _neighbors(
        position: Coordinate,
        knowledge: KnowledgeBase,
        known_dangers: set[Coordinate],
        start: Coordinate,
    ) -> list[Coordinate]:
        row, col = position
        neighbors = []
        for row_offset, col_offset in _CARDINAL_OFFSETS:
            neighbor = (row + row_offset, col + col_offset)
            next_row, next_col = neighbor
            if not (0 <= next_row < knowledge.rows and 0 <= next_col < knowledge.cols):
                continue
            if neighbor in knowledge.known_walls:
                continue
            if neighbor in known_dangers and neighbor != start:
                continue
            neighbors.append(neighbor)
        return neighbors

    @staticmethod
    def _validate_position(position: Coordinate, knowledge: KnowledgeBase) -> None:
        if (
            not isinstance(position, tuple)
            or len(position) != 2
            or any(type(value) is not int for value in position)
        ):
            raise ValueError(f"Invalid grid position: {position!r}")
        row, col = position
        if not (0 <= row < knowledge.rows and 0 <= col < knowledge.cols):
            raise ValueError(f"Position outside knowledge grid: {position}")

    @staticmethod
    def _reconstruct_path(
        came_from: dict[Coordinate, Coordinate | None],
        goal: Coordinate,
    ) -> tuple[Coordinate, ...]:
        path = []
        current: Coordinate | None = goal
        while current is not None:
            path.append(current)
            current = came_from[current]
        path.reverse()
        return tuple(path)
