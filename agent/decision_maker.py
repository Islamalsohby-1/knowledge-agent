from dataclasses import dataclass
import math
from typing import Literal

from environment.geometry import Coordinate
from knowledge.inference import InferenceResult
from knowledge.knowledge_base import DangerType, KnowledgeBase
from search.search import NavigationStatus, SearchPlanner, SearchResult

DecisionObjective = Literal["goal", "victim", "explore", "retreat", "stop"]

_ACTIONS_BY_OFFSET: dict[Coordinate, str] = {
    (-1, 0): "up",
    (0, 1): "right",
    (1, 0): "down",
    (0, -1): "left",
}
_CARDINAL_OFFSETS: tuple[Coordinate, ...] = tuple(_ACTIONS_BY_OFFSET)


@dataclass(frozen=True)
class Decision:
    action: str | None
    target: Coordinate | None
    objective: DecisionObjective
    reason: str
    estimated_route_risk: float
    utility: float
    plan: SearchResult | None


@dataclass(frozen=True)
class DecisionStep:
    decision: Decision
    status: NavigationStatus


class DecisionMaker:
    """Choose a route target by balancing reward, path cost, and estimated risk."""

    _GOAL_REWARD = 22.0
    _VICTIM_REWARD = 24.0
    _EXPLORE_REWARD = 1.5
    _INFORMATION_REWARD = 0.25

    def __init__(
        self,
        *,
        risk_threshold: float = 0.6,
        risk_weight: float = 5.0,
        unknown_cell_risk: float = 0.08,
        unmodeled_cell_risk: float = 0.02,
    ) -> None:
        values = {
            "risk_threshold": risk_threshold,
            "risk_weight": risk_weight,
            "unknown_cell_risk": unknown_cell_risk,
            "unmodeled_cell_risk": unmodeled_cell_risk,
        }
        for name, value in values.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0 <= risk_threshold <= 1:
            raise ValueError("risk_threshold must be between 0 and 1")
        if risk_weight < 0:
            raise ValueError("risk_weight cannot be negative")
        for name, value in (
            ("unknown_cell_risk", unknown_cell_risk),
            ("unmodeled_cell_risk", unmodeled_cell_risk),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")

        self.risk_threshold = float(risk_threshold)
        self.risk_weight = float(risk_weight)
        self.unknown_cell_risk = float(unknown_cell_risk)
        self.unmodeled_cell_risk = float(unmodeled_cell_risk)

    def decide(
        self,
        position: Coordinate,
        goal: Coordinate,
        knowledge: KnowledgeBase,
        inference: InferenceResult,
        danger_probabilities: dict[
            DangerType, dict[Coordinate, float]
        ],
        planner: SearchPlanner,
    ) -> Decision:
        if position == goal:
            return Decision(
                action=None,
                target=goal,
                objective="goal",
                reason="The agent is already at the goal.",
                estimated_route_risk=0.0,
                utility=0.0,
                plan=None,
            )

        objectives: list[tuple[DecisionObjective, Coordinate, float]] = [
            ("goal", goal, self._GOAL_REWARD)
        ]
        objectives.extend(
            ("victim", target, self._VICTIM_REWARD)
            for target in sorted(knowledge.possible_victims)
        )
        objectives.extend(
            ("explore", target, self._exploration_reward(target, knowledge))
            for target in sorted(self._frontier_locations(knowledge))
        )

        candidates: list[tuple[float, float, float, Decision]] = []
        unsafe_route_seen = False
        for objective, target, reward in objectives:
            plan = planner.find_path(position, target, knowledge, "astar")
            if plan is None or len(plan.path) < 2:
                continue

            next_step_risk = self._cell_risk(
                plan.path[1], knowledge, inference, danger_probabilities
            )
            if next_step_risk > self.risk_threshold:
                unsafe_route_seen = True
                continue

            route_risk = sum(
                self._cell_risk(cell, knowledge, inference, danger_probabilities)
                for cell in plan.path[1:]
            )
            travel_steps = len(plan.path) - 1
            utility = reward - travel_steps - self.risk_weight * route_risk
            decision = Decision(
                action=self._action_for_step(position, plan.path[1]),
                target=target,
                objective=objective,
                reason=self._reason_for(objective, target, route_risk),
                estimated_route_risk=route_risk,
                utility=utility,
                plan=plan,
            )
            candidates.append((utility, -travel_steps, -route_risk, decision))

        if candidates:
            return max(candidates, key=lambda candidate: candidate[:3])[3]
        if not unsafe_route_seen:
            return Decision(
                action=None,
                target=None,
                objective="stop",
                reason="No goal, victim, or exploration target is reachable.",
                estimated_route_risk=0.0,
                utility=0.0,
                plan=None,
            )
        return self._retreat(
            position, knowledge, inference, danger_probabilities, planner
        )

    def _retreat(
        self,
        position: Coordinate,
        knowledge: KnowledgeBase,
        inference: InferenceResult,
        danger_probabilities: dict[DangerType, dict[Coordinate, float]],
        planner: SearchPlanner,
    ) -> Decision:
        known_dangers = set().union(*knowledge.known_dangers_by_type.values())
        refuges = (
            knowledge.visited_locations | knowledge.confirmed_safe_locations
        ) - knowledge.known_walls - known_dangers - {position}
        candidates = []

        for refuge in sorted(refuges):
            plan = planner.find_path(position, refuge, knowledge, "astar")
            if plan is None or len(plan.path) < 2:
                continue
            route_risk = sum(
                self._cell_risk(
                    cell, knowledge, inference, danger_probabilities
                )
                for cell in plan.path[1:]
            )
            next_step_risk = self._cell_risk(
                plan.path[1], knowledge, inference, danger_probabilities
            )
            score = route_risk + (len(plan.path) - 1) * 0.01
            candidates.append(
                (
                    score,
                    next_step_risk,
                    Decision(
                        action=self._action_for_step(position, plan.path[1]),
                        target=refuge,
                        objective="retreat",
                        reason="No objective has an acceptably safe next step.",
                        estimated_route_risk=route_risk,
                        utility=-score,
                        plan=plan,
                    ),
                )
            )

        if candidates:
            return min(candidates, key=lambda candidate: (candidate[0], candidate[1]))[2]
        return Decision(
            action=None,
            target=None,
            objective="stop",
            reason="No objective or known refuge is reachable safely.",
            estimated_route_risk=0.0,
            utility=0.0,
            plan=None,
        )

    def _cell_risk(
        self,
        position: Coordinate,
        knowledge: KnowledgeBase,
        inference: InferenceResult,
        danger_probabilities: dict[
            DangerType, dict[Coordinate, float]
        ],
    ) -> float:
        if any(
            position in locations
            for locations in knowledge.known_dangers_by_type.values()
        ):
            return 1.0
        if position in knowledge.confirmed_safe_locations:
            return 0.0
        if any(
            position in locations
            for locations in inference.entailed_locations_by_type.values()
        ):
            return 1.0

        modeled_probabilities = [
            probabilities[position]
            for probabilities in danger_probabilities.values()
            if position in probabilities
        ]
        if modeled_probabilities:
            risk = 1.0
            for probability in modeled_probabilities:
                risk *= 1.0 - probability
            return 1.0 - risk
        if position in knowledge.unknown_locations:
            return self.unknown_cell_risk
        return self.unmodeled_cell_risk

    @staticmethod
    def _frontier_locations(knowledge: KnowledgeBase) -> set[Coordinate]:
        frontier: set[Coordinate] = set()
        for row, col in knowledge.visited_locations:
            for row_offset, col_offset in _CARDINAL_OFFSETS:
                neighbor = (row + row_offset, col + col_offset)
                if neighbor in knowledge.unknown_locations:
                    frontier.add(neighbor)
        return frontier

    def _exploration_reward(
        self, target: Coordinate, knowledge: KnowledgeBase
    ) -> float:
        row, col = target
        information_gain = sum(
            (row + row_offset, col + col_offset) in knowledge.unknown_locations
            for row_offset, col_offset in _CARDINAL_OFFSETS
        )
        return self._EXPLORE_REWARD + self._INFORMATION_REWARD * information_gain

    @staticmethod
    def _action_for_step(
        current: Coordinate, next_position: Coordinate
    ) -> str:
        offset = (
            next_position[0] - current[0],
            next_position[1] - current[1],
        )
        try:
            return _ACTIONS_BY_OFFSET[offset]
        except KeyError as error:
            raise ValueError(
                f"Planned step is not cardinal-adjacent: {current} to {next_position}"
            ) from error

    @staticmethod
    def _reason_for(
        objective: DecisionObjective,
        target: Coordinate,
        route_risk: float,
    ) -> str:
        if objective == "goal":
            description = "Make progress toward the goal"
        elif objective == "victim":
            description = "Investigate a possible victim location"
        else:
            description = "Explore an unknown frontier"
        return f"{description} at {target}; estimated route risk is {route_risk:.2f}."
