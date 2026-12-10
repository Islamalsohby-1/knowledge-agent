from dataclasses import dataclass
from pathlib import Path
import sys
from typing import ClassVar

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sensors import Sensor
else:
    from .sensors import Sensor

from environment.world import World
from agent.decision_maker import Decision, DecisionMaker, DecisionStep
from knowledge.inference import InferenceEngine, InferenceResult
from knowledge.knowledge_base import KnowledgeBase
from search.search import (
    NavigationStatus,
    NavigationStep,
    SearchAlgorithm,
    SearchPlanner,
    SearchResult,
)


@dataclass(frozen=True)
class Observation:
    position: tuple[int, int]
    terrain: str
    objects: frozenset[str]
    at_goal: bool
    clues: frozenset[str] = frozenset()


class Agent:
    _MOVES: ClassVar[dict[str, tuple[int, int]]] = {
        "up": (-1, 0),
        "right": (0, 1),
        "down": (1, 0),
        "left": (0, -1),
    }

    def __init__(self, world: World) -> None:
        if not world.is_valid_position(world.start):
            raise ValueError(f"Invalid starting position: {world.start}")

        self.world = world
        self.sensor = Sensor(world)
        self.knowledge_base = KnowledgeBase(world.rows, world.cols)
        self.inference_engine = InferenceEngine()
        self.search_planner = SearchPlanner()
        self.decision_maker = DecisionMaker()
        self.position = world.start

    def perceive(self) -> Observation:
        reading = self.sensor.perceive(self.position)

        observation = Observation(
            position=self.position,
            terrain=reading.terrain,
            objects=reading.objects,
            at_goal=self.position == self.world.goal,
            clues=reading.clues,
        )
        self.knowledge_base.update_observation(
            position=observation.position,
            terrain=observation.terrain,
            objects=observation.objects,
            clues=observation.clues,
        )
        return observation

    def infer(self) -> InferenceResult:
        return self.inference_engine.infer(self.knowledge_base)

    def plan_route(self, algorithm: SearchAlgorithm = "astar") -> SearchResult | None:
        return self.search_planner.find_path(
            self.position,
            self.world.goal,
            self.knowledge_base,
            algorithm,
        )

    def decide(self) -> Decision:
        self.perceive()
        inference = self.infer()
        probabilities = self.inference_engine.estimate_probabilities(
            self.knowledge_base
        )
        return self.decision_maker.decide(
            position=self.position,
            goal=self.world.goal,
            knowledge=self.knowledge_base,
            inference=inference,
            danger_probabilities=probabilities,
            planner=self.search_planner,
        )

    def step_by_decision(self) -> DecisionStep:
        decision = self.decide()
        if decision.action is None:
            status = (
                NavigationStatus.AT_GOAL
                if self.position == self.world.goal
                else NavigationStatus.NO_PATH
            )
            return DecisionStep(decision, status)
        if not self.act(decision.action):
            return DecisionStep(decision, NavigationStatus.BLOCKED)
        self.perceive()
        return DecisionStep(decision, NavigationStatus.MOVED)

    def step_toward_goal(
        self, algorithm: SearchAlgorithm = "astar"
    ) -> NavigationStep:
        """Perceive, plan, and attempt one move; call again to replan."""
        self.perceive()
        plan = self.plan_route(algorithm)
        if plan is None:
            return NavigationStep(NavigationStatus.NO_PATH, None)
        if len(plan.path) == 1:
            return NavigationStep(NavigationStatus.AT_GOAL, plan)

        next_position = plan.path[1]
        row_delta = next_position[0] - self.position[0]
        col_delta = next_position[1] - self.position[1]
        action = next(
            name
            for name, delta in self._MOVES.items()
            if delta == (row_delta, col_delta)
        )
        if not self.act(action):
            return NavigationStep(NavigationStatus.BLOCKED, plan)

        self.perceive()
        return NavigationStep(NavigationStatus.MOVED, plan)

    def act(self, action: str) -> bool:
        if action not in self._MOVES:
            choices = ", ".join(self._MOVES)
            raise ValueError(f"Unknown action {action!r}; choose from {choices}")

        row_delta, col_delta = self._MOVES[action]
        row, col = self.position
        next_position = (row + row_delta, col + col_delta)

        if not self.world.is_valid_position(next_position):
            next_row, next_col = next_position
            if (
                0 <= next_row < self.world.rows
                and 0 <= next_col < self.world.cols
            ):
                self.knowledge_base.record_wall(next_position)
            return False

        self.position = next_position
        return True


def main() -> None:
    from environment.world import build_world

    agent = Agent(build_world())
    print(agent.perceive())
    print(agent.act("right"))
    print(agent.perceive())
    possible_dogs = sorted(agent.infer().possible_locations_by_type["dog"])
    print(f"Possible dog locations: {possible_dogs}")

if __name__ == "__main__":
    main()

