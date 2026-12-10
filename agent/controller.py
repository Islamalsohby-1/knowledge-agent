from dataclasses import dataclass
from enum import Enum

from agent.agent import Agent
from agent.decision_maker import DecisionStep
from environment.geometry import Coordinate
from search.search import NavigationStatus


class RunStatus(str, Enum):
    GOAL_REACHED = "goal_reached"
    NO_PATH = "no_path"
    STEP_LIMIT = "step_limit"


@dataclass(frozen=True)
class ControllerResult:
    status: RunStatus
    steps: tuple[DecisionStep, ...]
    final_position: Coordinate
    rescued_victims: frozenset[Coordinate]

    @property
    def iterations(self) -> int:
        return len(self.steps)

    @property
    def moves_made(self) -> int:
        return sum(step.status == NavigationStatus.MOVED for step in self.steps)


class Controller:
    """Run perception, reasoning, decision, and movement until termination."""

    def __init__(self, agent: Agent, max_steps: int | None = None) -> None:
        if max_steps is None:
            max_steps = agent.world.rows * agent.world.cols * 4
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}")

        self.agent = agent
        self.max_steps = max_steps

    def run(self) -> ControllerResult:
        steps: list[DecisionStep] = []
        for _ in range(self.max_steps):
            step = self.agent.step_by_decision()
            steps.append(step)

            if step.status == NavigationStatus.AT_GOAL:
                return self._result(RunStatus.GOAL_REACHED, steps)
            if step.status == NavigationStatus.NO_PATH:
                return self._result(RunStatus.NO_PATH, steps)

        return self._result(RunStatus.STEP_LIMIT, steps)

    def _result(
        self,
        status: RunStatus,
        steps: list[DecisionStep],
    ) -> ControllerResult:
        return ControllerResult(
            status=status,
            steps=tuple(steps),
            final_position=self.agent.position,
            rescued_victims=frozenset(self.agent.knowledge_base.rescued_victims),
        )
