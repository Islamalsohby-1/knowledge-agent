from dataclasses import dataclass
from enum import Enum
import math
import random
from typing import Iterable

from agent.agent import Agent
from environment.geometry import Coordinate
from environment.world import World
from search.search import NavigationStatus

_HAZARDS = frozenset({"dog", "grenade", "mine", "trap"})


class EpisodeStatus(str, Enum):
    GOAL_REACHED = "goal_reached"
    NO_PATH = "no_path"
    STEP_LIMIT = "step_limit"
    DIED = "died"


@dataclass(frozen=True)
class EpisodeResult:
    status: EpisodeStatus
    moves: int
    decisions: int
    victims_rescued: int
    total_victims: int
    survived: bool
    positions: tuple[Coordinate, ...]

    @property
    def succeeded(self) -> bool:
        return self.status == EpisodeStatus.GOAL_REACHED


@dataclass(frozen=True)
class EvaluationReport:
    episodes: tuple[EpisodeResult, ...]
    success_rate: float
    average_path_length: float
    average_victims_rescued: float
    victim_rescue_rate: float
    survival_rate: float
    decision_efficiency: float


class Evaluator:
    """Run independent episodes and aggregate success, risk, and efficiency."""

    def __init__(self, max_steps_per_episode: int | None = None) -> None:
        if max_steps_per_episode is not None and (
            type(max_steps_per_episode) is not int
            or max_steps_per_episode <= 0
        ):
            raise ValueError(
                "max_steps_per_episode must be a positive integer or None"
            )
        self.max_steps_per_episode = max_steps_per_episode

    def evaluate(self, worlds: Iterable[World]) -> EvaluationReport:
        world_list = list(worlds)
        if not world_list:
            raise ValueError("At least one world is required for evaluation")

        episodes = tuple(self._run_episode(world) for world in world_list)
        successful = [
            episode for episode in episodes if episode.succeeded
        ]
        total_victims = sum(episode.total_victims for episode in episodes)
        rescued_victims = sum(episode.victims_rescued for episode in episodes)
        total_decisions = sum(episode.decisions for episode in episodes)
        total_moves = sum(episode.moves for episode in episodes)

        return EvaluationReport(
            episodes=episodes,
            success_rate=len(successful) / len(episodes),
            average_path_length=(
                sum(episode.moves for episode in successful) / len(successful)
                if successful
                else 0.0
            ),
            average_victims_rescued=(
                rescued_victims / len(episodes)
            ),
            victim_rescue_rate=(
                rescued_victims / total_victims if total_victims else 0.0
            ),
            survival_rate=sum(episode.survived for episode in episodes)
            / len(episodes),
            decision_efficiency=(
                total_moves / total_decisions if total_decisions else 0.0
            ),
        )

    def _run_episode(self, world: World) -> EpisodeResult:
        agent = Agent(world)
        positions = [world.start]
        total_victims = sum(
            "victim" in cell.objects
            for row in world.grid
            for cell in row
        )
        moves = 0
        decisions = 0
        survived = not self._is_hazard(world, world.start)
        max_steps = self.max_steps_per_episode
        if max_steps is None:
            max_steps = world.rows * world.cols * 4

        if not survived:
            status = EpisodeStatus.DIED
        else:
            status = EpisodeStatus.STEP_LIMIT
            for _ in range(max_steps):
                step = agent.step_by_decision()
                decisions += 1

                if step.status == NavigationStatus.MOVED:
                    moves += 1
                    positions.append(agent.position)
                    if self._is_hazard(world, agent.position):
                        survived = False
                        status = EpisodeStatus.DIED
                        break
                elif step.status == NavigationStatus.AT_GOAL:
                    status = EpisodeStatus.GOAL_REACHED
                    break
                elif step.status == NavigationStatus.NO_PATH:
                    status = EpisodeStatus.NO_PATH
                    break

        return EpisodeResult(
            status=status,
            moves=moves,
            decisions=decisions,
            victims_rescued=len(agent.knowledge_base.rescued_victims),
            total_victims=total_victims,
            survived=survived,
            positions=tuple(positions),
        )

    @staticmethod
    def _is_hazard(world: World, position: Coordinate) -> bool:
        return bool(world.get_cell(*position).objects & _HAZARDS)


def generate_random_worlds(
    count: int,
    *,
    rows: int = 10,
    cols: int = 10,
    seed: int | None = None,
    wall_probability: float = 0.12,
    dog_count: int = 3,
    grenade_count: int = 3,
    mine_count: int = 4,
    trap_count: int = 4,
    victim_count: int = 3,
) -> list[World]:
    if type(count) is not int or count <= 0:
        raise ValueError(f"count must be a positive integer, got {count!r}")
    if type(rows) is not int or rows < 2:
        raise ValueError(f"rows must be an integer of at least 2, got {rows!r}")
    if type(cols) is not int or cols < 2:
        raise ValueError(f"cols must be an integer of at least 2, got {cols!r}")
    if (
        type(wall_probability) not in (int, float)
        or not math.isfinite(wall_probability)
        or not 0 <= wall_probability <= 1
    ):
        raise ValueError("wall_probability must be between 0 and 1")

    object_counts = (
        ("dog", dog_count),
        ("grenade", grenade_count),
        ("mine", mine_count),
        ("trap", trap_count),
        ("victim", victim_count),
    )
    if any(type(object_count) is not int or object_count < 0
           for _, object_count in object_counts):
        raise ValueError("Object counts must be non-negative integers")

    start = (0, 0)
    goal = (rows - 1, cols - 1)
    candidates = [
        (row, col)
        for row in range(rows)
        for col in range(cols)
        if (row, col) not in {start, goal}
    ]
    total_objects = sum(object_count for _, object_count in object_counts)
    if total_objects > len(candidates):
        raise ValueError(
            "The grid does not have enough non-start/non-goal cells "
            "for the requested objects"
        )

    rng = random.Random(seed)
    worlds = []
    for _ in range(count):
        world = World(rows=rows, cols=cols, start=start, goal=goal)
        requested_walls = sum(
            rng.random() < wall_probability for _ in candidates
        )
        wall_count = min(requested_walls, len(candidates) - total_objects)
        walls = set(rng.sample(candidates, wall_count))
        for row, col in walls:
            world.add_wall(row, col)

        open_cells = [position for position in candidates if position not in walls]
        object_positions = rng.sample(open_cells, total_objects)
        position_index = 0
        for object_name, object_count in object_counts:
            for _ in range(object_count):
                row, col = object_positions[position_index]
                world.add_object(row, col, object_name)
                position_index += 1
        worlds.append(world)

    return worlds


def main() -> None:
    report = Evaluator().evaluate(
        generate_random_worlds(count=20, seed=42)
    )
    print(f"Episodes: {len(report.episodes)}")
    print(f"Success rate: {report.success_rate:.1%}")
    print(f"Average successful path length: {report.average_path_length:.2f}")
    print(f"Average victims rescued: {report.average_victims_rescued:.2f}")
    print(f"Victim rescue rate: {report.victim_rescue_rate:.1%}")
    print(f"Agent survival rate: {report.survival_rate:.1%}")
    print(f"Decision efficiency: {report.decision_efficiency:.1%}")


if __name__ == "__main__":
    main()
