from dataclasses import dataclass
from pathlib import Path
import sys
from typing import ClassVar

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from environment.world import World


@dataclass(frozen=True)
class Observation:
    position: tuple[int, int]
    terrain: str
    objects: frozenset[str]
    at_goal: bool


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
        self.position = world.start

    def perceive(self) -> Observation:
        cell = self.world.get_cell(*self.position)
        visible_objects = frozenset(cell.objects - {"mine"})

        return Observation(
            position=self.position,
            terrain=cell.terrain,
            objects=visible_objects,
            at_goal=self.position == self.world.goal,
        )

    def act(self, action: str) -> bool:
        if action not in self._MOVES:
            choices = ", ".join(self._MOVES)
            raise ValueError(f"Unknown action {action!r}; choose from {choices}")

        row_delta, col_delta = self._MOVES[action]
        row, col = self.position
        next_position = (row + row_delta, col + col_delta)

        if not self.world.is_valid_position(next_position):
            return False

        self.position = next_position
        return True


def main() -> None:
    from environment.world import build_world

    agent = Agent(build_world())
    print(agent.perceive())


if __name__ == "__main__":
    main()
