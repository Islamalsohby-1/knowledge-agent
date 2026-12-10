from dataclasses import dataclass

from environment.geometry import valid_neighbors_8
from environment.world import World


@dataclass(frozen=True)
class SensorReading:
    terrain: str
    objects: frozenset[str]
    clues: frozenset[str]


class Sensor:
    def __init__(self, world: World) -> None:
        self.world = world

    def perceive(self, position: tuple[int, int]) -> SensorReading:
        cell = self.world.get_cell(*position)
        visible_objects = frozenset(cell.objects - {"mine"})

        nearby_objects: set[str] = set()
        for neighbor in valid_neighbors_8(
            position, self.world.rows, self.world.cols
        ):
            nearby_objects.update(self.world.get_cell(*neighbor).objects)

        clues: set[str] = set()
        if "dog" in nearby_objects:
            clues.add("dog nearby")
        if "grenade" in nearby_objects:
            clues.add("grenade nearby")
        if "victim" in nearby_objects:
            clues.add("victim nearby")

        return SensorReading(
            terrain=cell.terrain,
            objects=visible_objects,
            clues=frozenset(clues),
        )