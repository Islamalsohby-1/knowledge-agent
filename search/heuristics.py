from environment.geometry import Coordinate


def manhattan_distance(start: Coordinate, goal: Coordinate) -> int:
    return abs(start[0] - goal[0]) + abs(start[1] - goal[1])
