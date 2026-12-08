
from dataclasses import dataclass, field


# ==========================================
# 1. CELL REPRESENTATION
# ==========================================

@dataclass
class Cell:
    row: int
    col: int
    terrain: str = "floor"
    objects: set[str] = field(default_factory=set)

    @property
    def is_wall(self) -> bool:
        return self.terrain == "wall"

    @property
    def is_empty(self) -> bool:
        return self.terrain == "floor" and not self.objects

    def add_object(self, obj: str) -> None:
        if self.is_wall:
            raise ValueError(
                f"Cannot place {obj} inside wall at ({self.row}, {self.col})"
            )
        self.objects.add(obj)


# ==========================================
# 2. WORLD REPRESENTATION
# ==========================================

@dataclass
class World:
    rows: int = 10
    cols: int = 10
    start: tuple[int, int] = (0, 0)
    goal: tuple[int, int] = (9, 9)
    grid: list[list[Cell]] = field(init=False)

    def __post_init__(self):
        self.grid = [
            [Cell(row, col) for col in range(self.cols)]
            for row in range(self.rows)
        ]

    def get_cell(self, row: int, col: int) -> Cell:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise IndexError(f"Invalid coordinate: ({row}, {col})")

        return self.grid[row][col]

    def add_wall(self, row: int, col: int) -> None:
        cell = self.get_cell(row, col)

        if cell.objects:
            raise ValueError(f"Wall conflicts with objects at ({row}, {col})")

        cell.terrain = "wall"

    def add_object(self, row: int, col: int, obj: str) -> None:
        self.get_cell(row, col).add_object(obj)

    def is_valid_position(self, position: tuple[int, int]) -> bool:
        row, col = position

        return (
            0 <= row < self.rows
            and 0 <= col < self.cols
            and not self.get_cell(row, col).is_wall
        )


# ==========================================
# 3. BUILD THE STATIC WORLD
# ==========================================

def build_world() -> World:

    world = World()

    # Walls
    walls = [
        (0, 4),
        (1, 4),
        (2, 8),
        (3, 1), (3, 7),
        (4, 1), (4, 7),
        (5, 2), (5, 7),
        (6, 2), (6, 8),
        (7, 4), (7, 8),
        (8, 4), (8, 8),
    ]

    for row, col in walls:
        world.add_wall(row, col)

    # Dogs
    dogs = [
        (1, 2),
        (4, 5),
        (7, 6),
    ]

    for row, col in dogs:
        world.add_object(row, col, "dog")

    # Grenades
    grenades = [
        (2, 6),
        (5, 5),
        (8, 1),
    ]

    for row, col in grenades:
        world.add_object(row, col, "grenade")

    # Hidden mines
    mines = [
        (3, 3),
        (4, 8),
        (6, 5),
        (8, 6),
    ]

    for row, col in mines:
        world.add_object(row, col, "mine")

    # Traps
    traps = [
        (1, 7),
        (3, 8),
        (6, 3),
        (8, 3),
    ]

    for row, col in traps:
        world.add_object(row, col, "trap")

    # Victims
    victims = [
        (2, 2),
        (5, 8),
        (7, 1),
    ]

    for row, col in victims:
        world.add_object(row, col, "victim")

    # Validate start and goal
    if not world.is_valid_position(world.start):
        raise ValueError("Invalid starting position")

    if not world.is_valid_position(world.goal):
        raise ValueError("Invalid goal position")

    return world


# ==========================================
# 4. WORLD REPRESENTATION IN THE TERMINAL
# ==========================================

def get_symbol(world: World, row: int, col: int) -> str:

    position = (row, col)
    cell = world.get_cell(row, col)

    if position == world.start:
        return "A"

    if position == world.goal:
        return "G"

    if cell.is_wall:
        return "#"

    symbols = {
        "dog": "D",
        "grenade": "g",
        "mine": "M",
        "trap": "T",
        "victim": "V",
    }

    if cell.objects:
        obj = sorted(cell.objects)[0]
        return symbols[obj]

    return "."


def print_world(world: World) -> None:

    print("\n     " + "  ".join(map(str, range(world.cols))))
    print("   " + "---" * world.cols)

    for row in range(world.rows):

        cells = [
            get_symbol(world, row, col)
            for col in range(world.cols)
        ]

        print(f"{row:2} | " + "  ".join(cells))

    print("\nLEGEND")
    print("A = Agent starting position")
    print("G = Goal")
    print("# = Wall")
    print("D = Dog")
    print("g = Grenade")
    print("M = Hidden mine (actual world)")
    print("T = Trap")
    print("V = Victim")
    print(". = Empty floor")


# ==========================================
# 5. EXECUTION
# ==========================================

if __name__ == "__main__":

    world = build_world()

    print_world(world)
    print(get_symbol(world, 3,3))




