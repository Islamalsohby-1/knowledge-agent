# Knowledge-Agent: line-by-line learning log

This guide explains every nonblank line in the project's Python source files:
[agent/agent.py](./agent/agent.py) and [environment/world.py](./environment/world.py).
It also records that [main.py](./main.py) is currently empty. Blank lines are
only spacing. Images and repository policy files are not Python source, so they
are not annotated here.

The explanations describe what the code does and why these choices are useful.
They do not assume that every design choice was intentional. The project is
still a prototype: it can represent a world, show it, and move an agent one
step, but it does not yet plan a route, infer danger, or simulate what happens
when the agent enters a hazard.

## How to run the current code

From the `knowledge-agent` project folder:

```powershell
python .\environment\world.py
python .\agent\agent.py
```

The first command displays the built world. The second prints the agent's
initial observation. To use the agent in another Python file, import it with
`from agent.agent import Agent`.

## `agent/agent.py`

### Imports and direct-file launch support

- **Line 1 — `from dataclasses import dataclass`**: Imports the decorator used
  to generate routine methods for `Observation`, including its initializer and
  readable representation. A hand-written class could do this too, but would
  need more repetitive code.
- **Line 2 — `from pathlib import Path`**: Imports a path utility. It is used
  below to find the project folder reliably, rather than assembling a Windows
  path by hand.
- **Line 3 — `import sys`**: Imports Python's runtime settings. This file uses
  `sys.path` to make the project-root import work when the file is run directly.
- **Line 4 — `from typing import ClassVar`**: Imports the type marker that says
  `_MOVES` belongs to the class, not to each `Agent` instance.
- **Lines 6–7 — direct-run path setup**: When Python runs this file by filename,
  `__package__` is empty and Python normally puts only the `agent` folder on
  the import path. `__file__` names this file; `resolve()` makes its path
  absolute; `parents[1]` is the project root; and `sys.path.insert(0, ...)`
  puts that root first so the sibling `environment` package can be imported.
  When run as a module, this workaround is skipped. The alternative is to
  always run from the project root with `python -m agent.agent`.
- **Line 9 — `from environment.world import World`**: Imports the world type
  used in annotations and by the agent. The environment is kept as a separate
  component so the agent can act on a world without defining the grid itself.

### The observation value

- **Line 12 — `@dataclass(frozen=True)`**: Asks Python to generate the usual
  data-container methods and prevents assigning new values to observation
  fields after construction. A frozen dataclass suits a snapshot of what the
  agent perceived; a normal mutable class would allow callers to accidentally
  change that snapshot.
- **Line 13 — `class Observation:`**: Defines the record returned by
  `perceive()`. Giving the result a named type is clearer than returning a
  tuple whose positions callers must remember.
- **Line 14 — `position: tuple[int, int]`**: Stores the observed `(row, column)`
  coordinate. A tuple represents a fixed pair and matches the coordinate
  format used by `World`.
- **Line 15 — `terrain: str`**: Stores the cell's terrain label, such as
  `"floor"` or `"wall"`.
- **Line 16 — `objects: frozenset[str]`**: Stores the visible object labels as
  an immutable set. A set is suitable because object order is not meaningful;
  `frozenset` prevents a caller changing the observation's collection.
- **Line 17 — `at_goal: bool`**: Records whether the observed position equals
  the world's goal, so a caller does not need to repeat that comparison.

### Agent actions and state

- **Line 20 — `class Agent:`**: Defines the object that holds an agent's
  current position and its connection to the world.
- **Line 21 — `_MOVES: ClassVar[...]`**: Defines a shared mapping from action
  names to row/column changes. The leading underscore marks it as an internal
  implementation detail. `ClassVar` communicates that every agent shares this
  constant rather than getting a separate mapping.
- **Lines 22–25 — the four direction entries**: `"up"` subtracts one row,
  `"right"` adds one column, `"down"` adds one row, and `"left"` subtracts one
  column. This is a small, direct representation of cardinal movement. A
  larger action system might use an enum or action objects, but that would add
  complexity without benefit for four actions.
- **Line 28 — `__init__(self, world: World) -> None`**: Runs when an `Agent` is
  created. The annotation says it expects a `World`; `-> None` means it does
  not return a separate result.
- **Lines 29–30 — start-position validation**: Rejects a world whose start is
  out of bounds or inside a wall. It raises a clear `ValueError` rather than
  creating an agent in a position where it cannot validly exist.
- **Line 32 — `self.world = world`**: Keeps the world object so perception and
  movement can inspect its cells and rules.
- **Line 33 — `self.position = world.start`**: Initializes the agent at the
  world's configured start. Keeping the current position on the agent avoids
  changing the world object to represent agent state.
- **Line 35 — `perceive(self) -> Observation`**: Declares the observation
  method and its result type. It describes the current cell; it does not scan
  the whole grid.
- **Line 36 — `self.world.get_cell(*self.position)`**: Looks up the current
  cell. The `*` unpacks `(row, column)` into the method's two arguments.
- **Line 37 — `frozenset(cell.objects - {"mine"})`**: Copies the cell's object
  set while excluding `"mine"`, then freezes the result. This models mines as
  hidden information and ensures the observation doesn't expose the world's
  entire object set. This is only a simple rule: no sensors or inference are
  implemented yet.
- **Lines 39–44 — `return Observation(...)`**: Builds a structured snapshot.
  Line 40 supplies the current position; line 41 supplies terrain; line 42
  supplies the filtered visible objects; line 43 compares the current position
  with the goal; line 44 closes the constructor call.
- **Line 46 — `act(self, action: str) -> bool`**: Defines one movement attempt.
  It returns `True` if movement occurred and `False` if blocked. It does not
  decide which action is best; that is the future planner's job.
- **Line 47 — action membership check**: Checks the requested action before
  looking it up, so unsupported names get a useful error rather than a raw
  dictionary `KeyError`.
- **Line 48 — `", ".join(self._MOVES)`**: Joins the mapping's keys into a
  readable list for the error message. Dictionary iteration preserves the
  insertion order in supported modern Python versions.
- **Line 49 — `raise ValueError(...)`**: Reports invalid caller input
  explicitly. `!r` formats the action with `repr`, which makes strings and
  other values clearer in diagnostics.
- **Line 51 — `row_delta, col_delta = self._MOVES[action]`**: Retrieves and
  unpacks the chosen direction's coordinate change.
- **Line 52 — `row, col = self.position`**: Unpacks the current coordinate for
  readable arithmetic.
- **Line 53 — `next_position = ...`**: Computes a candidate location without
  changing the current position yet. This lets the code validate the move
  before committing to it.
- **Lines 55–56 — invalid destination check**: Delegates boundary and wall
  rules to `World.is_valid_position`. If the destination is invalid, the agent
  stays put and reports failure. Hazards are currently considered valid
  destinations; only boundaries and walls block movement.
- **Line 58 — `self.position = next_position`**: Commits the move only after
  validation succeeds.
- **Line 59 — `return True`**: Tells the caller the move succeeded. Returning a
  boolean is simpler than raising an exception for an ordinary blocked move.

### Running the agent file

- **Line 62 — `def main() -> None:`**: Defines the small demonstration entry
  point. Separating it into a function makes it reusable and keeps the
  import-time behavior quiet.
- **Line 63 — local `build_world` import**: Binds the factory name only when
  the demonstration runs, keeping demo setup inside the entry point instead
  of making it part of the module's top-level API.
- **Line 65 — `agent = Agent(build_world())`**: Builds the sample world and
  creates an agent at that world's start.
- **Line 66 — `print(agent.perceive())`**: Displays the initial observation.
  This is a demo, not an interactive loop or autonomous simulation.
- **Line 69 — `if __name__ == "__main__":`**: Python sets this special variable
  to `"__main__"` when a file is launched directly or with `-m`. When imported,
  the condition is false, so the demo does not run as an unwanted side effect.
- **Line 70 — `main()`**: Starts the demonstration only for direct execution.

## `environment/world.py`

### Imports and `Cell`

- **Line 2 — `from dataclasses import dataclass, field`**: Imports `dataclass`
  for concise data classes and `field` for the special per-instance default
  used by `Cell.objects`.
- **Lines 5–7 — section comments**: Label the cell section. The repeated `=`
  characters are visual separators, not Python syntax with behavior.
- **Line 9 — `@dataclass`**: Generates common methods for `Cell`, especially an
  initializer from its declared fields. A manual class would be more verbose;
  a dataclass is a natural fit for a small record with data and a few helpers.
- **Line 10 — `class Cell:`**: Defines one grid square.
- **Line 11 — `row: int`**: Stores the cell's row coordinate.
- **Line 12 — `col: int`**: Stores its column coordinate.
- **Line 13 — `terrain: str = "floor"`**: Gives each new cell floor terrain by
  default. Walls are a terrain change, separate from objects placed on a cell.
- **Line 14 — `objects: set[str] = field(default_factory=set)`**: Holds zero or
  more object labels. `default_factory=set` creates a fresh set for each cell;
  using `set()` directly as a default would incorrectly share one mutable set
  between instances.
- **Line 16 — `@property`**: Lets callers use `cell.is_wall` like an attribute
  while computing it from current state.
- **Line 17 — `is_wall(self) -> bool`**: Declares that the property returns a
  boolean.
- **Line 18 — terrain comparison**: A cell is a wall exactly when its terrain
  string is `"wall"`.
- **Line 20 — second `@property`**: Makes the emptiness test readable as
  `cell.is_empty`.
- **Line 21 — `is_empty(self) -> bool`**: Declares the second boolean property.
- **Line 22 — empty-cell condition**: A cell is considered empty only if it is
  floor and has no objects. An object on floor makes it non-empty.
- **Line 24 — `add_object(...) -> None`**: Provides one place to enforce the
  rule that objects cannot be added to walls. The return annotation documents
  that success is represented by no return value.
- **Line 25 — `if self.is_wall:`**: Checks the terrain using the property.
- **Lines 26–28 — `ValueError`**: Rejects an impossible placement and includes
  the object and coordinates in the message. A validation error is clearer
  than silently ignoring the invalid request.
- **Line 29 — `self.objects.add(obj)`**: Adds the label to the set. Sets avoid
  duplicate copies of the same object on a cell.

### `World` and grid access

- **Lines 32–34 — section comments**: Mark the beginning of the world model.
- **Line 36 — `@dataclass`**: Generates the initializer and representation for
  the world's configuration fields.
- **Line 37 — `class World:`**: Defines the grid and operations that maintain
  its basic rules.
- **Line 38 — `rows: int = 10`**: Sets the default number of rows while
  allowing a caller to create a different-sized world.
- **Line 39 — `cols: int = 10`**: Sets the default number of columns.
- **Line 40 — `start: tuple[int, int] = (0, 0)`**: Sets the default starting
  coordinate in `(row, column)` order.
- **Line 41 — `goal: tuple[int, int] = (9, 9)`**: Sets the default goal at the
  bottom-right coordinate of the default 10-by-10 grid.
- **Line 42 — `grid: ... = field(init=False)`**: Declares the nested cell
  collection but excludes it from the generated constructor. The grid is built
  from the row and column counts after initialization instead of being passed
  in by callers.
- **Line 44 — `__post_init__`**: Dataclasses call this method just after their
  generated initializer. It is used because grid creation depends on the
  already-initialized dimensions.
- **Lines 45–48 — nested grid comprehension**: Creates a list for each row and
  a `Cell(row, col)` for each column. The inner comprehension makes a row; the
  outer comprehension makes the list of rows. This is shorter than nested
  loops but constructs the same grid.
- **Line 50 — `get_cell(...) -> Cell`**: Defines the checked way to retrieve a
  cell by coordinates.
- **Line 51 — bounds condition**: Rejects a negative row/column or a coordinate
  at or beyond the grid's dimensions. `not (...)` makes the body run for any
  out-of-range case.
- **Line 52 — `raise IndexError(...)`**: Signals that the coordinate cannot
  index this grid and reports the requested pair.
- **Line 54 — `return self.grid[row][col]`**: Returns the requested row, then
  column cell. The earlier guard ensures those indexes are valid.
- **Line 56 — `add_wall(...) -> None`**: Defines the world-level operation for
  turning a cell into a wall.
- **Line 57 — checked cell lookup**: Reuses `get_cell`, so wall placement gets
  the same boundary validation as other access.
- **Line 59 — object-conflict check**: Refuses to make a cell a wall if it
  already contains objects; this prevents an object being stranded in a wall.
- **Line 60 — `ValueError(...)`**: Makes the conflict explicit and includes its
  location.
- **Line 62 — `cell.terrain = "wall"`**: Changes the terrain after validation.
- **Line 64 — `add_object(...) -> None`**: Offers a world-coordinate interface
  for adding an object.
- **Line 65 — delegated add**: Looks up the cell, then lets `Cell.add_object`
  enforce the wall rule. Keeping the rule in `Cell` avoids duplicating it
  here.
- **Line 67 — `is_valid_position(...) -> bool`**: Defines whether a coordinate
  is inside the grid and not a wall. Hazards do not make a position invalid.
- **Line 68 — coordinate unpacking**: Separates the pair into `row` and `col`.
- **Lines 70–74 — validity result**: First checks row bounds, then column
  bounds, then checks that the cell is not a wall. `and` short-circuits, so
  `get_cell` is only called after bounds pass. The multiline parentheses group
  the conditions into one returned boolean.

### Building the sample world

- **Lines 77–79 — section comments**: Introduce the sample-world factory.
- **Line 81 — `build_world() -> World`**: Declares a function that creates and
  returns a complete configured world. A factory keeps setup details out of
  code that only needs a ready-made world.
- **Line 83 — `world = World()`**: Creates the default 10-by-10 empty grid.
- **Line 85 — `# Walls`**: Labels the next coordinate list.
- **Line 86 — `walls = [`**: Starts the list of wall coordinates. A list is
  convenient to edit and iterate through.
- **Lines 87–95 — wall coordinates**: Each pair is `(row, column)`: `(0, 4)`,
  `(1, 4)`, `(2, 8)`, `(3, 1)`, `(3, 7)`, `(4, 1)`, `(4, 7)`, `(5, 2)`,
  `(5, 7)`, `(6, 2)`, `(6, 8)`, `(7, 4)`, `(7, 8)`, `(8, 4)`, and `(8, 8)`.
  Keeping these as data separates the map layout from the logic that applies
  walls.
- **Line 96 — `]`**: Ends the wall list.
- **Line 98 — `for row, col in walls:`**: Iterates through every coordinate and
  unpacks each pair.
- **Line 99 — `world.add_wall(row, col)`**: Applies the wall using the
  validated world method.
- **Line 101 — `# Dogs`**: Labels the dog coordinate list.
- **Line 102 — `dogs = [`**: Starts the list of dog locations.
- **Lines 103–105 — dog coordinates**: Place dogs at `(1, 2)`, `(4, 5)`, and
  `(7, 6)`.
- **Line 106 — `]`**: Ends the dog list.
- **Line 108 — dog placement loop**: Unpacks each dog coordinate.
- **Line 109 — `world.add_object(..., "dog")`**: Adds a dog label to each
  corresponding cell.
- **Line 111 — `# Grenades`**: Labels the grenade list.
- **Line 112 — `grenades = [`**: Starts that list.
- **Lines 113–115 — grenade coordinates**: Place grenades at `(2, 6)`,
  `(5, 5)`, and `(8, 1)`.
- **Line 116 — `]`**: Ends the grenade list.
- **Line 118 — grenade placement loop**: Visits every grenade coordinate.
- **Line 119 — grenade placement call**: Adds `"grenade"` to that cell.
- **Line 121 — `# Hidden mines`**: Labels the mine positions. "Hidden" is a
  perception rule implemented in `Agent.perceive`, not a special property of
  the world cell.
- **Line 122 — `mines = [`**: Starts the mine coordinate list.
- **Lines 123–126 — mine coordinates**: Place mines at `(3, 3)`, `(4, 8)`,
  `(6, 5)`, and `(8, 6)`.
- **Line 127 — `]`**: Ends the mine list.
- **Line 129 — mine placement loop**: Visits each mine coordinate.
- **Line 130 — mine placement call**: Adds `"mine"` to the actual world's cell.
- **Line 132 — `# Traps`**: Labels the trap locations.
- **Line 133 — `traps = [`**: Starts the trap list.
- **Lines 134–137 — trap coordinates**: Place traps at `(1, 7)`, `(3, 8)`,
  `(6, 3)`, and `(8, 3)`.
- **Line 138 — `]`**: Ends the trap list.
- **Line 140 — trap placement loop**: Visits each trap coordinate.
- **Line 141 — trap placement call**: Adds `"trap"` to the corresponding cell.
- **Line 143 — `# Victims`**: Labels the victim locations.
- **Line 144 — `victims = [`**: Starts the victim list.
- **Lines 145–147 — victim coordinates**: Place victims at `(2, 2)`, `(5, 8)`,
  and `(7, 1)`.
- **Line 148 — `]`**: Ends the victim list.
- **Line 150 — victim placement loop**: Visits each victim coordinate.
- **Line 151 — victim placement call**: Adds `"victim"` to each cell.
- **Line 153 — `# Validate start and goal`**: Introduces consistency checks.
- **Lines 154–155 — start validation**: Uses the same validity rule as
  movement. A bad configured start causes an immediate, readable error rather
  than returning a broken world.
- **Lines 157–158 — goal validation**: Applies the same rule to the goal.
- **Line 160 — `return world`**: Returns the completed world to the caller.

### Text rendering

- **Lines 163–165 — section comments**: Label the text-rendering helpers.
- **Line 167 — `get_symbol(...) -> str`**: Defines the conversion from one cell
  to one display character.
- **Line 169 — `position = (row, col)`**: Makes a coordinate pair for comparing
  with the configured start and goal.
- **Line 170 — checked cell lookup**: Retrieves the requested cell; invalid
  coordinates raise `IndexError`.
- **Lines 172–173 — start priority**: Returns `"A"` for the start coordinate.
  This check comes before terrain/objects so the agent marker stays visible.
- **Lines 175–176 — goal priority**: Returns `"G"` for the goal coordinate.
- **Lines 178–179 — wall rendering**: Returns `"#"` for a wall.
- **Line 181 — `symbols = {`**: Starts the mapping from object names to display
  characters.
- **Lines 182–186 — symbol entries**: Map dog to `"D"`, grenade to `"g"`,
  mine to `"M"`, trap to `"T"`, and victim to `"V"`.
- **Line 187 — `}`**: Ends that dictionary.
- **Line 189 — object presence check**: Only chooses an object symbol if the
  cell contains at least one object.
- **Line 190 — `sorted(cell.objects)[0]`**: Sorts labels alphabetically and
  displays the first. This makes display deterministic when several objects
  share a cell, but it hides the others; a richer renderer could show multiple
  symbols.
- **Line 191 — `return symbols[obj]`**: Converts the chosen object label to its
  symbol. An unrecognized object label would raise `KeyError`, so new object
  types should also be added to `symbols`.
- **Line 193 — `return "."`**: Uses a period for an ordinary floor cell with no
  objects.
- **Line 196 — `print_world(world) -> None`**: Defines a function that prints
  the entire map and legend. It returns no value because its purpose is output.
- **Line 198 — column header**: Prints column numbers. `range(world.cols)`
  generates the indexes, `map(str, ...)` converts them to text, and `"  ".join`
  spaces them out.
- **Line 199 — separator**: Prints a repeated dash string under the header.
- **Line 201 — row loop**: Iterates from the first row to the last.
- **Lines 203–206 — cell-symbol comprehension**: Builds one symbol per column
  for the current row. The comprehension is shorter than a loop that appends
  symbols one at a time.
- **Line 208 — row output**: Formats the row index with a minimum width of two
  characters, then joins that row's symbols with spaces.
- **Line 210 — legend heading**: Prints a blank line and the word `LEGEND`.
- **Lines 211–219 — legend entries**: Explain the printed characters:
  `A` agent start, `G` goal, `#` wall, `D` dog, `g` grenade, `M` mine, `T`
  trap, `V` victim, and `.` empty floor.

### World-file execution

- **Lines 222–224 — section comments**: Mark the executable demonstration.
- **Line 226 — `if __name__ == "__main__":`**: Prevents the sample display from
  running when another module imports `world.py`.
- **Line 228 — `world = build_world()`**: Creates the configured sample map.
- **Line 230 — `print_world(world)`**: Displays its grid and legend.
- **Line 231 — `print(get_symbol(world, 3,3))`**: Also prints the symbol at row
  3, column 3. That coordinate contains a mine, so this prints `"M"`. Spaces
  after commas are conventional style; `3,3` is still valid Python.

## `main.py` and project status

- **`main.py`**: This file is currently zero bytes, so it has no Python
  statements to explain and running it does nothing. The two executable
  demonstrations currently live in `environment/world.py` and
  `agent/agent.py`.
- **README status note**: The README says the execution entry point is still
  under development. The current agent file now has a small demonstration
  entry point, but there is still no central launcher in `main.py` and no
  autonomous simulation loop.
- **No route planning yet**: `Agent.act()` validates one requested move, but
  there is no BFS/A*/search implementation in the current Python files.
- **No hazard consequence yet**: The world stores dogs, grenades, mines,
  traps, and victims as labels. It does not yet define damage, death,
  triggering, sound, or other consequences.

## Why these design choices fit the current size

- **Dataclasses for `Cell`, `World`, and `Observation`**: They are primarily
  records of named fields. Dataclasses remove repetitive initializer code.
  `World` and `Cell` remain mutable because the map is built by adding walls
  and objects; `Observation` is frozen because it represents a snapshot.
- **Sets for cell objects**: A cell may contain multiple object types and
  duplicate labels have no meaning. A set expresses that directly. The
  observation uses a `frozenset` because a reported snapshot should not be
  mutable by its caller.
- **Separate environment and agent modules**: The environment owns the true
  map and validation rules; the agent owns its position, perception, and
  actions. This separation is a useful base for later adding internal beliefs
  without giving the agent unrestricted access to the whole map.
- **Validate before changing state**: `act()` computes a candidate coordinate,
  asks the world whether it is valid, and only then updates the agent. This
  avoids leaving the agent outside the map after a failed move.
- **Keep the implementation small for now**: Enums, a search engine, a
  knowledge base, a hazard simulator, and a multi-step controller are
  reasonable future additions, but they would be premature until their
  behavior is specified and tested.