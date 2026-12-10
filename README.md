
# Knowledge-Agent

A Python-based knowledge-driven autonomous agent operating in an uncertain and hazardous grid environment.

## Overview

Knowledge-Agent is an experimental AI project designed to explore how an autonomous agent can perceive an environment, maintain an internal knowledge base, reason under uncertainty, and make decisions to achieve a predefined objective.

The agent operates inside a grid-based world containing obstacles, hazards, perceptual clues, and a goal.

Rather than having complete access to the environment, the agent is intended to make decisions using the information it can perceive and the conclusions it can derive.

## Core Objectives

- Model an environment using Python and object-oriented programming.
- Represent the world as a grid of interconnected cells.
- Implement autonomous movement and navigation.
- Explore classical search algorithms.
- Build a knowledge-based reasoning system.
- Handle incomplete and uncertain information.
- Develop strategies for safe exploration and goal achievement.

## Environment

The simulation uses a 10 × 10 grid.

The environment is designed to contain:

| Element | Description |
|---|---|
| Walls | Impassable obstacles |
| Dogs | Hazards that may produce barking |
| Mines | Hidden hazards |
| Grenades | Hazards associated with alarming sounds |
| Traps | Dangerous locations |
| Victims | Environmental evidence that may help the agent reason |
| Goal | The agent's destination |

The environment and the agent's internal knowledge must remain separate.

This distinction allows the agent to reason about what might exist rather than simply accessing the complete world state.

## AI Concepts

The planned system explores:

### Search Algorithms
- Breadth-First Search (BFS)
- Depth-First Search (DFS)
- Uniform Cost Search (UCS)
- A* Search
- Manhattan distance heuristic

### Knowledge-Based Reasoning
- Environmental perception
- Knowledge representation
- Logical inference
- Belief updates
- Decision-making

### Uncertainty
- Probabilistic reasoning
- Risk estimation
- Reasoning from incomplete observations

## Architecture

The project is organized into independent components:

| Component | Responsibility |
|---|---|
| `environment/` | World, cell, and shared grid geometry |
| `agent/` | Agent state, perception, and actions |
| `knowledge/` | Knowledge representation and inference |
| `search/` | Navigation and search algorithms |
| `evaluation.py` | Random-world generation and batch evaluation |
| `visualizer.py` | Tkinter interface for watching an agent episode |
| `tests/` | Automated testing |
| `docs/` | Technical documentation |

### Current knowledge model

`knowledge/knowledge_base.py` stores what the agent has observed:

- **Known facts:** visited locations, walls found by blocked in-grid moves,
  directly observed dangers by type, environmental clues, and discovered or
  rescued victims.
- **Possible facts:** type-specific danger hypotheses. A dog clue creates dog
  candidates; a grenade clue creates grenade candidates. Neither proves which
  neighboring cell contains the source. A nearby-victim clue similarly records
  possible victim locations.
- **Unknown locations:** cells with no known or possible classification.

The current sensor hides mines, so the agent does not automatically call a
location safe just because no danger was perceived. A location enters
`confirmed_safe_locations` only through explicit confirmation. Confirmation is
rejected for known walls and directly observed dangers, and clears any weaker
danger hypotheses for that location. Contradictory observations are rejected
before the knowledge state is changed.

### Current logical inference

`knowledge/inference.py` models propositions such as `DogAt(row, col)` and
turns each clue into a CNF clause: at least one valid Moore-neighbor must
contain the matching danger type. Known walls, confirmed-safe cells, and
observed absence of visible dangers become negative facts; directly observed
dangers become positive facts.

The inference engine uses model checking to classify clue-source candidates
as possible, entailed, or impossible. It assumes no fixed number of dogs, so
separate clues may be explained by separate dogs. Cells outside the clue
constraints remain unknown rather than being incorrectly marked impossible.
`estimate_probabilities()` also counts satisfying layouts and estimates each
candidate's marginal probability, assuming all clue-consistent layouts are
equally likely.

### Current search and navigation

`search/search.py` provides BFS, DFS, UCS, and A*. Planning reads the agent's
`KnowledgeBase`, not the hidden `World` layout. Known walls and directly
observed dangers cannot be entered. Unobserved cells are optimistically treated
as open so the agent can explore them; a failed move records the wall, and the
next call to `Agent.step_toward_goal()` plans again using the updated knowledge.

BFS finds a path with the fewest moves, while DFS returns a path without
guaranteeing it is shortest. UCS and A* assign possible-danger cells an
additional cost (4 by default), allowing them to prefer a longer route with
fewer known risks. A* uses Manhattan distance because movement is cardinal.
Returned paths include both the starting cell and goal. `Agent.plan_route()`
returns a complete plan; `Agent.step_toward_goal()` perceives and attempts one
move, returning a status such as `MOVED`, `BLOCKED`, `AT_GOAL`, or `NO_PATH`.

### Current decision-making

`agent/decision_maker.py` compares routes to the goal, possible victim
locations, and nearby unknown frontiers. It scores each route using its reward,
length, and estimated hazard exposure. The probability model counts
clue-consistent dog and grenade layouts; other unknown cells use a small
configurable risk prior because the current clues do not model those hazards.
Different hazard types are combined as independent estimates.

The agent favors victims when the detour is worthwhile, continues toward the
goal otherwise, and explores when its objective routes have an overly risky
next step. If every objective's first move exceeds the risk threshold, it
retreats toward a previously visited or confirmed-safe location.
`Agent.decide()` returns the chosen action and reason;
`Agent.step_by_decision()` executes one move and replans on the next call. The
sensor reports a nearby victim, and arriving on the victim cell marks it as
rescued. For now, one rescue within a clue's Moore neighborhood satisfies that
clue, preventing the agent from repeatedly chasing the same false victim
candidates. Route-risk values are expected hazard exposure scores, not
calibrated route probabilities.

### Autonomous controller

`agent/controller.py` runs the full loop: perceive and update the knowledge
base, infer and estimate risk, choose a route/action, then act and repeat. It
stops when the agent reaches the goal, no known route remains, or the step
limit is reached. The default limit is four times the number of grid cells;
`ControllerResult` includes the run status, action history, final position, and
rescued victims.

### Simulation, testing, and evaluation

`evaluation.py` generates repeatable randomized worlds with a supplied seed
and evaluates each world with a fresh agent. It reports success rate, average
path length for successful episodes, average victims rescued, victim rescue
rate, survival rate, and decision efficiency.

For these metrics, survival means the agent never enters a dog, grenade, mine,
or trap cell; the evaluator ends that episode on entry. This is an evaluation
rule—the normal agent movement model itself does not yet kill the agent.
Decision efficiency is successful moves divided by decision iterations,
including blocked and terminal decisions. Random worlds may be unsolvable;
those runs count toward the success rate. Random generation keeps start and
goal cells clear, avoids overlapping objects, and uses the seed to reproduce
the same batch.

### Visual simulation

Run `python visualizer.py` to open the interactive grid. The safe demo world is
selected initially so a complete episode can be watched. Use **Step** or
**Run/Pause** to control the agent; **Demo**, **Project**, and **New random**
switch environments, and **Reset** restarts the current one. The map hides
unobserved cells by default; enable **Reveal hidden world** to compare the
agent's knowledge with the actual grid. The side panel shows the agent's
decisions, position, clues, and rescues.

The visualizer stops an episode if the agent enters a hazard. This makes the
hazard visible as a terminal event even though the core agent currently has no
death mechanic. The GUI uses Python's built-in Tkinter module.

## Installation

Clone the repository:

```bash
git clone https://github.com/Islamalsohby-1/knowledge-agent.git
cd knowledge-agent
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies when they are introduced:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the autonomous controller programmatically from Python:

```python
from agent.agent import Agent
from agent.controller import Controller
from environment.world import build_world

result = Controller(Agent(build_world())).run()
print(result.status.value, result.final_position, result.rescued_victims)
```

Run the automated tests with:

```powershell
python -m unittest discover -s tests
```

Open the visual simulation with:

```powershell
python visualizer.py
```

Run 20 reproducible randomized evaluation episodes with:

```powershell
python evaluation.py
```

## Development Status

**Current stage: Simulation, testing, and evaluation.**

Planned milestones:

- [x] Initial project concept and environment design
- [x] Initial cell and world representation
- [ ] World validation and environment utilities
- [x] Agent representation
- [x] Perception system
- [x] Knowledge-base implementation
- [x] Logical inference
- [x] Search algorithms integration
- [x] Decision-making system
- [x] Basic probabilistic risk estimates
- [x] Autonomous decision-making
- [x] Controller integration
- [x] Testing and evaluation
- [ ] Documentation and final demonstration

## Design Principles

1. Separation between the real environment and the agent's beliefs.
2. Modular and maintainable architecture.
3. Explicit representation of uncertainty.
4. Testable reasoning and decision-making.
5. Explainable agent decisions.

## Author

**Islam Farrag Nagy**

GitHub: [@Islamalsohby-1](https://github.com/Islamalsohby-1)

## License

This project is licensed under the MIT License.
