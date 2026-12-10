import tkinter as tk
from collections import deque
from tkinter import ttk
from typing import Callable

from agent.agent import Agent
from environment.world import World, build_world
from evaluation import generate_random_worlds
from search.search import NavigationStatus

_HAZARDS = frozenset({"dog", "grenade", "mine", "trap"})
_OBJECT_MARKERS = {
    "dog": ("D", "#fecaca"),
    "grenade": ("G", "#fed7aa"),
    "mine": ("M", "#fde68a"),
    "trap": ("T", "#ddd6fe"),
    "victim": ("V", "#bbf7d0"),
}
_CLUE_MARKERS = {
    "dog nearby": "B",
    "grenade nearby": "S",
    "victim nearby": "V",
}


def build_demo_world() -> World:
    world = World(rows=7, cols=7, start=(0, 0), goal=(6, 6))
    for row, col in ((2, 3), (3, 3), (4, 3)):
        world.add_wall(row, col)
    for row, col, object_name in (
        (1, 1, "victim"),
        (6, 0, "dog"),
        (0, 6, "grenade"),
        (5, 2, "mine"),
        (5, 5, "trap"),
    ):
        world.add_object(row, col, object_name)
    return world


class GridVisualizer:
    _CELL_SIZE = 50
    _MARGIN = 18
    _COLORS = {
        "unknown": "#e2e8f0",
        "visited": "#dcfce7",
        "safe": "#dbeafe",
        "possible": "#ffedd5",
        "wall": "#64748b",
        "goal": "#fef08a",
        "start": "#bfdbfe",
    }

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Knowledge-Agent | Grid Simulation")
        self.root.minsize(910, 610)
        self.root.geometry("1020x660")

        self.world_factory: Callable[[], World] = build_demo_world
        self.world_name = "Safe demo world"
        self.random_seed = 42
        self.agent: Agent
        self.turns = 0
        self.moves = 0
        self.finished = False
        self.running = False
        self.after_id: str | None = None
        self.reveal_truth = tk.BooleanVar(value=False)
        self.status_text = tk.StringVar()
        self.stats_text = tk.StringVar()
        self.detail_lines: deque[str] = deque(maxlen=6)

        self._build_layout()
        self.reset_episode()

    def _build_layout(self) -> None:
        content = ttk.Frame(self.root, padding=12)
        content.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            content,
            width=550,
            height=550,
            background="#f8fafc",
            highlightthickness=0,
        )
        self.canvas.pack(side="left", fill="both", expand=True, padx=(0, 14))
        self.canvas.bind("<Configure>", self._handle_canvas_resize)

        panel = ttk.Frame(content, width=340)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)

        ttk.Label(
            panel,
            text="Knowledge-Agent",
            font=("Segoe UI", 18, "bold"),
        ).pack(anchor="w", pady=(2, 2))
        ttk.Label(
            panel,
            text="Perceive  ·  Infer  ·  Plan  ·  Act",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(0, 12))

        controls = ttk.Frame(panel)
        controls.pack(fill="x", pady=(0, 10))
        ttk.Button(controls, text="Step", command=self.step_once).grid(
            row=0, column=0, padx=(0, 5), pady=3, sticky="ew"
        )
        self.run_button = ttk.Button(
            controls, text="Run", command=self.toggle_run
        )
        self.run_button.grid(row=0, column=1, padx=5, pady=3, sticky="ew")
        ttk.Button(controls, text="Reset", command=self.reset_episode).grid(
            row=0, column=2, padx=5, pady=3, sticky="ew"
        )
        ttk.Button(
            controls,
            text="Demo",
            command=self.load_demo_world,
        ).grid(row=1, column=0, padx=(0, 5), pady=3, sticky="ew")
        ttk.Button(
            controls,
            text="Project",
            command=self.load_project_world,
        ).grid(row=1, column=1, padx=5, pady=3, sticky="ew")
        ttk.Button(
            controls,
            text="New random",
            command=self.load_random_world,
        ).grid(row=1, column=2, padx=5, pady=3, sticky="ew")
        for column in range(3):
            controls.columnconfigure(column, weight=1)

        ttk.Checkbutton(
            panel,
            text="Reveal hidden world",
            variable=self.reveal_truth,
            command=self._draw_grid,
        ).pack(anchor="w", pady=(0, 9))

        ttk.Label(panel, textvariable=self.status_text, wraplength=325).pack(
            anchor="w", fill="x", pady=(0, 8)
        )
        ttk.Label(
            panel,
            textvariable=self.stats_text,
            justify="left",
            wraplength=325,
            font=("Consolas", 10),
        ).pack(anchor="w", fill="x", pady=(0, 10))

        ttk.Separator(panel).pack(fill="x", pady=5)
        ttk.Label(panel, text="Recent decisions", font=("Segoe UI", 10, "bold")).pack(
            anchor="w", pady=(5, 3)
        )
        self.log_text = tk.Text(
            panel,
            height=8,
            wrap="word",
            state="disabled",
            font=("Segoe UI", 9),
            background="#f1f5f9",
            relief="flat",
        )
        self.log_text.pack(fill="x", pady=(0, 10))

        ttk.Separator(panel).pack(fill="x", pady=5)
        ttk.Label(panel, text="Legend", font=("Segoe UI", 10, "bold")).pack(
            anchor="w", pady=(5, 3)
        )
        ttk.Label(
            panel,
            text=(
                "A agent   G goal   # wall\n"
                "D dog   G grenade   M mine   T trap   V victim\n"
                "? unknown   orange = possible danger\n"
                "B barking clue   S sound clue   V victim clue"
            ),
            justify="left",
            wraplength=325,
        ).pack(anchor="w")

    def reset_episode(self) -> None:
        self._stop_run()
        self.world = self.world_factory()
        self.agent = Agent(self.world)
        self.agent.perceive()
        self.turns = 0
        self.moves = 0
        self.finished = False
        self.detail_lines.clear()
        self.status_text.set(
            f"{self.world_name}: ready. The map hides unobserved world details."
        )
        self._update_view()

    def load_demo_world(self) -> None:
        self.world_factory = build_demo_world
        self.world_name = "Safe demo world"
        self.reset_episode()

    def load_project_world(self) -> None:
        self.world_factory = build_world
        self.world_name = "Project world"
        self.reset_episode()

    def load_random_world(self) -> None:
        self.random_seed += 1
        seed = self.random_seed

        def make_world() -> World:
            return generate_random_worlds(
                count=1,
                rows=10,
                cols=10,
                seed=seed,
            )[0]

        self.world_factory = make_world
        self.world_name = f"Random world (seed {seed})"
        self.reset_episode()

    def step_once(self) -> None:
        if not self.finished:
            self._take_step()

    def toggle_run(self) -> None:
        if self.running:
            self._stop_run()
            return
        if self.finished:
            return
        self.running = True
        self.run_button.configure(text="Pause")
        self._schedule_step()

    def _schedule_step(self) -> None:
        if self.running and not self.finished:
            self.after_id = self.root.after(350, self._run_tick)

    def _run_tick(self) -> None:
        self.after_id = None
        if not self.running:
            return
        self._take_step()
        self._schedule_step()

    def _stop_run(self) -> None:
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if hasattr(self, "run_button"):
            self.run_button.configure(text="Run")

    def _take_step(self) -> None:
        step = self.agent.step_by_decision()
        self.turns += 1
        decision = step.decision
        if step.status == NavigationStatus.MOVED:
            self.moves += 1
            objects = self.world.get_cell(*self.agent.position).objects
            encountered = objects & _HAZARDS
            if encountered:
                hazard = sorted(encountered)[0]
                self._finish(
                    f"Stopped at {self.agent.position}: entered a {hazard}. "
                    "The core agent has no death mechanic."
                )
        elif step.status == NavigationStatus.AT_GOAL:
            self._finish("Goal reached.")
        elif step.status == NavigationStatus.NO_PATH:
            self._finish("Stopped: no reachable goal, victim, or exploration target.")
        elif step.status == NavigationStatus.BLOCKED:
            self.status_text.set(
                f"Blocked at {self.agent.position}; the agent records the wall "
                "and replans next step."
            )

        if not self.finished:
            target = f" toward {decision.target}" if decision.target else ""
            self.status_text.set(
                f"{self.world_name} | {decision.objective.title()}{target}: "
                f"{decision.reason}"
            )
        self.detail_lines.append(
            f"{self.turns}. {decision.objective.upper()}: {decision.reason}"
        )
        self._update_view()

    def _finish(self, message: str) -> None:
        self.finished = True
        self._stop_run()
        self.status_text.set(message)

    def _update_view(self) -> None:
        self._draw_grid()
        knowledge = self.agent.knowledge_base
        possible_count = len(
            set().union(*knowledge.possible_dangers_by_type.values())
        )
        self.stats_text.set(
            f"Position: {self.agent.position}\n"
            f"Turns: {self.turns}    Moves: {self.moves}\n"
            f"Victims rescued: {len(knowledge.rescued_victims)}\n"
            f"Visited cells: {len(knowledge.visited_locations)}\n"
            f"Possible danger cells: {possible_count}"
        )
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.insert("1.0", "\n".join(self.detail_lines))
        self.log_text.configure(state="disabled")

    def _draw_grid(self) -> None:
        if not hasattr(self, "canvas") or not hasattr(self, "world"):
            return
        self.canvas.delete("all")
        width = max(self.canvas.winfo_width(), 2 * self._MARGIN + self.world.cols)
        height = max(self.canvas.winfo_height(), 2 * self._MARGIN + self.world.rows)
        cell_size = min(
            self._CELL_SIZE,
            (width - 2 * self._MARGIN) / self.world.cols,
            (height - 2 * self._MARGIN) / self.world.rows,
        )
        grid_width = cell_size * self.world.cols
        grid_height = cell_size * self.world.rows
        left = (width - grid_width) / 2
        top = (height - grid_height) / 2

        for row in range(self.world.rows):
            for col in range(self.world.cols):
                position = (row, col)
                x0 = left + col * cell_size
                y0 = top + row * cell_size
                x1 = x0 + cell_size
                y1 = y0 + cell_size
                fill, marker = self._cell_style(position)
                self.canvas.create_rectangle(
                    x0, y0, x1, y1, fill=fill, outline="#94a3b8", width=1
                )
                if marker:
                    self.canvas.create_text(
                        (x0 + x1) / 2,
                        (y0 + y1) / 2,
                        text=marker,
                        fill="#1e293b",
                        font=("Segoe UI", max(8, int(cell_size * 0.30)), "bold"),
                    )
                clues = self.agent.knowledge_base.environmental_clues.get(
                    position, set()
                )
                clue_marker = "".join(
                    _CLUE_MARKERS[clue]
                    for clue in sorted(clues)
                    if clue in _CLUE_MARKERS
                )
                if clue_marker:
                    self.canvas.create_text(
                        x1 - 5,
                        y0 + 5,
                        text=clue_marker,
                        anchor="ne",
                        fill="#334155",
                        font=("Segoe UI", max(7, int(cell_size * 0.16)), "bold"),
                    )
                if position == self.world.start and position != self.agent.position:
                    self.canvas.create_text(
                        x0 + 5,
                        y1 - 4,
                        text="S",
                        anchor="sw",
                        fill="#1d4ed8",
                        font=("Segoe UI", max(7, int(cell_size * 0.16)), "bold"),
                    )

        agent_row, agent_col = self.agent.position
        x0 = left + agent_col * cell_size
        y0 = top + agent_row * cell_size
        inset = cell_size * 0.15
        self.canvas.create_oval(
            x0 + inset,
            y0 + inset,
            x0 + cell_size - inset,
            y0 + cell_size - inset,
            fill="#2563eb",
            outline="#1e3a8a",
            width=2,
        )
        self.canvas.create_text(
            x0 + cell_size / 2,
            y0 + cell_size / 2,
            text="A",
            fill="white",
            font=("Segoe UI", max(9, int(cell_size * 0.28)), "bold"),
        )

    def _handle_canvas_resize(self, event: tk.Event) -> None:
        if event.width > 0 and event.height > 0:
            self._draw_grid()

    def _cell_style(self, position: tuple[int, int]) -> tuple[str, str]:
        row, col = position
        cell = self.world.get_cell(row, col)
        if self.reveal_truth.get():
            if cell.is_wall:
                return self._COLORS["wall"], "#"
            if cell.objects:
                object_name = sorted(cell.objects)[0]
                marker, color = _OBJECT_MARKERS.get(
                    object_name, (object_name[:1].upper(), "#e5e7eb")
                )
                return color, marker
        else:
            knowledge = self.agent.knowledge_base
            if position in knowledge.known_walls:
                return self._COLORS["wall"], "#"
            for danger_type, locations in knowledge.known_dangers_by_type.items():
                if position in locations:
                    marker, color = _OBJECT_MARKERS[danger_type]
                    return color, marker
            if position in knowledge.discovered_victims:
                return _OBJECT_MARKERS["victim"][1], "V"
            if position in knowledge.possible_victims:
                return self._COLORS["possible"], "v?"
            possible_types = [
                danger_type
                for danger_type, locations
                in knowledge.possible_dangers_by_type.items()
                if position in locations
            ]
            if possible_types:
                return self._COLORS["possible"], "?"
            if position in knowledge.visited_locations:
                return self._COLORS["visited"], "."
            if position in knowledge.confirmed_safe_locations:
                return self._COLORS["safe"], "."

        if position == self.world.goal:
            return self._COLORS["goal"], "G"
        if position == self.world.start:
            return self._COLORS["start"], "S"
        if (
            not self.reveal_truth.get()
            and position in self.agent.knowledge_base.unknown_locations
        ):
            return self._COLORS["unknown"], "?"
        return "#f8fafc", ""


def main() -> None:
    root = tk.Tk()
    GridVisualizer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
