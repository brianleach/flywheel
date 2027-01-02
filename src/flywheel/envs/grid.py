"""grid: walk to the goal around walls. Small enough for a tiny model, and it
needs no download, server or network."""

import random
from collections import deque

from flywheel.envs.base import Environment, Turn, parse_action

SIZE = 6
WALLS = 8
MAX_TURNS = 12
MIN_DISTANCE = 4
"""Moves from start to goal at least this many, so no level is won by luck in one turn."""

MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}

RULES = f"""You are @ on a grid. Reach the goal G. You cannot walk through walls (#) or off \
the grid.
Reply with one word: {", ".join(MOVES)}."""

Cell = tuple[int, int]


class Grid(Environment):
    name = "grid"
    actions = tuple(MOVES)

    def reset(self, seed: int) -> str:
        rng = random.Random(seed)
        cells = [(r, c) for r in range(SIZE) for c in range(SIZE)]
        while True:
            self.goal, self.at, *walls = rng.sample(cells, 2 + WALLS)
            self.walls = set(walls)
            self.distance = self._distances()
            # A start that is walled off from the goal has no distance.
            if MIN_DISTANCE <= self.distance.get(self.at, 0) <= MAX_TURNS:
                break
        self.start_distance = self.distance[self.at]
        self.turns = 0
        return f"{RULES}\n\n{self._view()}"

    def step(self, reply: str) -> Turn:
        if self._done():
            raise ValueError("the episode is over")
        self.turns += 1
        action = parse_action(reply, self.actions)
        note = ""
        if action is None:
            note = f"Reply with one word: {', '.join(self.actions)}.\n"
        elif (cell := self._next(self.at, action)) is None:
            note = "You cannot go that way.\n"
        else:
            self.at = cell
        return Turn(note + self._view(), self._done())

    def reward(self) -> float:
        """1 at the goal. Otherwise up to half, for how much of the way is done
        at the end: walking back and forth earns nothing, and nearly there
        never comes close to arriving."""
        if self.at == self.goal:
            return 1.0
        return 0.5 * max(0.0, 1 - self.distance[self.at] / self.start_distance)

    def good_action(self) -> str:
        """A shortest path, one step at a time."""
        ahead = {a: self._next(self.at, a) for a in self.actions}
        return min((a for a in ahead if ahead[a]), key=lambda a: self.distance[ahead[a]])

    def _done(self) -> bool:
        return self.at == self.goal or self.turns >= MAX_TURNS

    def _next(self, cell: Cell, action: str) -> Cell | None:
        row, col = cell[0] + MOVES[action][0], cell[1] + MOVES[action][1]
        inside = 0 <= row < SIZE and 0 <= col < SIZE
        return (row, col) if inside and (row, col) not in self.walls else None

    def _distances(self) -> dict[Cell, int]:
        """Moves to the goal from every cell that can reach it."""
        found = {self.goal: 0}
        queue = deque([self.goal])
        while queue:
            cell = queue.popleft()
            for action in self.actions:
                if (near := self._next(cell, action)) and near not in found:
                    found[near] = found[cell] + 1
                    queue.append(near)
        return found

    def _view(self) -> str:
        marks = {**dict.fromkeys(self.walls, "#"), self.goal: "G", self.at: "@"}
        rows = (" ".join(marks.get((r, c), ".") for c in range(SIZE)) for r in range(SIZE))
        return "\n".join(rows) + f"\nTurns left: {MAX_TURNS - self.turns}"
