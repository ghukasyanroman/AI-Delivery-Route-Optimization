"""Deterministic classroom scenarios and their recorded settings."""

from dataclasses import dataclass

from .maps import BASIC, random_map
from .search import ALGORITHMS, ANNEALING, RESTART, STEEPEST, Settings
from .tsp import Instance, Tour

TRAP = random_map(9, 10)
LARGE = random_map(150, 42)
LOCAL_START = (4, 6, 3, 1, 8, 5, 2, 7)


@dataclass(frozen=True, slots=True)
class Scenario:
    instance: Instance
    methods: tuple[str, ...]
    settings: Settings
    initial_seed: int
    description: str
    fixed_start: Tour | None = None


SCENARIOS = {
    "A · First optimization": Scenario(
        BASIC, (STEEPEST, ANNEALING), Settings(budget=220, cooling=0.97), 23,
        "Start with a crossing route and watch steepest hill climbing and annealing shorten it.",
    ),
    "B · A local minimum": Scenario(
        TRAP, (STEEPEST, RESTART), Settings(budget=480, seed=9, temperature=12), 17,
        "Compare a single steepest search with several starts on a map where the first search gets stuck.",
    ),
    "C · A longer move helps": Scenario(
        TRAP, (STEEPEST, ANNEALING), Settings(budget=480, seed=40, temperature=12), 17,
        "Begin at a verified 2-opt local minimum. Annealing accepts a longer route at evaluation 2 and beats the start at 3.",
        LOCAL_START,
    ),
    "D · Larger map": Scenario(
        LARGE, ALGORITHMS, Settings(budget=60_000, cooling=0.9995, restarts=3), 23,
        "Compare evaluation effort and measured runtime on a 150-location instance.",
    ),
}

EXAMPLES = {"Beginner · 8 locations": BASIC, "Local minimum · 9 locations": TRAP, "Larger map · 150 locations": LARGE}
