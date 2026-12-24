"""Tier 2: a search bottom-up for functions that no closed form makes short. Offline only, nothing waits for it in a build.

Programs of up to five instructions in the order of their cost. Two programs with the same 256 results are one. Constants come
from f alone: 15, f of the first and the last legal byte, and the places where f, f(x) - x or f(x) ^ x changes. A program may end
in one shuffle, whose table is read off, or in the sum of two halves that were met before.

The search stops after a number of candidates, not after a time: the same question has the same answer on every machine. The
number is chosen so that two seconds are enough on a quiet machine (2.2 on a busy one). A clock looks between the rounds, and a run
that it stopped is not remembered as "nothing".

What comes back is a plain program without `gfni`, and is checked here like everything else.
"""
import dataclasses

from . import closed_form as C, program as P

MOST = 5
SECONDS = 2.0
CANDIDATES = 3_000_000


@dataclasses.dataclass(frozen=True)
class Answer:
    body: C.Body | None
    tried: int
    kept: int
    complete: bool  # False: the clock stopped it


def search(table, legal=P.ALL, most=MOST, candidates=CANDIDATES, seconds=SECONDS):
    if len(table) != 256 or not 0 <= legal <= P.ALL:
        raise ValueError("a table has 256 bytes")
    head, *found = C.text_of(C.library().pare_tier2, bytes(table), C._bits(legal), most, candidates, int(seconds * 1000)).splitlines()
    tried, kept, complete = map(int, head.split())
    body = None
    if found:
        cost, _, text = found[0].partition(" ")
        body = C.Body("search", P.parse(text))
        if body.cost != int(cost) or body.cost > most or not P.check(body.program, table, legal):
            raise C.Wrong(f"tier 2: {found[0]}")
    return Answer(body, tried, kept, bool(complete))
