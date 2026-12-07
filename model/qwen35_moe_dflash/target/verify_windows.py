"""Reference scheduler for early-stop speculative verification.

The verify graph consumes a physical window of rows: one anchor token
followed by up to ``block - 1`` draft candidates.  The target argmax of
row ``i`` is compared with candidate ``i``; the first mismatch ends the
window.  The argmax of the last row is the bonus token.

This module is intentionally free of device/runtime dependencies so it
can be unit-tested and reused by the request pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Window:
    """Rows planned for one verify graph call."""

    rows: list[int]
    candidates: list[int]
    position: int
    cursor: int


@dataclass
class Step:
    """Result of consuming one verify window."""

    emitted: list[int]
    accepted: int
    commit_rows: int
    bonus: int
    next_anchor: int
    next_position: int
    continue_same_draft: bool
    needs_draft: bool


class VerifyWindowScheduler:
    """Plan verify windows and apply acceptance inside one draft block.

    Parameters
    ----------
    block:
        Physical rows of the verify graph (8 for the early-stop target).
    draft_size:
        Number of candidates produced by one draft call (15 for DFlash).
    """

    def __init__(self, block: int = 8, draft_size: int = 15) -> None:
        if block < 2:
            raise ValueError("block must be at least 2 (anchor + one candidate)")
        if draft_size < block - 1:
            raise ValueError("draft_size must cover at least one window")
        self.block = block
        self.draft_size = draft_size
        self.anchor: int | None = None
        self.draft: list[int] = []
        self.cursor = 0
        self.position = 0

    def begin(self, anchor: int, draft: list[int], position: int) -> None:
        """Start a round from a fresh draft block."""
        if len(draft) != self.draft_size:
            raise ValueError(f"draft must contain {self.draft_size} tokens")
        self.anchor = anchor
        self.draft = list(draft)
        self.cursor = 0
        self.position = position

    def plan(self) -> Window:
        """Return the next physical window (anchor + remaining candidates)."""
        if self.anchor is None:
            raise RuntimeError("begin() must be called first")
        take = min(self.block - 1, self.draft_size - self.cursor)
        candidates = self.draft[self.cursor : self.cursor + take]
        return Window(
            rows=[self.anchor, *candidates],
            candidates=candidates,
            position=self.position,
            cursor=self.cursor,
        )

    def accept(self, argmax: list[int]) -> Step:
        """Apply the target argmax of the planned window.

        ``argmax`` has one entry per row of :meth:`plan`.  The last entry
        is the bonus token; entries ``0 .. len(candidates)-1`` are
        compared against the candidates.
        """
        window = self.plan()
        if len(argmax) != len(window.rows):
            raise ValueError("argmax length must match the planned rows")

        accepted = 0
        for index, candidate in enumerate(window.candidates):
            if argmax[index] != candidate:
                break
            accepted += 1

        bonus = argmax[len(window.candidates)]
        emitted = window.candidates[:accepted] + [bonus]

        # consumed draft tokens: accepted candidates plus the bonus when it
        # matches the next unused draft token.
        next_cursor = self.cursor + accepted
        next_candidate = (
            self.draft[next_cursor] if next_cursor < self.draft_size else None
        )
        continue_same_draft = (
            accepted == len(window.candidates)
            and next_candidate is not None
            and bonus == next_candidate
        )

        self.anchor = bonus
        self.position += accepted + 1
        if continue_same_draft:
            self.cursor = next_cursor + 1
            # a bonus that equals the next draft token was consumed as well
            if self.cursor >= self.draft_size:
                continue_same_draft = False
        else:
            self.cursor = 0

        return Step(
            emitted=emitted,
            accepted=accepted,
            commit_rows=accepted + 1,
            bonus=bonus,
            next_anchor=bonus,
            next_position=self.position,
            continue_same_draft=continue_same_draft,
            needs_draft=not continue_same_draft,
        )


def _self_test() -> None:
    # 1) perfect draft: 15 candidates accepted over three windows
    scheduler = VerifyWindowScheduler(block=8, draft_size=15)
    draft = list(range(100, 115))
    scheduler.begin(anchor=1, draft=draft, position=10)
    emitted: list[int] = []
    steps = 0
    while True:
        window = scheduler.plan()
        # target argmax: candidate for the compared rows, next draft token
        # for the bonus row.
        argmax = []
        for index in range(len(window.candidates)):
            argmax.append(window.candidates[index])
        next_token = (
            scheduler.draft[window.cursor + len(window.candidates)]
            if window.cursor + len(window.candidates) < 15
            else 999
        )
        argmax.append(next_token)
        step = scheduler.accept(argmax)
        emitted.extend(step.emitted)
        steps += 1
        if not step.continue_same_draft:
            break
    assert emitted == draft + [999], emitted
    assert steps == 2, steps

    # 2) mismatch at the first candidate: one token, re-draft
    scheduler = VerifyWindowScheduler(block=8, draft_size=15)
    scheduler.begin(anchor=1, draft=list(range(100, 115)), position=0)
    window = scheduler.plan()
    argmax = [7] + [0] * (len(window.rows) - 2) + [7]
    step = scheduler.accept(argmax)
    assert step.accepted == 0
    assert step.emitted == [7]
    assert step.needs_draft

    # 3) full window accepted but bonus does not match the next draft token
    scheduler = VerifyWindowScheduler(block=8, draft_size=15)
    scheduler.begin(anchor=1, draft=list(range(100, 115)), position=0)
    window = scheduler.plan()
    argmax = list(window.candidates) + [555]
    step = scheduler.accept(argmax)
    assert step.accepted == 7
    assert step.emitted == window.candidates + [555]
    assert step.needs_draft

    # 4) short final window
    scheduler = VerifyWindowScheduler(block=8, draft_size=15)
    scheduler.begin(anchor=1, draft=list(range(100, 115)), position=0)
    scheduler.cursor = 14
    window = scheduler.plan()
    assert len(window.candidates) == 1
    argmax = list(window.candidates) + [777]
    step = scheduler.accept(argmax)
    assert step.accepted == 1
    assert step.emitted == [114, 777]


if __name__ == "__main__":
    _self_test()
    print("verify_windows self-test passed")
