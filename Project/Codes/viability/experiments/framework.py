"""Experiment base class, result containers, and the context an experiment runs in."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True)
class Table:
    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def to_markdown(self) -> str:
        head: str = "| " + " | ".join(self.headers) + " |"
        rule: str = "|" + "|".join("---" for _ in self.headers) + "|"
        body: list[str] = ["| " + " | ".join(row) + " |" for row in self.rows]
        return "\n".join([f"**{self.title}**", "", head, rule, *body])


@dataclass(frozen=True, slots=True)
class Check:
    """A pass/fail statement about the data, with the numbers behind it."""

    statement: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class FigureRef:
    path: str  # relative to the report
    caption: str


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    key: str
    title: str
    claim: str
    setup: str
    tables: tuple[Table, ...]
    figures: tuple[FigureRef, ...]
    checks: tuple[Check, ...]
    notes: tuple[str, ...]
    seconds: float

    @property
    def passed(self) -> int:
        return sum(c.passed for c in self.checks)


@dataclass(frozen=True, slots=True)
class RunContext:
    out_dir: Path
    quick: bool = False
    seed: int = 0

    @property
    def figure_dir(self) -> Path:
        path: Path = self.out_dir / "figures"
        path.mkdir(parents=True, exist_ok=True)
        return path


@dataclass(slots=True)
class ResultBuilder:
    """Accumulates the parts of an ExperimentResult while an experiment runs."""

    context: RunContext
    key: str
    tables: list[Table] = field(default_factory=list)
    figures: list[FigureRef] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def table(
        self, title: str, headers: tuple[str, ...], rows: list[tuple[str, ...]]
    ) -> None:
        self.tables.append(Table(title, headers, tuple(rows)))

    def check(self, statement: str, passed: bool, detail: str) -> None:
        self.checks.append(Check(statement, bool(passed), detail))

    def note(self, text: str) -> None:
        self.notes.append(text)

    def figure(self, fig: Figure, name: str, caption: str) -> None:
        filename: str = f"{self.key.lower()}_{name}.png"
        fig.savefig(self.context.figure_dir / filename, dpi=160, bbox_inches="tight")
        self.figures.append(FigureRef(f"figures/{filename}", caption))


class Experiment(ABC):
    """One claim of the PDF, tested on concrete examples."""

    key: ClassVar[str]
    title: ClassVar[str]
    claim: ClassVar[str]
    setup: ClassVar[str]

    @abstractmethod
    def body(self, ctx: RunContext, out: ResultBuilder) -> None: ...

    def execute(self, ctx: RunContext) -> ExperimentResult:
        out = ResultBuilder(context=ctx, key=self.key)
        start: float = time.perf_counter()
        self.body(ctx, out)
        return ExperimentResult(
            key=self.key,
            title=self.title,
            claim=self.claim,
            setup=self.setup,
            tables=tuple(out.tables),
            figures=tuple(out.figures),
            checks=tuple(out.checks),
            notes=tuple(out.notes),
            seconds=time.perf_counter() - start,
        )
