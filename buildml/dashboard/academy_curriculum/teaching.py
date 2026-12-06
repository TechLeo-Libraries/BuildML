"""Types and authoring helpers for worked Academy lessons."""

from __future__ import annotations

from typing import NamedTuple, TypedDict

from buildml.dashboard.academy_curriculum.equations import Equation


class LessonGuide(TypedDict):
    question: str
    meaning: tuple[str, ...]
    case_title: str
    case: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    takeaway: str
    walkthrough: tuple[tuple[str, str], ...]
    why: tuple[str, ...]
    read: tuple[tuple[str, str], ...]
    technical: tuple[str, ...]
    adapt: tuple[tuple[str, str], ...]
    pitfalls: tuple[tuple[str, str], ...]
    exercise: tuple[str, str]


class WorkedCase(NamedTuple):
    title: str
    intro: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    takeaway: str


class ReviewedLesson(NamedTuple):
    guide: LessonGuide
    quick_example: tuple[str, str]
    equations: tuple[Equation, ...]
    worked_equations: tuple[tuple[Equation, ...], ...]


def reviewed_lesson(
    *,
    question: str,
    meaning: tuple[str, ...],
    case: WorkedCase,
    walkthrough: tuple[tuple[str, str], ...],
    why: tuple[str, ...],
    read: tuple[tuple[str, str], ...],
    technical: tuple[str, ...],
    adapt: tuple[tuple[str, str], ...],
    pitfalls: tuple[tuple[str, str], ...],
    exercise: tuple[str, str],
    python: tuple[str, str],
    equations: tuple[Equation, ...] = (),
    worked_equations: tuple[tuple[Equation, ...], ...] = (),
) -> ReviewedLesson:
    return ReviewedLesson(
        guide={
            "question": question,
            "meaning": meaning,
            "case_title": case.title,
            "case": case.intro,
            "columns": case.columns,
            "rows": case.rows,
            "takeaway": case.takeaway,
            "walkthrough": walkthrough,
            "why": why,
            "read": read,
            "technical": technical,
            "adapt": adapt,
            "pitfalls": pitfalls,
            "exercise": exercise,
        },
        quick_example=python,
        equations=equations,
        worked_equations=worked_equations,
    )
