"""How long the running attempt at a pipeline step may take, as the workflow engine tells it to the watchdog.

The engine enforces the limit inside the run's process and the watchdog looks on from the server's, so the figure
travels on the run's record.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

# Key in TaskRun.assessment_json holding the StepLimit of the attempt that runs now, or of the last one that ran.
STEP_LIMIT_KEY = "step_limit"


@dataclass(frozen=True, slots=True)
class StepLimit:
    """The longest one attempt at *step* may take; *attempt* is the id of its StepExecution."""

    step: str
    attempt: int
    seconds: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_assessment(cls, assessment: object, step: str) -> StepLimit | None:
        """The limit stored in a run's *assessment* for *step*, None when it holds none or an unreadable one."""
        stored = assessment.get(STEP_LIMIT_KEY) if isinstance(assessment, dict) else None
        if not isinstance(stored, dict) or stored.get("step") != step:
            return None
        attempt, seconds = stored.get("attempt"), stored.get("seconds")
        if not isinstance(attempt, int) or not isinstance(seconds, int | float):
            return None
        return cls(step=step, attempt=attempt, seconds=seconds)
