"""Report state for the EDA app and its legacy factory configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import Any

from buildml.eda.report import EDAReport


@dataclass(slots=True)
class DashboardState:
    """Process-local payload for one EDA app instance."""

    report: EDAReport
    report_dict: dict[str, Any]
    title: str = "BuildML EDA Studio"
    session_meta: dict[str, Any] = field(default_factory=dict)


_LOCK = RLock()
_STATE: DashboardState | None = None


def set_state(state: DashboardState) -> None:
    """Install the report the dashboard serves, replacing any previous one.

    Used by apps created without an explicit report. The lock guards reads and
    writes while the web server handles requests on its own threads.

    Parameters
    ----------
    state:
        The report and metadata to serve.

    Returns
    -------
    None

    Notes
    -----
    This slot is shared by apps that use it. The public dashboard launcher
    binds each app to its own report.

    See Also
    --------
    get_state : Reading it back.
    clear_state : Releasing it.
    """
    global _STATE
    with _LOCK:
        _STATE = state


def get_state() -> DashboardState:
    """Return the installed report, or refuse if there is none.

    Used by routes without an explicitly bound report.

    Returns
    -------
    DashboardState
        The report and metadata currently being served.

    Raises
    ------
    RuntimeError
        If no state has been installed, or it was cleared.

    See Also
    --------
    set_state : Installing it.
    """
    with _LOCK:
        if _STATE is None:
            raise RuntimeError("EDA dashboard state is not initialized.")
        return _STATE


def clear_state(*, expected: DashboardState | None = None) -> None:
    """Drop the installed report, releasing its memory.

    Called when a dashboard shuts down. An EDA report holds analyzer output and
    possibly rendered figures, so leaving it installed after the server stops
    keeps all of that alive for the life of the process: which matters in a
    notebook, where the process lives a long time.

    Parameters
    ----------
    expected:
        Clear only if this exact state is still installed. Omit to clear the
        current state unconditionally.

    Returns
    -------
    None

    Notes
    -----
    **Requests after this raise.** Any handler still running will get a
    ``RuntimeError`` from :func:`get_state`, which is the intended behaviour
    during shutdown.

    See Also
    --------
    set_state : Installing state.
    """
    global _STATE
    with _LOCK:
        if expected is None or _STATE is expected:
            _STATE = None
