from __future__ import annotations

from enum import Enum
from typing import Any, Self

import numpy as np
import numpy.typing as npt

import pybamm


class EventType(Enum):
    """
    Defines the type of event, see :class:`pybamm.Event`

    TERMINATION indicates an event that will terminate the solver, the expression should
    return 0 when the event is triggered

    DISCONTINUITY indicates an expected discontinuity in the solution, the expression
    should return the time that the discontinuity occurs. The solver will integrate up
    to the discontinuity and then restart just after the discontinuity.

    INTERPOLANT_EXTRAPOLATION indicates that a pybamm.Interpolant object has been
    evaluated outside of the range.

    SWITCH indicates an event switch that is used in CasADI "fast with events" model.
    """

    TERMINATION = 0
    DISCONTINUITY = 1
    INTERPOLANT_EXTRAPOLATION = 2
    SWITCH = 3


class Event:
    """

    Defines an event for use within a pybamm model

    Attributes
    ----------

    name: str
        A string giving the name of the event.
    expression: :class:`pybamm.Symbol`
        An expression that defines when the event occurs.
    event_type: :class:`pybamm.EventType` (optional)
        An enum defining the type of event. By default it is set to TERMINATION.

    """

    def __init__(
        self,
        name: str,
        expression: pybamm.Symbol,
        event_type: EventType = EventType.TERMINATION,
    ) -> None:
        self._name = name
        self._expression = expression
        self._event_type = event_type

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        """Reconstruct an Event. Canonical files carry ``expression`` in
        ``children[0]``; legacy discretised files carried it as a sibling field."""
        children = snippet.get("children")
        expression = children[0] if children else snippet["expression"]
        return cls(
            snippet["name"],
            expression,
            event_type=EventType(snippet["event_type"][1]),
        )

    def evaluate(
        self,
        t: float | None = None,
        y: npt.NDArray[np.float64] | None = None,
        y_dot: npt.NDArray[np.float64] | None = None,
        inputs: dict[str, Any] | str | None = None,
    ) -> pybamm.type_definitions.ChildValue:
        """
        Acts as a drop-in replacement for :func:`pybamm.Symbol.evaluate`
        """
        return self._expression.evaluate(t, y, y_dot, inputs)

    def __str__(self) -> str:
        return self._name

    @property
    def name(self) -> str:
        return self._name

    @property
    def expression(self) -> pybamm.Symbol:
        return self._expression

    @property
    def event_type(self) -> EventType:
        return self._event_type

    def to_json(self) -> dict[str, Any]:
        """Serialise an Event into the kernel wire shape.

        ``expression`` is a Symbol, so it travels through ``children`` (the kernel
        only recurses ``children``); ``event_type`` is emitted as ``[name, value]``
        for readability + reconstruction.
        """
        return {
            "name": self._name,
            "event_type": [str(self._event_type), self._event_type.value],
            "children": [self._expression],
        }
