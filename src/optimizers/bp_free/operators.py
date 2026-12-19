"""pymoo's SBX crossover and polynomial mutation with a float ``eta``.

pymoo leaves ``eta`` unannotated with an int default, so type checkers read it as an int.
Any positive float is valid.
"""

from __future__ import annotations

from typing import Any, cast

from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM


def sbx(eta: float, **kwargs: Any) -> SBX:
    """Simulated binary crossover with distribution index ``eta``."""
    return SBX(eta=cast(Any, eta), **kwargs)


def pm(eta: float, **kwargs: Any) -> PM:
    """Polynomial mutation with distribution index ``eta``."""
    return PM(eta=cast(Any, eta), **kwargs)
