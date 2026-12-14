"""Exact geometric affine-equivalence oracle — independent of the Kozlov code.

Why a separate module
---------------------
The point of this route is to be a **cross-check**, so it must not share machinery with the
thing it checks.  It uses :func:`~kozlov_lab.coding.validation._as_exact_points` to share exact-input
validation. Orientation is evaluated directly on the resulting rational coordinates.

It imports **nothing** from :mod:`~kozlov_lab.coding.exact`,
:mod:`~kozlov_lab.coding.numeric`, :mod:`~kozlov_lab.coding.model` or
:mod:`~kozlov_lab.coding.equivalence`.  In particular it never constructs a
:class:`~kozlov_lab.coding.model.RatioEntry`, never looks at ``T_A``, and never computes a
area-code ratio. It answers one question: *is there an invertible affine map carrying one point set onto the
other?* — and if so, it returns the map.

Why not enumerate the ``n!`` point bijections
---------------------------------------------
Because it is unnecessary.  An affine map is determined by the image of **any**
non-degenerate triple, so: fix one non-degenerate triple of ``X``; enumerate the ordered
non-degenerate triples of ``Y``; solve for ``M, t`` exactly; then test whether the images
of all of ``X`` reproduce ``Y`` as a **set**.  The set comparison needs no correspondence
guess: with exact rational arithmetic, ``sorted(T(X)) == sorted(Y)`` is an exact equality.

Rank one uses the two possible orders of endpoint-normalized line coordinates.
Rank zero uses a translation. These are geometric decisions independent of area codes.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import itertools
import math
import time
from typing import Any, Mapping, Sequence

from .validation import ExactPoints, _as_exact_points

__all__ = [
    "GeometricWitness",
    "AffineEquivalenceVerdict",
    "find_exact_affine_witness",
    "check_geometric_equivalence",
    "solve_affine_from_three",
]


@dataclass(frozen=True)
class GeometricWitness:
    """Explicit constructive evidence: a map and the bijection it induces.

    Evidence *kind A* of the specification.  A witness is a proof: it can be verified by
    applying the map, which is why a witness and a "yes" answer are not the same thing.
    """

    matrix: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]
    translation: tuple[Fraction, Fraction]
    point_mapping: Mapping[int, int]
    control_triples: tuple[tuple[int, int, int], tuple[int, int, int]] | None
    n_points: int
    affine_rank: int = 2
    control_points: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    @property
    def determinant(self) -> Fraction:
        return self.matrix[0][0] * self.matrix[1][1] - self.matrix[0][1] * self.matrix[1][0]

    def apply(self, point: Sequence[Fraction]) -> tuple[Fraction, Fraction]:
        return (
            self.matrix[0][0] * point[0] + self.matrix[0][1] * point[1] + self.translation[0],
            self.matrix[1][0] * point[0] + self.matrix[1][1] * point[1] + self.translation[1],
        )

    def verify(self, x: ExactPoints, y: ExactPoints) -> bool:
        """Check an exact, invertible map and its full indexed witness."""
        n = len(x)
        if type(self.n_points) is not int or self.n_points != n or n != len(y) or not n:
            return False
        if len(set(x)) != n or len(set(y)) != n:
            return False
        rank = self.affine_rank
        if type(rank) is not int or rank not in (0, 1, 2):
            return False
        if len(_affine_basis(x)) != rank + 1 or len(_affine_basis(y)) != rank + 1:
            return False
        if not isinstance(self.point_mapping, Mapping) or len(self.point_mapping) != n:
            return False
        for source, target in self.point_mapping.items():
            if type(source) is not int or type(target) is not int:
                return False
            if not (0 <= source < n and 0 <= target < n):
                return False
        if len(set(self.point_mapping.values())) != n:
            return False

        controls = self.control_points
        if rank == 2:
            if self.control_triples is None:
                return False
            if controls is None:
                controls = self.control_triples  # witnesses from the original rank-two API
            if self.control_triples != controls:
                return False
        elif self.control_triples is not None:
            return False
        if not isinstance(controls, tuple) or len(controls) != 2:
            return False
        for indices in controls:
            if not isinstance(indices, tuple) or len(indices) != rank + 1:
                return False
            if any(type(index) is not int or not 0 <= index < n for index in indices):
                return False
            if len(set(indices)) != len(indices):
                return False
        source_ids, target_ids = controls
        if tuple(self.point_mapping[index] for index in source_ids) != target_ids:
            return False
        if rank == 2 and _signed_double_area(*(x[index] for index in source_ids)) == 0:
            return False
        if not isinstance(self.matrix, tuple) or len(self.matrix) != 2:
            return False
        if any(not isinstance(row, tuple) or len(row) != 2 for row in self.matrix):
            return False
        if not isinstance(self.translation, tuple) or len(self.translation) != 2:
            return False
        if any(type(value) not in (int, Fraction) for row in (*self.matrix, self.translation) for value in row):
            return False
        if self.determinant == 0:
            return False
        return all(self.apply(x[source]) == y[target] for source, target in self.point_mapping.items())

    def as_dict(self) -> dict[str, Any]:
        return {
            "matrix": [[str(value) for value in row] for row in self.matrix],
            "translation": [str(value) for value in self.translation],
            "determinant": str(self.determinant),
            "point_mapping": dict(sorted(self.point_mapping.items())),
            "control_triples": [list(indices) for indices in self.control_triples] if self.control_triples else None,
            "control_points": [list(indices) for indices in (self.control_points or self.control_triples)]
            if (self.control_points or self.control_triples) else None,
            "affine_rank": self.affine_rank,
            "n_points": self.n_points,
        }

    def describe(self, lang: str = "zh") -> str:
        rows = "  ".join(f"({row[0]}, {row[1]})" for row in self.matrix)
        head = {
            "zh": "找到显式仿射映射（构造性证据）",
            "en": "explicit affine map found (constructive evidence)",
        }.get(lang, "witness")
        return f"{head}\n  M = {rows}\n  t = ({self.translation[0]}, {self.translation[1]})\n  det M = {self.determinant}"


@dataclass(frozen=True)
class AffineEquivalenceVerdict:
    """Outcome of the geometric route, including what it did *not* manage to decide."""

    equivalent: bool
    exhaustive: bool
    undecided: bool
    witness: GeometricWitness | None
    candidates_tried: int
    reason: str
    affine_rank: int | None = None
    control_points: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "equivalent": self.equivalent,
            "exhaustive": self.exhaustive,
            "undecided": self.undecided,
            "candidates_tried": self.candidates_tried,
            "reason": self.reason,
            "affine_rank": self.affine_rank,
            "control_points": [list(indices) for indices in self.control_points] if self.control_points else None,
            "witness": self.witness.as_dict() if self.witness else None,
        }

    def describe(self, lang: str = "zh") -> str:
        if self.undecided:
            verdict = {"zh": "无法判定", "en": "undecided"}.get(lang, "undecided")
        elif self.equivalent:
            verdict = {"zh": "存在仿射映射", "en": "an affine map exists"}.get(lang, "yes")
        else:
            verdict = {
                "zh": "不存在仿射映射" if self.exhaustive else "未找到仿射映射（搜索受限）",
                "en": "no affine map exists" if self.exhaustive else "none found (search bounded)",
            }.get(lang, "no")
        return f"{verdict}\n  reason: {self.reason}\n  candidates tried: {self.candidates_tried}"


def solve_affine_from_three(
    source: Sequence[Sequence[Fraction]], target: Sequence[Sequence[Fraction]]
) -> tuple[tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]], tuple[Fraction, Fraction]] | None:
    """Solve for an invertible affine map, or return ``None`` if either frame is degenerate.

    With ``u = s1 - s0``, ``v = s2 - s0`` (columns of ``U``) and ``du``, ``dv`` the matching
    target differences (columns of ``D``), the map is ``M = D U^{-1}``:

        M = (1/det U) [[du0, dv0], [du1, dv1]] [[v1, -v0], [-u1, u0]]

    Written out entry by entry.  Getting the transpose/companion pattern wrong is easy and
    silent, so the function **verifies its own output** on the two spanning vectors before
    returning — an O(1) check that converts a whole class of sign errors into a loud
    assertion.
    """
    u = (source[1][0] - source[0][0], source[1][1] - source[0][1])
    v = (source[2][0] - source[0][0], source[2][1] - source[0][1])
    du = (target[1][0] - target[0][0], target[1][1] - target[0][1])
    dv = (target[2][0] - target[0][0], target[2][1] - target[0][1])

    det = u[0] * v[1] - u[1] * v[0]
    if det == 0 or du[0] * dv[1] - du[1] * dv[0] == 0:
        return None

    matrix = (
        (Fraction(du[0] * v[1] - dv[0] * u[1], det), Fraction(dv[0] * u[0] - du[0] * v[0], det)),
        (Fraction(du[1] * v[1] - dv[1] * u[1], det), Fraction(dv[1] * u[0] - du[1] * v[0], det)),
    )
    assert (matrix[0][0] * u[0] + matrix[0][1] * u[1], matrix[1][0] * u[0] + matrix[1][1] * u[1]) == du  # noqa: S101
    assert (matrix[0][0] * v[0] + matrix[0][1] * v[1], matrix[1][0] * v[0] + matrix[1][1] * v[1]) == dv  # noqa: S101

    translation = (
        target[0][0] - (matrix[0][0] * source[0][0] + matrix[0][1] * source[0][1]),
        target[0][1] - (matrix[1][0] * source[0][0] + matrix[1][1] * source[0][1]),
    )
    return matrix, translation


def _signed_double_area(
    a: Sequence[Fraction], b: Sequence[Fraction], c: Sequence[Fraction]
) -> Fraction:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _affine_basis(points: ExactPoints, check=lambda: None) -> tuple[int, ...]:
    for second in range(1, len(points)):
        check()
        if points[second] != points[0]:
            break
    else:
        return (0,)
    for third in range(second + 1, len(points)):
        check()
        if _signed_double_area(points[0], points[second], points[third]) != 0:
            return (0, second, third)
    return (0, second)


def _line_order(points: ExactPoints, basis: tuple[int, ...]) -> list[int]:
    first, second = basis
    axis = 0 if points[first][0] != points[second][0] else 1
    return sorted(range(len(points)), key=lambda index: points[index][axis])


def _line_frame(points: ExactPoints, controls: tuple[int, ...]) -> ExactPoints:
    first, last = (points[index] for index in controls)
    dx, dy = last[0] - first[0], last[1] - first[1]
    return (first, last, (first[0] - dy, first[1] + dx))


class _BudgetExhausted(Exception):
    pass


def find_exact_affine_witness(
    x: Any, y: Any, *, max_candidates: int = 100_000, seconds: float = 5.0
) -> GeometricWitness | None:
    """Find a witness, or return None. Use the verdict API to distinguish absence and UNKNOWN."""
    return check_geometric_equivalence(x, y, max_candidates=max_candidates, seconds=seconds).witness


def check_geometric_equivalence(
    x: Any, y: Any, *, max_candidates: int = 100_000, seconds: float = 5.0
) -> AffineEquivalenceVerdict:
    """Decide invertible affine equivalence with exact coordinates and a cooperative deadline.

    A candidate is one singleton translation, one line orientation, or one ordered
    target triple. The deadline is checked during search and at input conversion and
    sort boundaries. Budget exhaustion gives a non-exhaustive undecided verdict.
    """
    if type(max_candidates) is not int or max_candidates < 0:
        raise ValueError("max_candidates must be a nonnegative integer")
    if type(seconds) not in (int, float) or not 0 <= seconds < math.inf:
        raise ValueError("seconds must be finite and nonnegative")
    started = time.monotonic()
    tried = 0
    rank = None

    def check() -> None:
        if time.monotonic() - started >= seconds:
            raise _BudgetExhausted("cooperative time budget exhausted")

    def begin_candidate() -> None:
        nonlocal tried
        check()
        if tried >= max_candidates:
            raise _BudgetExhausted("candidate budget exhausted")
        tried += 1

    try:
        exact_x = _as_exact_points(x)
        check()
        exact_y = _as_exact_points(y)
        if not exact_x or not exact_y:
            raise ValueError("an image must be non-empty")
        check()
        if max_candidates == 0:
            raise _BudgetExhausted("candidate budget exhausted")
        n = len(exact_x)
        index_x = set(exact_x)
        index_y = {point: index for index, point in enumerate(exact_y)}
        check()
        if len(index_x) != n or len(index_y) != len(exact_y):
            return AffineEquivalenceVerdict(
                False, False, True, None, tried, "duplicate coordinates do not identify a unique point set"
            )
        if n != len(exact_y):
            return AffineEquivalenceVerdict(False, True, False, None, tried, "cardinalities differ")
        basis_x = _affine_basis(exact_x, check)
        basis_y = _affine_basis(exact_y, check)
        check()
        if len(basis_x) != len(basis_y):
            return AffineEquivalenceVerdict(False, True, False, None, tried, "affine ranks differ")
        rank = len(basis_x) - 1

        if rank == 0:
            begin_candidate()
            matrix = ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))
            translation = (exact_y[0][0] - exact_x[0][0], exact_y[0][1] - exact_x[0][1])
            witness = GeometricWitness(matrix, translation, {0: 0}, None, n, rank, ((0,), (0,)))
            check()
            return AffineEquivalenceVerdict(True, True, False, witness, tried, "singleton translation", rank, witness.control_points)

        if rank == 1:
            order_x = _line_order(exact_x, basis_x)
            order_y = _line_order(exact_y, basis_y)
            source_ids = (order_x[0], order_x[-1])
            target_controls = ((order_y[0], order_y[-1]), (order_y[-1], order_y[0]))
            source_frame = _line_frame(exact_x, source_ids)
        else:
            source_ids = basis_x
            target_controls = itertools.permutations(range(n), 3)
            source_frame = tuple(exact_x[index] for index in source_ids)

        for target_ids in target_controls:
            begin_candidate()
            if rank == 1:
                target_frame = _line_frame(exact_y, target_ids)
            else:
                target_frame = tuple(exact_y[index] for index in target_ids)
            solved = solve_affine_from_three(source_frame, target_frame)
            if solved is None:
                continue
            matrix, translation = solved
            controls = (source_ids, target_ids)
            mapping: dict[int, int] = {}
            witness = GeometricWitness(matrix, translation, mapping, controls if rank == 2 else None, n, rank, controls)
            # For rank one, testing the endpoint map on all points is equivalent to
            # comparing the endpoint-normalized sequences in the selected order.
            for source_index, point in enumerate(exact_x):
                check()
                target_index = index_y.get(witness.apply(point))
                if target_index is None:
                    break
                mapping[source_index] = target_index
            else:
                check()
                return AffineEquivalenceVerdict(
                    True, True, False, witness, tried, "an invertible affine map reproduces Y", rank, controls
                )
        check()
        return AffineEquivalenceVerdict(
            False, True, False, None, tried, "all admissible controls were tested without a match", rank
        )
    except _BudgetExhausted as error:
        return AffineEquivalenceVerdict(False, False, True, None, tried, str(error), rank)
