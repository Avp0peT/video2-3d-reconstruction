"""Code equivalence, with two independent decision routes that cross-check each other.

The relation being implemented
------------------------------
Two codes are equivalent when there is a **bijection**

.. math::

    \\psi : M_A \\to M_B

that preserves every corresponding area ratio.  Note what the source does *not* say:
it does not require the codes to be literally identical as data structures.  Two
images whose points are numbered differently have different ``M_A`` and different
index sets inside every :class:`~kozlov_lab.coding.model.RatioEntry`, and they are
equivalent anyway — that is precisely the renumbering the definition is about.

This is why the model keeps the indexing: collapsing ``T_A`` into a bag of numbers
would make the *definition* unimplementable, not merely less efficient.

Two routes, deliberately
------------------------
1. **Code route** (:func:`codes_equivalent_exact` / :func:`codes_equivalent_numeric`)
   — search for :math:`\\psi` directly.  This is the route the theory describes.
2. **Geometric route** (:func:`affine_equivalent_exact`) — solve for an affine map
   from one control triple and check that the images coincide as *sets*, using exact
   rational arithmetic.  It knows nothing about codes.

Theorem 1 says the two must agree on the domain where it applies, so running both and
comparing is a genuine test of the implementation rather than of itself.  That is what
:func:`cross_check_exact` does, and it is the discipline the project applies
everywhere else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import itertools
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from .model import (
    KozlovImageCode,
    ModeMismatchError,
    RatioEntry,
    Triple,
)
from .exact import build_kozlov_image_code_exact

__all__ = [
    "KozlovCodeEquivalence",
    "kozlov_codes_equivalent",
    "entries_touching",
    "refine_colours_joint",
    "ColourRegistry",
    "set_colour_hash",
    "brute_force_bijection",
    "GEOMETRIC_ROUTE_DEPENDENCIES",
    "AffineEquivalenceResult",
    "find_bijection",
    "codes_equivalent_exact",
    "codes_equivalent_numeric",
    "images_equivalent_by_code_exact",
    "affine_equivalent_exact",
    "cross_check_exact",
    "DEFAULT_SEARCH_BUDGET",
]

#: Upper bound on the number of candidate bijections verified before giving up.
#: Exceeding it yields ``undecided=True`` — *not* ``False*.  "I could not decide" and
#: "they are not equivalent" are different answers, and conflating them would turn a
#: budget limit into a false negative.
DEFAULT_SEARCH_BUDGET = 20_000


@dataclass(frozen=True)
class KozlovCodeEquivalence:
    """Outcome of the code route."""

    equivalent: bool
    undecided: bool
    reason: str
    bijection: Mapping[int, int] | None
    candidates_examined: int
    n_entries_a: int
    n_entries_b: int
    tolerance: float | None
    cross_check: Mapping[str, Any] | None = field(default=None)

    def describe(self, lang: str = "zh") -> str:
        if self.undecided:
            verdict = {"zh": "无法判定（搜索预算耗尽）", "en": "undecided (search budget exhausted)"}
        elif self.equivalent:
            verdict = {"zh": "代码等价", "en": "codes equivalent"}
        else:
            verdict = {"zh": "代码不等价", "en": "codes not equivalent"}
        text = verdict.get(lang, verdict["en"])
        lines = [
            f"{text}",
            f"reason: {self.reason}",
            f"entries: A={self.n_entries_a}, B={self.n_entries_b}; "
            f"candidates examined={self.candidates_examined}",
            f"tolerance: {self.tolerance if self.tolerance is not None else 'exact'}",
        ]
        if self.bijection:
            lines.append(f"psi: {dict(sorted(self.bijection.items()))}")
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        return {
            "equivalent": self.equivalent,
            "undecided": self.undecided,
            "reason": self.reason,
            "bijection": dict(sorted(self.bijection.items())) if self.bijection else None,
            "candidates_examined": self.candidates_examined,
            "n_entries_a": self.n_entries_a,
            "n_entries_b": self.n_entries_b,
            "tolerance": self.tolerance,
            "cross_check": dict(self.cross_check) if self.cross_check else None,
        }


@dataclass(frozen=True)
class AffineEquivalenceResult:
    """Outcome of the geometric route."""

    equivalent: bool
    undecided: bool
    reason: str
    matrix: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]] | None
    translation: tuple[Fraction, Fraction] | None
    control_triple: tuple[Triple, Triple] | None
    point_mapping: Mapping[int, int] | None
    affine_rank: int | None = None
    control_points: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    def describe(self, lang: str = "zh") -> str:
        if self.undecided:
            verdict = {"zh": "无法判定", "en": "undecided"}
        elif self.equivalent:
            verdict = {"zh": "存在仿射变换", "en": "an affine map exists"}
        else:
            verdict = {"zh": "不存在仿射变换", "en": "no affine map exists"}
        return f"{verdict.get(lang, verdict['en'])}\nreason: {self.reason}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "equivalent": self.equivalent,
            "undecided": self.undecided,
            "reason": self.reason,
            "matrix": [[str(v) for v in row] for row in self.matrix] if self.matrix else None,
            "translation": [str(v) for v in self.translation] if self.translation else None,
            "point_mapping": dict(sorted(self.point_mapping.items())) if self.point_mapping else None,
            "affine_rank": self.affine_rank,
            "control_points": [list(indices) for indices in self.control_points] if self.control_points else None,
        }


# --------------------------------------------------------------------------- #
# route 1: search for the bijection psi
# --------------------------------------------------------------------------- #
def _verify_bijection(
    a: KozlovImageCode,
    b: KozlovImageCode,
    psi: Mapping[int, int],
    tolerance: float | None,
) -> bool:
    """Whether ``psi`` maps every entry of ``a`` onto an entry of ``b``.

    The check is done by *lookup on the index pair*, not by comparing values in bulk:
    an implementation that compared the two value multisets instead would accept
    bijections that scramble which triples produced which ratio — exactly the
    correlation structure the source's indexing encodes.
    """
    index_b = {(entry.numerator, entry.denominator): entry for entry in b.entries}
    for entry in a.entries:
        mapped_numerator = frozenset(psi[label] for label in entry.numerator)
        mapped_denominator = frozenset(psi[label] for label in entry.denominator)
        target = index_b.get((mapped_numerator, mapped_denominator))
        if target is None:
            return False
        if tolerance is None:
            if entry.value != target.value:
                return False
        elif abs(float(entry.value) - float(target.value)) > tolerance:
            return False
    return True


def entries_touching(code: KozlovImageCode) -> dict[int, list[RatioEntry]]:
    """For each label, the entries in whose numerator or denominator it appears.

    Built once and reused: the alternative — scanning all of ``T_A`` per label — turns the
    refinement into ``O(n |T_A|)`` with a large constant, and the indexing is the same
    information the definition already carries.
    """
    groups: dict[int, list[RatioEntry]] = {label: [] for label in code.labels}
    for entry in code.entries:
        for label in entry.numerator:
            groups[label].append(entry)
        for label in entry.denominator:
            if label not in entry.numerator:
                groups[label].append(entry)
    return groups


def _value_key(value: Any, tolerance: float | None) -> str:
    """A value's contribution to a colour, quantised when a tolerance is in force.

    For exact codes the exact spelling is used: ``str(Fraction(1, 2))`` is ``"1/2"``, so
    identical rationals give identical strings.

    For **numeric** codes the value must not be used verbatim: two equivalent images whose
    float codes differ in the last bit would land in different colour classes, the prune would
    exclude the true correspondence, and the engine would report a false negative — the prune
    itself becoming the bug.  Quantising to the comparison's own tolerance keeps the colour
    consistent with what the comparison is willing to accept.
    """
    if tolerance is None or tolerance <= 0:
        return str(value)
    return repr(round(float(value) / tolerance))


#: Injectable hash used **only to bucket** structural keys.  Overriding it can change how
#: fast the refinement runs, and can never change what it concludes — see
#: :class:`ColourRegistry`.  It exists so that a test can force every key into one bucket and
#: demonstrate exactly that.
_COLOUR_HASH: "Callable[[Any], Any]" = hash


def set_colour_hash(hash_fn: "Callable[[Any], Any] | None") -> None:
    """Replace the bucket hash (tests, and nothing else should need this).

    See ``tests/test_kozlov_refinement_collisions.py``: with ``lambda key: 0`` every key lands
    in a single bucket, so equality is decided purely by the full structural comparison, and
    every exact equivalence answer must remain correct.  If that injection ever changed an
    answer, then a hash would have reached the mathematical semantics — which F4.3 forbids.
    """
    global _COLOUR_HASH
    _COLOUR_HASH = hash if hash_fn is None else hash_fn


class ColourRegistry:
    """Shared interning of structural colour keys into small integer ids.

    The design the specification asks for, and the reason for each part:

    * the **structural key** is an exact nested tuple of small integers and value strings —
      no hashing anywhere in it, so the key *is* the structure;
    * keys are interned in **one registry shared by both codes** (``X ∪ Y``), so "colour 17"
      means the same structure in ``X`` and in ``Y`` by construction rather than by luck;
    * the injectable hash is used **only to choose a bucket**, and every bucket entry is
      confirmed by a full key comparison.  A collision therefore costs a comparison and never
      a wrong answer — which is what makes the collision-injection test meaningful rather
      than decorative;
    * ids are small integers, so the next refinement round embeds integers rather than
      strings.  (An earlier version embedded stringified colours, which grew like
      ``O(|T_A|^2)``: 110 s at ``n = 6``.  The structural key has the same asymptotic cost as
      the digest version and is collision-proof.)
    """

    __slots__ = ("_buckets", "_next", "comparisons")

    def __init__(self) -> None:
        self._buckets: dict[Any, list[tuple[Any, int]]] = {}
        self._next = 0
        #: Counted so the tests can show that a forced collision adds comparisons rather than
        #: changing results.
        self.comparisons = 0

    def intern(self, key: Any) -> int:
        bucket = self._buckets.setdefault(_COLOUR_HASH(key), [])
        for existing_key, identifier in bucket:
            self.comparisons += 1
            if existing_key == key:
                return identifier
        identifier = self._next
        self._next += 1
        bucket.append((key, identifier))
        return identifier

    @property
    def n_colours(self) -> int:
        return self._next

    def verify_injective(self) -> None:
        """Assert equal ids imply equal keys — i.e. the interning lost no distinctions."""
        seen: dict[int, Any] = {}
        for bucket in self._buckets.values():
            for key, identifier in bucket:
                if identifier in seen:
                    raise AssertionError(
                        f"two different structural keys were interned to id {identifier}: "
                        "the registry is not injective"
                    )
                seen[identifier] = key


def refine_colours_joint(
    a: KozlovImageCode,
    b: KozlovImageCode,
    *,
    rounds: int = 1,
    tolerance: float | None = None,
    registry: "ColourRegistry | None" = None,
) -> tuple[dict[int, int], dict[int, int], ColourRegistry]:
    """Iterative colour refinement of two codes **in one shared universe**.

    Returns ``(colours_a, colours_b, registry)`` where the colours are integer ids drawn from
    the same registry.

    "Co-invariant" is the property that makes the pruning legitimate: if ``psi`` is a valid
    equivalence then ``colour_A(i) == colour_B(psi(i))`` for every ``i``, so labels of
    different colours can never correspond.  The refinement therefore only ever *shrinks the
    candidate set*; it never decides anything.

    Round 0 — the label's own fingerprint: the multiset of ``(role, value)`` over the entries
    it takes part in.

    Round *r* — ``(previous id, multiset over entries of (role, value, sorted previous ids of
    the other labels in that entry))``.  Using the other labels' *ids* rather than their names
    is what keeps the quantity invariant under relabelling; using the **same registry for both
    codes** is what makes ids comparable across them.

    Note that a single-code version would be meaningless: ids from two independent registries
    are not comparable, so the co-invariance is a property of the *pair*.
    """
    registry = registry or ColourRegistry()
    groups_a = entries_touching(a)
    groups_b = entries_touching(b)

    def _round_zero(groups: dict[int, list[RatioEntry]], labels: frozenset[int]) -> dict[int, int]:
        result: dict[int, int] = {}
        for label in sorted(labels):
            terms = []
            for entry in groups[label]:
                role = ("n" if label in entry.numerator else "") + ("d" if label in entry.denominator else "")
                terms.append((role, _value_key(entry.value, tolerance)))
            terms.sort()
            result[label] = registry.intern(("r0", tuple(terms)))
        return result

    colours_a = _round_zero(groups_a, a.labels)
    colours_b = _round_zero(groups_b, b.labels)

    for _ in range(rounds):
        def _refine(groups: dict[int, list[RatioEntry]], current: dict[int, int], labels: frozenset[int]) -> dict[int, int]:
            result: dict[int, int] = {}
            for label in sorted(labels):
                terms = []
                for entry in groups[label]:
                    role = ("n" if label in entry.numerator else "") + ("d" if label in entry.denominator else "")
                    others = tuple(
                        sorted(current[other] for other in (entry.numerator | entry.denominator) if other != label)
                    )
                    terms.append((role, _value_key(entry.value, tolerance), others))
                terms.sort()
                result[label] = registry.intern(("r", current[label], tuple(terms)))
            return result

        colours_a = _refine(groups_a, colours_a, a.labels)
        colours_b = _refine(groups_b, colours_b, b.labels)

    registry.verify_injective()
    return colours_a, colours_b, registry


def find_bijection(
    a: KozlovImageCode,
    b: KozlovImageCode,
    *,
    tolerance: float | None = None,
    budget: int = DEFAULT_SEARCH_BUDGET,
    refinement_rounds: int = 1,
) -> tuple[Mapping[int, int] | None, str, int, bool]:
    r"""Search for the renumbering :math:`\psi` making the two codes correspond.

    Returns ``(bijection_or_None, reason, nodes_examined, undecided)``.

    The search is a backtracking assignment pruned by :func:`refine_colours`, with a
    partial-consistency check after every assignment: whenever the last unassigned label of
    an entry gets a value, that entry's image must already exist in the other code with an
    equal value.  A mismatch prunes the branch immediately, instead of being discovered at
    the end of a completed permutation.

    ``n!`` is never enumerated.  For small ``n`` there *is* a brute-force routine —
    :func:`brute_force_bijection` — but its role is to be the oracle this function is tested
    against, not the production path.
    """
    if len(a.labels) != len(b.labels):
        return None, f"label set sizes differ: {len(a.labels)} vs {len(b.labels)}", 0, False
    if a.domain != b.domain:
        # An affine map preserves collinearity and the two-parallel-lines property, so the
        # domain class is itself an affine invariant — a legitimate necessary condition.
        return (
            None,
            f"the two images are in different domain classes ({a.domain} vs {b.domain}); the "
            "domain class is an affine invariant, so they cannot correspond",
            0,
            False,
        )
    if len(a.entries) != len(b.entries):
        return (
            None,
            f"|T_A| differs: {len(a.entries)} vs {len(b.entries)} — a bijection must preserve "
            "every indexed ratio, so this alone refutes equivalence",
            0,
            False,
        )
    a.require_same_mode(b, "find_bijection")

    # Cheap necessary condition — admissible only for exact values, because with floats the
    # last-bit differences would reject genuinely equivalent images (the prune itself would
    # become the bug).
    if a.exact and b.exact and a.value_multiset() != b.value_multiset():
        return None, "the multisets of rho values differ (necessary condition fails)", 0, False

    colours_a, colours_b, registry = refine_colours_joint(
        a, b, rounds=refinement_rounds, tolerance=tolerance
    )
    groups: dict[Any, tuple[list[int], list[int]]] = {}
    for label in sorted(a.labels):
        groups.setdefault(colours_a[label], ([], []))[0].append(label)
    for label in sorted(b.labels):
        if colours_b[label] not in groups:
            return None, "a label colour class is missing from the other code", 0, False
        groups[colours_b[label]][1].append(label)
    for colour, (left, right) in groups.items():
        if len(left) != len(right):
            return (
                None,
                f"colour class sizes differ ({len(left)} vs {len(right)}); no bijection can "
                "preserve the indexed ratios",
                0,
                False,
            )

    index_b = {(entry.numerator, entry.denominator): entry for entry in b.entries}
    touching_a = entries_touching(a)

    def _agrees(entry: RatioEntry, psi: Mapping[int, int]) -> bool:
        mapped = (
            frozenset(psi[label] for label in entry.numerator),
            frozenset(psi[label] for label in entry.denominator),
        )
        target = index_b.get(mapped)
        if target is None:
            return False
        if tolerance is None:
            return entry.value == target.value
        return abs(float(entry.value) - float(target.value)) <= tolerance

    # Most constrained first: smallest colour class, then the label with the most entries.
    ordered_groups = sorted(
        groups.values(), key=lambda pair: (len(pair[0]), -max(len(touching_a[i]) for i in pair[0]))
    )
    psi: dict[int, int] = {}
    nodes = 0

    def recurse(position: int) -> bool:
        nonlocal nodes
        if position == len(ordered_groups):
            return True
        sources, targets = ordered_groups[position]
        for permutation in itertools.permutations(targets):
            if nodes >= budget:
                return False
            nodes += 1
            added = list(zip(sources, permutation))
            for source, target in added:
                psi[source] = target
            ok = True
            for source, _ in added:
                for entry in touching_a[source]:
                    labels = entry.numerator | entry.denominator
                    if all(label in psi for label in labels) and not _agrees(entry, psi):
                        ok = False
                        break
                if not ok:
                    break
            if ok and recurse(position + 1):
                return True
            for source, _ in added:
                psi.pop(source, None)
        return False

    found = recurse(0)
    if nodes >= budget and not found:
        return (
            None,
            f"search budget exhausted ({budget} partial assignments): cannot decide, which is "
            "different from 'not equivalent'",
            nodes,
            True,
        )
    if found:
        return dict(psi), "a bijection preserving every indexed ratio was found", nodes, False
    return (
        None,
        "no bijection preserves the indexed ratios (the backtracking search was exhaustive "
        "within the budget)",
        nodes,
        False,
    )


def brute_force_bijection(
    a: KozlovImageCode, b: KozlovImageCode, *, tolerance: float | None = None, max_n: int = 8
) -> tuple[Mapping[int, int] | None, int]:
    """``n!`` oracle for small codes — the thing the pruned search is tested against.

    Deliberately dumb and deliberately bounded: ``n!`` is fine as a *reference* for
    ``n <= 8`` and unacceptable as a production algorithm, and keeping the honest version
    around is how one knows the clever version is right.
    """
    labels_a = sorted(a.labels)
    if len(labels_a) != len(b.labels):
        return None, 0
    if len(labels_a) > max_n:
        raise ValueError(
            f"brute-force enumeration is capped at n = {max_n}; got {len(labels_a)}. The cap is "
            "the point: n! is an oracle, not a production path."
        )
    if a.exact and b.exact:
        if a.value_multiset() != b.value_multiset():
            return None, 0
    index_b = {(entry.numerator, entry.denominator): entry for entry in b.entries}
    examined = 0
    for permutation in itertools.permutations(sorted(b.labels)):
        examined += 1
        psi = dict(zip(labels_a, permutation))
        ok = True
        for entry in a.entries:
            mapped = (
                frozenset(psi[label] for label in entry.numerator),
                frozenset(psi[label] for label in entry.denominator),
            )
            target = index_b.get(mapped)
            if target is None:
                ok = False
                break
            if tolerance is None:
                if entry.value != target.value:
                    ok = False
                    break
            elif abs(float(entry.value) - float(target.value)) > tolerance:
                ok = False
                break
        if ok:
            return psi, examined
    return None, examined


def codes_equivalent_exact(
    a: KozlovImageCode, b: KozlovImageCode, *, budget: int = DEFAULT_SEARCH_BUDGET
) -> KozlovCodeEquivalence:
    """Decide code equivalence for two exact codes."""
    a.require_same_mode(b, "codes_equivalent_exact")
    if not (a.exact and b.exact):  # pragma: no cover - require_same_mode already refused
        raise ModeMismatchError(a.mode, b.mode, "codes_equivalent_exact")
    psi, reason, examined, undecided = find_bijection(a, b, tolerance=None, budget=budget)
    return KozlovCodeEquivalence(
        equivalent=psi is not None,
        undecided=undecided,
        reason=reason,
        bijection=psi,
        candidates_examined=examined,
        n_entries_a=len(a.entries),
        n_entries_b=len(b.entries),
        tolerance=None,
    )


def codes_equivalent_numeric(
    a: KozlovImageCode,
    b: KozlovImageCode,
    *,
    tolerance: float,
    budget: int = DEFAULT_SEARCH_BUDGET,
) -> KozlovCodeEquivalence:
    """Decide code equivalence for two float codes with a stated tolerance."""
    a.require_same_mode(b, "codes_equivalent_numeric")
    if a.exact or b.exact:  # pragma: no cover - require_same_mode already refused
        raise ModeMismatchError(a.mode, b.mode, "codes_equivalent_numeric")
    if tolerance <= 0:
        raise ValueError("tolerance must be > 0")
    psi, reason, examined, undecided = find_bijection(a, b, tolerance=tolerance, budget=budget)
    return KozlovCodeEquivalence(
        equivalent=psi is not None,
        undecided=undecided,
        reason=reason,
        bijection=psi,
        candidates_examined=examined,
        n_entries_a=len(a.entries),
        n_entries_b=len(b.entries),
        tolerance=tolerance,
    )


def images_equivalent_by_code_exact(x: Any, y: Any, **kwargs: Any) -> KozlovCodeEquivalence:
    """Build both exact codes and decide equivalence (route 1 end to end)."""
    return codes_equivalent_exact(
        build_kozlov_image_code_exact(x), build_kozlov_image_code_exact(y), **kwargs
    )


# --------------------------------------------------------------------------- #
# cross-check
# --------------------------------------------------------------------------- #
def cross_check_exact(x: Any, y: Any, **kwargs: Any) -> dict[str, Any]:
    """Run **both** routes and report whether they agree.

    The agreement is not a tautology: the two routes share no code path beyond the
    input validation. A disagreement is an implementation contradiction only when
    both routes decide within the theorem's general-position domain. This entry
    constructs the area code first: use the geometric API directly for collinear
    inputs. ``kwargs`` configure the code route; geometry uses its default budget.
    An undecided route produces ``routes_agree=None``.
    """
    code_result = images_equivalent_by_code_exact(x, y, **kwargs)
    geometry_result = affine_equivalent_exact(x, y)

    agree: bool | None
    if code_result.undecided or geometry_result.undecided:
        agree = None
    else:
        agree = code_result.equivalent == geometry_result.equivalent

    return {
        "code_route": code_result.as_dict(),
        "geometry_route": geometry_result.as_dict(),
        "routes_agree": agree,
        "note": (
            "the code route implements the definition; the geometric route knows nothing "
            "about codes. Theorem 1 predicts agreement in general position."
        ),
    }


# --------------------------------------------------------------------------- #
# internals
# --------------------------------------------------------------------------- #
def _factorial(n: int) -> int:
    result = 1
    for value in range(2, n + 1):
        result *= value
    return result


def _product_of_permutations(
    groups: Iterable[tuple[list[int], list[int]]]
) -> Iterator[list[tuple[int, int]]]:
    """Yield every assignment of ``a``-labels to ``b``-labels, class by class."""
    group_list = list(groups)

    def recurse(position: int, accumulated: list[tuple[int, int]]) -> Iterator[list[tuple[int, int]]]:
        if position == len(group_list):
            yield accumulated
            return
        labels_a, labels_b = group_list[position]
        for permutation in itertools.permutations(labels_b):
            yield from recurse(position + 1, accumulated + list(zip(labels_a, permutation)))

    yield from recurse(0, [])


# --------------------------------------------------------------------------- #
# the named formal engine
# --------------------------------------------------------------------------- #
#: What the geometric route is allowed to import from this package.  Recorded as data so a
#: later refactor that quietly makes the two routes share machinery fails a test instead of
#: silently destroying the cross-check.
GEOMETRIC_ROUTE_DEPENDENCIES = (
    "kozlov_lab.coding.validation._as_exact_points",
)


def kozlov_codes_equivalent(
    code_x: KozlovImageCode,
    code_y: KozlovImageCode,
    *,
    tolerance: float | None = None,
    budget: int = DEFAULT_SEARCH_BUDGET,
    refinement_rounds: int = 1,
) -> KozlovCodeEquivalence:
    """Formal code equivalence: does a renumbering ``psi`` preserve every indexed ratio?

    This is the single entry point for the definition (4D).  Both thin wrappers
    (:func:`codes_equivalent_exact`, :func:`codes_equivalent_numeric`) delegate here, so
    there is one implementation of the search rather than two.

    ``tolerance`` must be ``None`` for exact codes and a positive float for numeric ones —
    a single parameter whose *value* states which question is being asked, instead of two
    functions that could drift apart.
    """
    code_x.require_same_mode(code_y, "kozlov_codes_equivalent")
    if code_x.exact and tolerance is not None:
        raise ValueError(
            "an exact code comparison must use tolerance=None: with exact values there is "
            "nothing to tolerate, and accepting a tolerance would let a rounding difference "
            "be reported as an equivalence"
        )
    if not code_x.exact and tolerance is None:
        raise ValueError(
            "a numeric code comparison needs an explicit tolerance; there is no defensible "
            "default, and inventing one would hide the choice that makes the verdict meaningful"
        )

    psi, reason, nodes, undecided = find_bijection(
        code_x, code_y, tolerance=tolerance, budget=budget, refinement_rounds=refinement_rounds
    )
    return KozlovCodeEquivalence(
        equivalent=psi is not None,
        undecided=undecided,
        reason=reason,
        bijection=psi,
        candidates_examined=nodes,
        n_entries_a=len(code_x.entries),
        n_entries_b=len(code_y.entries),
        tolerance=tolerance,
    )


def affine_equivalent_exact(
    x: Any, y: Any, *, max_candidates: int = 100_000, seconds: float = 5.0
) -> AffineEquivalenceResult:
    """Geometric route, delegating to :mod:`kozlov_lab.coding.geometric`.

    Kept as a forwarding function so existing callers keep working while the implementation
    lives in a module that imports nothing from the code layer.  The distinction is the whole
    point of the cross-check, so it is enforced by
    ``tests/test_kozlov_equivalence.py::test_geometric_route_dependencies``.
    """
    from .geometric import check_geometric_equivalence

    verdict = check_geometric_equivalence(x, y, max_candidates=max_candidates, seconds=seconds)
    witness = verdict.witness
    triples = witness.control_triples if witness else None
    return AffineEquivalenceResult(
        equivalent=verdict.equivalent,
        undecided=verdict.undecided,
        reason=verdict.reason,
        matrix=witness.matrix if witness else None,
        translation=witness.translation if witness else None,
        control_triple=(frozenset(triples[0]), frozenset(triples[1])) if triples else None,
        point_mapping=None if witness is None else witness.point_mapping,
        affine_rank=verdict.affine_rank,
        control_points=verdict.control_points,
    )
