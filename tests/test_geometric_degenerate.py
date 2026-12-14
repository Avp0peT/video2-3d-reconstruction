"""Independent finite affine-geometry checks on exact rational point sets."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import permutations
import random
from types import SimpleNamespace

import numpy as np
import pytest

from kozlov_lab.coding import geometric
from kozlov_lab.coding.equivalence import affine_equivalent_exact
from kozlov_lab.coding.unknown_proportionality2019 import search_unknown_proportionality2019


def exact(points):
    return tuple(tuple(map(F, point)) for point in points)


SQUARE = exact(((0, 0), (1, 0), (0, 1), (1, 1)))
LINE4 = exact(((0, 0), (1, 0), (2, 0), (3, 0)))
LINE = exact(((0, 0), (1, 0), (3, 0)))


def column_rank(rows):
    """Exact Gaussian row reduction independent of the production anchor solver."""
    rows = [list(map(F, row)) for row in rows]
    pivot_row = 0
    for col in range(len(rows[0])):
        pivot = next((i for i in range(pivot_row, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
        for i in range(pivot_row + 1, len(rows)):
            factor = rows[i][col] / rows[pivot_row][col]
            rows[i] = [a - factor * b for a, b in zip(rows[i], rows[pivot_row])]
        pivot_row += 1
        if pivot_row == len(rows):
            break
    return pivot_row


def exhaustive_oracle(source, target):
    """Each bijection must solve both target coordinates as affine functions.

    Equal affine ranks then make the map invertible on the hulls. A hull
    isomorphism in dimension zero or one extends to an invertible plane map.
    """
    if len(source) != len(target):
        return False
    assert 1 <= len(source) <= 6
    design = [(*p, 1) for p in source]
    rank = column_rank(design)
    if rank != column_rank([(*p, 1) for p in target]):
        return False
    return any(column_rank([(*row, *p) for row, p in zip(design, ordered)]) == rank
               for ordered in permutations(target))


def test_rank_two_cannot_collapse_to_line():
    verdict = geometric.check_geometric_equivalence(SQUARE, LINE4)
    assert verdict.exhaustive and not verdict.undecided
    assert not verdict.equivalent and verdict.witness is None


def test_find_collinear_returns_invertible_witness():
    witness = geometric.find_exact_affine_witness(LINE, LINE)
    assert witness is not None and witness.determinant != 0


def test_find_different_sizes_returns_none():
    assert geometric.find_exact_affine_witness(SQUARE, LINE) is None


def test_empty_mapping_is_not_a_witness():
    witness = geometric.GeometricWitness(
        matrix=((F(1), F(0)), (F(0), F(1))),
        translation=(F(0), F(0)),
        point_mapping={},
        control_triples=((0, 1, 2), (0, 1, 2)),
        n_points=4,
    )
    assert not witness.verify(SQUARE, SQUARE)


@pytest.mark.parametrize('source,target,expected', [
    (((0, 0),), ((9, 3),), True),
    (((0, 0), (4, 0)), ((2, 7), (2, -1)), True),
    (LINE, ((0, 0), (0, 1), (0, 3)), True),
    (LINE, ((0, 0), (0, 2), (0, 3)), True),
    (LINE, ((0, 0), (0, 1), (0, 4)), False),
    (LINE4, SQUARE, False),
    (SQUARE, ((0, 0), (2, 0), (0, 1), (1, 1)), False),
    (((0, 0), (1, 0), (2, 0), (3, 0), (0, 1)),
     ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1)), False),
])
def test_matches_independent_oracle(source, target, expected):
    source, target = exact(source), exact(target)
    assert exhaustive_oracle(source, target) is expected
    for first, second in ((source, target), (target, source)):
        verdict = geometric.check_geometric_equivalence(first, second)
        assert not verdict.undecided and verdict.equivalent is expected
        if expected:
            witness = verdict.witness
            rank = column_rank([(*p, 1) for p in first]) - 1
            assert witness.affine_rank == rank
            assert witness.determinant != 0 and witness.verify(first, second)
            assert len(witness.control_points[0]) == len(witness.control_points[1]) == rank + 1
            assert (witness.control_triples is None) is (rank < 2)
            assert {witness.apply(point) for point in first} == set(second)
        else:
            assert verdict.exhaustive and verdict.witness is None


def test_fixed_seed_rational_affine_examples_and_perturbations():
    rng = random.Random(29)
    for rank in (1, 2):
        for _ in range(5):
            params = rng.sample(range(-20, 21), 5)
            source = exact([(v, 3 * v - 2) for v in params] if rank == 1 else
                           [(v, v * v) for v in params])
            target = [(F(2, 3)*x + y - 4, -x + F(5, 7)*y + 3) for x, y in source]
            rng.shuffle(target)
            assert exhaustive_oracle(source, target)
            assert geometric.check_geometric_equivalence(source, target).equivalent
            x, y = target[0]
            delta = (F(11, 3), F(2, 21)) if rank == 1 else (F(1, 13), F(2, 17))
            changed = [(x + delta[0], y + delta[1]), *target[1:]]
            assert len(set(changed)) == len(changed)
            verdict = geometric.check_geometric_equivalence(source, changed)
            assert not verdict.undecided
            assert verdict.equivalent == exhaustive_oracle(source, changed)


@pytest.mark.parametrize('change', [
    {'matrix': ((F(1), F(0)), (F(0), F(0)))},
    {'point_mapping': {0: 0}},
    {'point_mapping': {0: 0, 1: 0, 2: 2, 3: 3}},
    {'point_mapping': {0: 0, 1: 1, 2: 2, 4: 3}},
    {'point_mapping': {0: 0, 1: 1, 2: 2, 3: -1}},
    {'n_points': 3},
])
def test_rejects_forged_witness(change):
    witness = geometric.find_exact_affine_witness(SQUARE, SQUARE)
    assert witness.verify(SQUARE, SQUARE)
    assert not replace(witness, **change).verify(SQUARE, SQUARE)


@pytest.mark.parametrize('side', ['both', 'source', 'target'])
def test_duplicate_input_remains_undecided(side):
    points = exact(((0, 0), (0, 0)))
    other = exact(((1, 2),))
    source = other if side == 'target' else points
    target = other if side == 'source' else points
    verdict = geometric.check_geometric_equivalence(source, target)
    assert verdict.undecided and not verdict.equivalent and verdict.witness is None


@pytest.mark.parametrize('empty', [(), np.empty((0, 2))])
def test_empty_inputs_rejected_consistently(empty):
    with pytest.raises(ValueError, match='non-empty'):
        geometric.check_geometric_equivalence(empty, empty)


@pytest.mark.parametrize('kwargs', [{'max_candidates': 0}, {'seconds': 0}])
def test_zero_budget_propagates_without_positive_or_negative_proof(kwargs):
    verdict = geometric.check_geometric_equivalence(LINE, LINE, **kwargs)
    assert verdict.undecided and not verdict.equivalent and not verdict.exhaustive
    assert verdict.witness is None and verdict.candidates_tried == 0
    assert geometric.find_exact_affine_witness(LINE, LINE, **kwargs) is None
    forwarded = affine_equivalent_exact(LINE, LINE, **kwargs)
    assert forwarded.undecided and not forwarded.equivalent
    assert forwarded.matrix is None


def test_exhaustion_after_first_direction_and_complete_second_direction():
    target = exact(((0, 0), (0, 2), (0, 3)))
    result = geometric.check_geometric_equivalence(LINE, target, max_candidates=1)
    assert result.undecided and not result.equivalent and result.candidates_tried == 1
    result = geometric.check_geometric_equivalence(LINE, target, max_candidates=2)
    assert result.equivalent and not result.undecided and result.candidates_tried == 2


def test_deadline_during_candidate_discards_unfinished_witness(monkeypatch):
    clock = [0.0]
    original_apply = geometric.GeometricWitness.apply

    def apply_and_expire(witness, point):
        answer = original_apply(witness, point)
        clock[0] = 2.0
        return answer

    monkeypatch.setattr(geometric, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(geometric.GeometricWitness, 'apply', apply_and_expire)
    result = geometric.check_geometric_equivalence(LINE, LINE, seconds=1)
    assert result.undecided and not result.equivalent and not result.exhaustive
    assert result.witness is None and result.candidates_tried == 1


def test_forwarder_returns_low_rank_witness_and_no_triple():
    result = affine_equivalent_exact(LINE, exact(((0, 0), (0, 2), (0, 3))))
    assert result.equivalent and not result.undecided and result.control_triple is None
    assert len(result.point_mapping) == len(LINE)


def test_geometric_positive_does_not_change_paper_proportionality_domain():
    points = dict(enumerate(LINE))
    assert geometric.check_geometric_equivalence(LINE, LINE).equivalent
    result = search_unknown_proportionality2019(points, points)
    assert result['status'] == 'UNSUPPORTED'
    assert result['paper_proportionality'] is None and result['certificate'] is None
