import pytest

from text2sql.compare import mcnemar_exact


def test_no_disagreements_is_not_significant():
    assert mcnemar_exact(0, 0) == 1.0


def test_balanced_disagreements_is_not_significant():
    assert mcnemar_exact(10, 10) == 1.0


def test_matches_a_known_value():
    assert mcnemar_exact(104, 38) == pytest.approx(2.78e-8, rel=0.01)


def test_is_symmetric():
    assert mcnemar_exact(3, 12) == mcnemar_exact(12, 3)
