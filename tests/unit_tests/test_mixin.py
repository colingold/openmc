"""Unit tests for ID management helpers in openmc/mixin.py."""
import numpy as np
import pytest

import openmc
from openmc.mixin import EqualityMixin, IDWarning


@pytest.fixture
def clean_ids():
    """Save and restore the global ID counters touched by these tests."""
    classes = openmc.mixin.IDManagerMixin.__subclasses__()
    saved = {c: (c.next_id, set(c.used_ids)) for c in classes}
    openmc.reset_auto_ids()
    yield
    # Restore in place: some classes share one used_ids set (e.g. Lattice
    # and UniverseBase), so the set objects must not be replaced.
    for c, (next_id, used) in saved.items():
        c.next_id = next_id
        c.used_ids.clear()
    for c, (next_id, used) in saved.items():
        c.used_ids.update(used)


def test_auto_ids_increment(clean_ids):
    a = openmc.Material()
    b = openmc.Material()
    assert (a.id, b.id) == (1, 2)
    # Counters are per class hierarchy
    assert openmc.Cell().id == 1


def test_explicit_id_skipped_by_auto(clean_ids):
    s = openmc.Sphere(surface_id=2)
    assert openmc.Sphere().id == 1
    assert openmc.Sphere().id == 3
    assert s.id == 2


def test_duplicate_id_warns(clean_ids):
    openmc.Cell(cell_id=5)
    with pytest.warns(IDWarning):
        openmc.Cell(cell_id=5)


def test_invalid_ids(clean_ids):
    with pytest.raises(ValueError):
        openmc.Material(material_id=-1)
    with pytest.raises(TypeError):
        openmc.Material(material_id=1.5)


def test_reserve_ids(clean_ids):
    openmc.mixin.reserve_ids([1, 2, 3], cls=openmc.Cell)
    assert openmc.Cell().id == 4
    # Other classes are unaffected when cls is given
    assert openmc.Material().id == 1

    openmc.mixin.reserve_ids([2])
    assert openmc.Material().id == 3


def test_set_auto_id(clean_ids):
    openmc.mixin.set_auto_id(100)
    assert openmc.Material().id == 100
    assert openmc.Tally().id == 100
    assert openmc.Material().id == 101


def test_reset_auto_ids(clean_ids):
    openmc.Material()
    openmc.Material()
    openmc.reset_auto_ids()
    assert openmc.Material().id == 1


class _Thing(EqualityMixin):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


@pytest.mark.parametrize("a,b,equal", [
    (dict(x=1, y=2), dict(x=1, y=2), True),
    (dict(x=1, y=2), dict(x=1, y=3), False),
    (dict(x=np.array([1, 2]), y='a'), dict(x=np.array([1, 2]), y='a'), True),
    (dict(x=np.array([1, 2]), y='a'), dict(x=np.array([1, 3]), y='a'), False),
    (dict(x=[np.ones(2), np.zeros(3)]), dict(x=[np.ones(2), np.zeros(3)]), True),
    (dict(x=[np.ones(2)]), dict(x=[np.ones(3)]), False),
    (dict(x={'a': np.ones(2)}), dict(x={'a': np.ones(2)}), True),
    (dict(x={'a': np.ones(2)}), dict(x={'b': np.ones(2)}), False),
    (dict(x=1), dict(x=1, y=2), False),
])
def test_equality_mixin(a, b, equal):
    assert (_Thing(**a) == _Thing(**b)) is equal
