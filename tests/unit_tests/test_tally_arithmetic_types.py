"""Unit tests for the helper types in openmc/arithmetic.py used by tally
arithmetic and aggregation."""
import numpy as np
import pytest

import openmc
from openmc.arithmetic import (
    AggregateFilter, AggregateNuclide, AggregateScore, CrossFilter,
    CrossNuclide, CrossScore)


def test_cross_score():
    s = CrossScore('flux', 'total', '*')
    assert repr(s) == '(flux * total)'
    nested = CrossScore(s, 'fission', '/')
    assert repr(nested) == '((flux * total) / fission)'
    assert s == CrossScore('flux', 'total', '*')
    assert hash(s) == hash(CrossScore('flux', 'total', '*'))
    assert s != CrossScore('flux', 'total', '+')
    with pytest.raises(ValueError):
        CrossScore('flux', 'total', '%')
    with pytest.raises(TypeError):
        CrossScore(1, 'total', '*')


def test_cross_nuclide():
    n = CrossNuclide('U235', 'U238', '+')
    assert n.name == '(U235 + U238)'
    assert repr(n) == n.name
    nested = CrossNuclide(n, 'O16', '-')
    assert nested.name == '((U235 + U238) - O16)'
    assert n == CrossNuclide('U235', 'U238', '+')
    with pytest.raises(ValueError):
        CrossNuclide('U235', 'U238', 'x')


def test_cross_filter():
    ef = openmc.EnergyFilter([0.0, 1.0, 2.0, 3.0])
    cf = openmc.CellFilter([10, 20])
    xf = CrossFilter(ef, cf, '*')
    assert xf.type == '(energy * cell)'
    assert xf.num_bins == 6
    left, right = xf.bins
    np.testing.assert_array_equal(left, ef.bins)
    np.testing.assert_array_equal(right, cf.bins)
    assert 'CrossFilter' in repr(xf)
    with pytest.raises(TypeError):
        CrossFilter(ef, 'cell', '*')
    with pytest.raises(ValueError):
        CrossFilter(ef, cf, '&')


def test_cross_filter_bin_index():
    ef = openmc.EnergyFilter([0.0, 1.0, 2.0, 3.0])
    cf = openmc.CellFilter([10, 20])
    xf = CrossFilter(ef, cf, '*')
    # Bins are ordered with the right filter varying fastest
    expected = 0
    for e_bin in [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]:
        for c_bin in [10, 20]:
            assert xf.get_bin_index((e_bin, c_bin)) == expected
            expected += 1


def test_aggregate_score():
    s = AggregateScore(['flux', 'total'], 'sum')
    assert s.name == '(flux, total)'
    assert repr(s) == 'sum(flux, total)'
    assert s == AggregateScore(['flux', 'total'], 'sum')
    assert s != AggregateScore(['flux', 'total'], 'avg')
    with pytest.raises(ValueError):
        AggregateScore(['flux'], 'max')
    with pytest.raises(TypeError):
        AggregateScore([1, 2], 'sum')


def test_aggregate_nuclide():
    n = AggregateNuclide(['U235', CrossNuclide('U238', 'O16', '*')], 'avg')
    assert n.name == '(U235, (U238 * O16))'
    assert repr(n) == 'avg(U235, (U238 * O16))'
    assert hash(n) == hash(AggregateNuclide(
        ['U235', CrossNuclide('U238', 'O16', '*')], 'avg'))
    with pytest.raises(ValueError):
        AggregateNuclide(['U235'], 'prod')


def test_aggregate_filter_basics():
    ef = openmc.EnergyFilter([0.0, 1.0, 2.0, 3.0])
    af = AggregateFilter(ef, [((0.0, 1.0), (1.0, 2.0))], 'sum')
    assert af.type == 'sum(energy)'
    assert af.num_bins == 1
    assert af.shape == (1,)
    assert af.get_bin_index(((0.0, 1.0), (1.0, 2.0))) == 0
    with pytest.raises(ValueError):
        af.get_bin_index(((2.0, 3.0),))
    with pytest.raises(ValueError):
        AggregateFilter(ef, [(0.0, 1.0)], 'median')
    with pytest.raises(ValueError):
        af.type = 'not-a-filter'


def test_aggregate_filter_merge():
    cf = openmc.CellFilter([1, 2, 3, 4])
    a = AggregateFilter(cf, [(1, 2)], 'sum')
    b = AggregateFilter(cf, [(3, 4)], 'sum')
    assert a.can_merge(b)
    m = a.merge(b)
    assert m.bins == [(1, 2), (3, 4)]
    assert a.bins == [(1, 2)]

    # Overlapping bins, different type or a non-aggregate can't be merged
    assert not a.can_merge(AggregateFilter(cf, [(1, 2)], 'sum'))
    assert not a.can_merge(AggregateFilter(cf, [(3, 4)], 'avg'))
    assert not a.can_merge(cf)
    with pytest.raises(ValueError):
        a.merge(AggregateFilter(cf, [(1, 2)], 'sum'))


def test_aggregate_filter_merge_sorts_energy():
    ef = openmc.EnergyFilter([0.0, 1.0, 2.0, 3.0])
    a = AggregateFilter(ef, [((2.0, 3.0),)], 'sum')
    b = AggregateFilter(ef, [((0.0, 1.0),)], 'sum')
    m = a.merge(b)
    assert m.bins == [((0.0, 1.0),), ((2.0, 3.0),)]


def test_aggregate_filter_ordering():
    cell_af = AggregateFilter(openmc.CellFilter([1, 2]), [(1, 2)], 'sum')
    energy_af = AggregateFilter(
        openmc.EnergyFilter([0.0, 1.0, 2.0]), [((0.0, 1.0),)], 'sum')
    # Ordering follows the position of the filter type in _FILTER_TYPES
    from openmc.filter import _FILTER_TYPES
    cell_first = _FILTER_TYPES.index('cell') < _FILTER_TYPES.index('energy')
    assert (energy_af > cell_af) == cell_first
    assert (cell_af > energy_af) == (not cell_first)
    assert not (cell_af > cell_af)


def _make_tally(filters, scores=('flux',), nuclides=('total',)):
    t = openmc.Tally()
    t.filters = list(filters)
    t.scores = list(scores)
    t.nuclides = list(nuclides)
    n = int(np.prod([f.num_bins for f in filters]))
    shape = (n, len(nuclides), len(scores))
    t._mean = np.arange(1.0, np.prod(shape) + 1).reshape(shape)
    t._std_dev = 0.1*t._mean
    t._derived = True
    return t


def test_summation_dataframe_inner_filter():
    """Summing over the bins of a filter that is not the last one in the
    tally produces an AggregateFilter with a stride > 1."""
    ef = openmc.EnergyFilter([0.0, 1.0, 2.0, 3.0])
    cf = openmc.CellFilter([1, 2])
    t = _make_tally([ef, cf])
    s = t.summation(filter_type=openmc.EnergyFilter,
                    filter_bins=[(0.0, 1.0), (1.0, 2.0)])
    assert isinstance(s.filters[0], AggregateFilter)
    # mean was [[1, 2], [3, 4], [5, 6]] in (energy, cell); summing the first
    # two energy bins gives [4, 6]
    np.testing.assert_allclose(s.mean.ravel(), [4.0, 6.0])
    df = s.get_pandas_dataframe()
    assert len(df) == 2
    assert list(df['mean']) == [4.0, 6.0]
    assert list(df['cell']) == [1, 2]


def test_summation_dataframe_outer_filter():
    ef = openmc.EnergyFilter([0.0, 1.0, 2.0, 3.0])
    cf = openmc.CellFilter([1, 2])
    t = _make_tally([cf, ef])
    s = t.summation(filter_type=openmc.CellFilter, filter_bins=[1, 2])
    np.testing.assert_allclose(s.mean.ravel(), [5.0, 7.0, 9.0])
    df = s.get_pandas_dataframe()
    assert len(df) == 3
    assert 'sum(cell)' in df.columns


def test_average_nuclides_and_scores():
    ef = openmc.EnergyFilter([0.0, 1.0, 2.0])
    t = _make_tally([ef], scores=('flux', 'total'),
                    nuclides=('U235', 'U238'))
    avg = t.average(nuclides=['U235', 'U238'])
    assert isinstance(avg.nuclides[0], AggregateNuclide)
    assert avg.nuclides[0].aggregate_op == 'avg'
    np.testing.assert_allclose(avg.mean, t.mean.mean(axis=1, keepdims=True))

    tot = t.summation(scores=['flux', 'total'])
    assert isinstance(tot.scores[0], AggregateScore)
    np.testing.assert_allclose(tot.mean, t.mean.sum(axis=2, keepdims=True))


def test_aggregate_of_cross_filter():
    xf = CrossFilter(openmc.EnergyFilter([0.0, 1.0]),
                     openmc.CellFilter([1]), '+')
    af = AggregateFilter(xf, [(((0.0, 1.0),), (1,))], 'avg')
    assert af.type == 'avg((energy + cell))'


def test_filter_ordering_is_consistent():
    """Filters of different types must sort the same regardless of input
    order, since Tally.can_merge compares sorted filter lists."""
    e = openmc.EnergyFilter([0.0, 1.0])
    c = openmc.CellFilter([1])
    m = openmc.MaterialFilter([1])
    assert sorted([e, c, m]) == sorted([m, e, c]) == sorted([c, m, e])
    assert e > c and not c > e


def test_sort_mixed_filter_and_aggregate_filter():
    # Tally.can_merge sorts filter lists that can hold both kinds
    energy = openmc.EnergyFilter([0.0, 0.625, 20.0e6])
    agg = openmc.arithmetic.AggregateFilter(
        openmc.DistribcellFilter(1), [(0, 1)], 'sum')
    for filters in ([energy, agg], [agg, energy]):
        result = sorted(filters)
        assert len(result) == 2
        assert energy in result and agg in result
    assert not energy > agg
