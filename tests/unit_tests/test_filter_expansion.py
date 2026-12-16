"""Unit tests for functional expansion filters (openmc/filter_expansion.py)."""
import h5py
import numpy as np
import pytest

import openmc


def _roundtrip_xml(f):
    elem = f.to_xml_element()
    return openmc.Filter.from_xml_element(elem)


@pytest.mark.parametrize("order", [0, 1, 5])
def test_legendre_bins(order):
    f = openmc.LegendreFilter(order)
    assert f.order == order
    assert f.bins == [f'P{i}' for i in range(order + 1)]
    assert f.num_bins == order + 1


def test_order_validation():
    with pytest.raises(ValueError):
        openmc.LegendreFilter(-1)
    with pytest.raises(TypeError):
        openmc.LegendreFilter(1.5)


def test_legendre_order_update_changes_bins():
    f = openmc.LegendreFilter(1)
    f.order = 3
    assert f.num_bins == 4


@pytest.mark.parametrize("order", [0, 1, 3])
def test_spherical_harmonics_bins(order):
    f = openmc.SphericalHarmonicsFilter(order)
    assert f.num_bins == (order + 1)**2
    assert f.bins[0] == 'Y0,0'
    assert f.bins[-1] == f'Y{order},{order}'
    assert f.cosine == 'particle'
    with pytest.raises(ValueError):
        f.cosine = 'bogus'


@pytest.mark.parametrize("order", [0, 1, 2, 4])
def test_zernike_bins(order):
    f = openmc.ZernikeFilter(order)
    # Number of Zernike polynomials up to order n is (n+1)(n+2)/2
    assert f.num_bins == (order + 1)*(order + 2)//2
    # ANSI ordering: j = (n(n+2) + m)/2 must match the bin position
    for j, b in enumerate(f.bins):
        n, m = map(int, b[1:].split(','))
        assert (n*(n + 2) + m)//2 == j


@pytest.mark.parametrize("order", [0, 1, 2, 3, 6])
def test_zernike_radial_bins(order):
    f = openmc.ZernikeRadialFilter(order)
    assert f.bins == [f'Z{n},0' for n in range(0, order + 1, 2)]
    assert f.num_bins == order//2 + 1


def test_spatial_legendre_validation():
    f = openmc.SpatialLegendreFilter(2, 'z', -1.0, 1.0)
    assert f.bins == ['P0', 'P1', 'P2']
    with pytest.raises(ValueError):
        f.axis = 'w'
    with pytest.raises(TypeError):
        f.minimum = 'a'
    with pytest.raises(TypeError):
        f.maximum = None


def test_zernike_validation():
    f = openmc.ZernikeFilter(2, x=1.0, y=-2.0, r=3.0)
    assert (f.x, f.y, f.r) == (1.0, -2.0, 3.0)
    with pytest.raises(TypeError):
        f.r = '1'
    r = repr(f)
    assert 'Order' in r and 'X' in r and 'R' in r


@pytest.mark.parametrize("make", [
    lambda: openmc.LegendreFilter(3),
    lambda: openmc.SpatialLegendreFilter(4, 'y', -2.5, 7.0),
    lambda: openmc.ZernikeFilter(3, x=1.0, y=2.0, r=4.5),
    lambda: openmc.ZernikeRadialFilter(4, x=-1.0, y=0.5, r=2.0),
])
def test_xml_roundtrip(make):
    f = make()
    new_f = _roundtrip_xml(f)
    assert type(new_f) is type(f)
    assert new_f.id == f.id
    assert new_f == f
    assert new_f.bins == f.bins


def test_spherical_harmonics_xml_roundtrip():
    f = openmc.SphericalHarmonicsFilter(2)
    f.cosine = 'scatter'
    elem = f.to_xml_element()
    assert elem.get('cosine') == 'scatter'
    assert elem.get('type') == 'sphericalharmonics'
    new_f = _roundtrip_xml(f)
    assert new_f.cosine == 'scatter'
    assert new_f == f


def test_equality_and_hash():
    a = openmc.ZernikeFilter(2, r=2.0)
    b = openmc.ZernikeFilter(2, r=2.0)
    c = openmc.ZernikeFilter(2, r=3.0)
    assert a == b and hash(a) == hash(b)
    assert a != c
    # Different filter types with the same order are not equal
    assert openmc.ZernikeFilter(2) != openmc.ZernikeRadialFilter(2)
    s1 = openmc.SphericalHarmonicsFilter(1)
    s2 = openmc.SphericalHarmonicsFilter(1)
    s2.cosine = 'scatter'
    assert s1 != s2


def test_merge_legendre():
    a = openmc.LegendreFilter(1)
    b = openmc.LegendreFilter(3)
    assert a.can_merge(b)
    m = a.merge(b)
    assert isinstance(m, openmc.LegendreFilter)
    assert m.order == 3
    assert m.id not in (a.id, b.id)
    # Originals are untouched
    assert a.order == 1
    assert not a.can_merge(openmc.SphericalHarmonicsFilter(1))
    with pytest.raises(ValueError):
        a.merge(openmc.SphericalHarmonicsFilter(1))


def test_merge_spatial_legendre():
    a = openmc.SpatialLegendreFilter(2, 'x', 0.0, 1.0)
    b = openmc.SpatialLegendreFilter(4, 'x', 0.0, 1.0)
    m = a.merge(b)
    assert isinstance(m, openmc.SpatialLegendreFilter)
    assert (m.order, m.axis, m.minimum, m.maximum) == (4, 'x', 0.0, 1.0)
    assert m.bins == b.bins

    # Filters over different axes or ranges describe different expansions
    c = openmc.SpatialLegendreFilter(4, 'y', 0.0, 1.0)
    d = openmc.SpatialLegendreFilter(4, 'x', 0.0, 2.0)
    for other in (c, d):
        assert not a.can_merge(other)
        with pytest.raises(ValueError):
            a.merge(other)


def test_merge_zernike_keeps_geometry():
    a = openmc.ZernikeFilter(2, x=1.0, y=2.0, r=3.0)
    b = openmc.ZernikeFilter(4, x=1.0, y=2.0, r=3.0)
    m = a.merge(b)
    assert (m.order, m.x, m.y, m.r) == (4, 1.0, 2.0, 3.0)
    assert m == b
    assert not a.can_merge(openmc.ZernikeFilter(4, x=0.0, y=2.0, r=3.0))

    zr = openmc.ZernikeRadialFilter(2, r=5.0)
    m = zr.merge(openmc.ZernikeRadialFilter(6, r=5.0))
    assert isinstance(m, openmc.ZernikeRadialFilter)
    assert m.r == 5.0 and m.num_bins == 4


def test_merge_spherical_harmonics_keeps_cosine():
    a = openmc.SphericalHarmonicsFilter(1)
    b = openmc.SphericalHarmonicsFilter(3)
    a.cosine = b.cosine = 'scatter'
    m = a.merge(b)
    assert m.order == 3 and m.cosine == 'scatter'
    c = openmc.SphericalHarmonicsFilter(3)
    assert not a.can_merge(c)


def _write_filter_group(path, fid, **datasets):
    with h5py.File(path, 'w') as h:
        g = h.create_group(f'tallies/filters/filter {fid}')
        for k, v in datasets.items():
            g.create_dataset(k, data=v)


def test_from_hdf5(run_in_tmpdir):
    _write_filter_group('leg.h5', 17, type=b'legendre', order=3)
    _write_filter_group('sleg.h5', 18, type=b'spatiallegendre', order=2,
                        axis=b'z', min=-1.0, max=2.0)
    _write_filter_group('sph.h5', 19, type=b'sphericalharmonics', order=2,
                        cosine=b'scatter')
    _write_filter_group('zern.h5', 20, type=b'zernike', order=2,
                        x=0.5, y=-0.5, r=1.5)
    _write_filter_group('zrad.h5', 21, type=b'zernikeradial', order=4,
                        x=0.0, y=0.0, r=2.0)

    def load(path, fid):
        with h5py.File(path, 'r') as h:
            return openmc.Filter.from_hdf5(h[f'tallies/filters/filter {fid}'])

    f = load('leg.h5', 17)
    assert isinstance(f, openmc.LegendreFilter)
    assert f.id == 17 and f.order == 3

    f = load('sleg.h5', 18)
    assert isinstance(f, openmc.SpatialLegendreFilter)
    assert (f.axis, f.minimum, f.maximum) == ('z', -1.0, 2.0)

    f = load('sph.h5', 19)
    assert f.cosine == 'scatter' and f.num_bins == 9

    f = load('zern.h5', 20)
    assert (f.x, f.y, f.r) == (0.5, -0.5, 1.5)

    f = load('zrad.h5', 21)
    assert isinstance(f, openmc.ZernikeRadialFilter)
    assert f.num_bins == 3

    # Requesting the wrong subclass raises an error
    with h5py.File('leg.h5', 'r') as h:
        with pytest.raises(ValueError):
            openmc.ZernikeFilter.from_hdf5(h['tallies/filters/filter 17'])
