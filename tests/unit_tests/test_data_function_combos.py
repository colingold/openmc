"""Unit tests for composite function classes in openmc.data.function and
numerical helpers in openmc.stats.univariate."""
import h5py
import numpy as np
import pytest

import openmc.data
from openmc.data import (Combination, Polynomial, Regions1D, Sum,
                         Tabulated1D)
from openmc.data.function import sum_functions
from openmc.stats.univariate import exprel2, log1prel


def test_combination():
    f = Combination([np.sin, np.cos, np.exp], [np.add, np.multiply])
    x = np.linspace(0.0, 2.0, 5)
    # Operations are applied left to right without precedence
    np.testing.assert_allclose(f(x), (np.sin(x) + np.cos(x))*np.exp(x))

    with pytest.raises(ValueError):
        Combination([np.sin, np.cos], [np.add, np.add])
    with pytest.raises(TypeError):
        Combination([np.sin, 1.0], [np.add])
    with pytest.raises(TypeError):
        Combination([np.sin, np.cos], [lambda a, b: a + b])


def test_regions1d():
    low = Polynomial([1.0])
    high = Polynomial([0.0, 1.0])
    f = Regions1D([low, high], [2.0])
    assert f(1.0) == 1.0
    # A breakpoint belongs to the lower region
    assert f(2.0) == 1.0
    assert f(3.0) == 3.0
    np.testing.assert_allclose(f(np.array([0.5, 2.0, 2.5, 10.0])),
                               [1.0, 1.0, 2.5, 10.0])

    three = Regions1D([low, high, Polynomial([-1.0])], [1.0, 5.0])
    np.testing.assert_allclose(three(np.array([0.0, 3.0, 6.0])),
                               [1.0, 3.0, -1.0])

    with pytest.raises(TypeError):
        Regions1D([low, high], ['a'])


def test_sum_call_and_hdf5(tmp_path):
    t = Tabulated1D([0.0, 1.0, 2.0], [1.0, 2.0, 0.0])
    p = Polynomial([0.5, 0.25])
    s = Sum([t, p])
    x = np.array([0.0, 0.5, 1.5, 2.0])
    np.testing.assert_allclose(s(x), t(x) + p(x))

    with h5py.File(tmp_path / 'sum.h5', 'w') as f:
        s.to_hdf5(f, 'xs')
    with h5py.File(tmp_path / 'sum.h5', 'r') as f:
        assert f['xs'].attrs['type'] == b'Sum'
        new = openmc.data.Function1D.from_hdf5(f['xs'])
    assert isinstance(new, Sum)
    np.testing.assert_allclose(new(x), s(x))


def test_sum_functions_tabulated_and_polynomial():
    t1 = Tabulated1D([0.0, 2.0], [0.0, 2.0])
    t2 = Tabulated1D([0.0, 1.0, 2.0], [1, 3, 1])
    p = Polynomial([1.0, 1.0])
    total = sum_functions([t1, t2, p])
    assert isinstance(total, Tabulated1D)
    # Union of the tabulated grids
    np.testing.assert_array_equal(total.x, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(total.y, [2.0, 6.0, 6.0])


def test_sum_functions_polynomials_only():
    total = sum_functions([Polynomial([1.0, 2.0]), Polynomial([0.0, 1.0, 3.0])])
    assert isinstance(total, Polynomial)
    np.testing.assert_allclose(total.coef, [1.0, 3.0, 3.0])


def test_tabulated_partial_interpolation_args():
    # interpolation without breakpoints used to be silently replaced with
    # linear-linear
    t = Tabulated1D([1.0, 10.0], [1.0, 10.0], interpolation=[5])
    np.testing.assert_array_equal(t.breakpoints, [2])
    np.testing.assert_array_equal(t.interpolation, [5])
    # log-log interpolation of y = x is exact
    assert t(np.sqrt(10.0)) == pytest.approx(np.sqrt(10.0))
    with pytest.raises(ValueError):
        Tabulated1D([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], interpolation=[2, 5])

    # breakpoints without interpolation default to linear-linear
    t = Tabulated1D([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], breakpoints=[2, 3])
    np.testing.assert_array_equal(t.interpolation, [2, 2])


def test_sum_functions_rejects_nonlinear_tables():
    t = Tabulated1D([1.0, 10.0], [1.0, 10.0], [2], [5])
    with pytest.raises(ValueError):
        sum_functions([t, Polynomial([1.0])])


@pytest.mark.parametrize("x", [-5.0, -0.5, 0.1, 3.0, 20.0])
def test_exprel2(x):
    expected = 2*(np.expm1(x) - x)/x**2
    assert exprel2(x) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("x", [-1e-6, -1e-12, 1e-15, 1e-9, 1e-6])
def test_exprel2_small(x):
    # Taylor series 1 + x/3 + x^2/12 is exact to double precision here, while
    # the naive formula loses all precision
    assert exprel2(x) == pytest.approx(1 + x/3 + x**2/12, rel=1e-14)


def test_exprel2_at_zero():
    assert exprel2(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("x", [-0.5, -1e-8, 1e-10, 1e-4, 2.0, 100.0])
def test_log1prel(x):
    assert log1prel(x) == pytest.approx(np.log1p(x)/x, rel=1e-12)


def test_log1prel_at_zero():
    with np.errstate(divide='ignore', invalid='ignore'):
        assert log1prel(0.0) == 1.0
        np.testing.assert_allclose(log1prel(np.array([0.0, 1.0])),
                                   [1.0, np.log(2.0)])
