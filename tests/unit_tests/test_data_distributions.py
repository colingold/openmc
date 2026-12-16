"""HDF5 round-trip and equality tests for secondary angle/energy
distributions in openmc.data."""
import h5py
import numpy as np
import pytest

import openmc.data
from openmc.stats import Discrete, Mixture, Tabular


@pytest.fixture
def h5group(tmp_path):
    with h5py.File(tmp_path / 'dist.h5', 'w') as f:
        yield f.create_group('dist')


def _assert_univariate_equal(a, b):
    assert type(a) is type(b)
    if isinstance(a, Mixture):
        np.testing.assert_allclose(a.probability, b.probability)
        for da, db in zip(a.distribution, b.distribution):
            _assert_univariate_equal(da, db)
        return
    np.testing.assert_allclose(a.x, b.x)
    np.testing.assert_allclose(a.p, b.p)
    if isinstance(a, Tabular):
        assert a.interpolation == b.interpolation


def test_equality_mixin_compares_all_attributes():
    # Regression test: EqualityMixin used to return after comparing the first
    # non-array attribute, so objects differing in later attributes compared
    # equal.
    a = openmc.data.LevelInelastic(1.0e6, 0.9)
    assert a == openmc.data.LevelInelastic(1.0e6, 0.9)
    assert a != openmc.data.LevelInelastic(1.0e6, 0.5)
    assert a != openmc.data.LevelInelastic(2.0e6, 0.9)

    p = openmc.data.DiscretePhoton(0, 1.0e6, 10.0)
    assert p != openmc.data.DiscretePhoton(0, 2.0e6, 10.0)
    assert p != openmc.data.DiscretePhoton(0, 1.0e6, 11.0)

    t = openmc.data.Tabulated1D([0.0, 1.0], [1.0, 2.0])
    assert t == openmc.data.Tabulated1D([0.0, 1.0], [1.0, 2.0])
    assert t != openmc.data.Tabulated1D([0.0, 1.0], [1.0, 3.0])
    assert t != openmc.data.Tabulated1D([0.0, 2.0], [1.0, 2.0])
    assert t != 'not a function'


def test_level_inelastic(h5group):
    d = openmc.data.LevelInelastic(1.5e6, 0.85)
    with pytest.raises(TypeError):
        d.threshold = 'high'
    d.to_hdf5(h5group)
    assert h5group.attrs['type'] == b'level'
    new = openmc.data.EnergyDistribution.from_hdf5(h5group)
    assert isinstance(new, openmc.data.LevelInelastic)
    assert new.threshold == pytest.approx(1.5e6)
    assert new.mass_ratio == pytest.approx(0.85)
    assert new == d


@pytest.mark.parametrize("primary_flag", [0, 2])
def test_discrete_photon(h5group, primary_flag):
    d = openmc.data.DiscretePhoton(primary_flag, 2.2e6, 0.99)
    d.to_hdf5(h5group)
    new = openmc.data.EnergyDistribution.from_hdf5(h5group)
    assert isinstance(new, openmc.data.DiscretePhoton)
    assert new.primary_flag == primary_flag
    assert new.energy == pytest.approx(2.2e6)
    assert new.atomic_weight_ratio == pytest.approx(0.99)


def _continuous_energy_out():
    tab = Tabular([0.0, 1.0, 2.0], [0.5, 0.5, 0.0], 'histogram')
    tab.c = np.array([0.0, 0.5, 1.0])
    lin = Tabular([0.0, 3.0], [1/3, 1/3], 'linear-linear')
    lin.c = np.array([0.0, 1.0])
    disc = Discrete([0.5, 1.5], [0.5, 0.5])
    disc.c = np.array([0.5, 1.0])
    d2 = Discrete([0.25], [0.2])
    d2.c = np.array([0.2])
    cont = Tabular([1.0, 2.0], [0.8, 0.8], 'histogram')
    cont.c = np.array([0.2, 1.0])
    mix = Mixture([0.2, 0.8], [d2, cont])
    return [tab, lin, disc, mix]


def test_continuous_tabular(h5group):
    energy_out = _continuous_energy_out()
    energy = [1.0, 10.0, 100.0, 1000.0]
    d = openmc.data.ContinuousTabular([4], [2], energy, energy_out)
    d.to_hdf5(h5group)
    assert h5group.attrs['type'] == b'continuous'

    new = openmc.data.EnergyDistribution.from_hdf5(h5group)
    assert isinstance(new, openmc.data.ContinuousTabular)
    np.testing.assert_array_equal(new.breakpoints, [4])
    np.testing.assert_array_equal(new.interpolation, [2])
    np.testing.assert_allclose(new.energy, energy)
    assert len(new.energy_out) == len(energy_out)
    for a, b in zip(energy_out, new.energy_out):
        _assert_univariate_equal(a, b)


def test_continuous_tabular_validation():
    with pytest.raises(TypeError):
        openmc.data.ContinuousTabular([1], [2], [1.0], [1.0])
    with pytest.raises(TypeError):
        openmc.data.ContinuousTabular([1.5], [2], [1.0],
                                      _continuous_energy_out()[:1])


def test_nbody(h5group):
    d = openmc.data.NBodyPhaseSpace(2.0, 3, 11.9, -2.2e6)
    d.to_hdf5(h5group)
    new = openmc.data.AngleEnergy.from_hdf5(h5group)
    assert isinstance(new, openmc.data.NBodyPhaseSpace)
    assert new.total_mass == pytest.approx(2.0)
    assert new.n_particles == 3
    assert new.atomic_weight_ratio == pytest.approx(11.9)
    assert new.q_value == pytest.approx(-2.2e6)


def test_angle_distribution(h5group):
    mu = [Tabular([-1.0, 1.0], [0.5, 0.5], 'histogram'),
          Tabular([-1.0, 0.0, 1.0], [0.25, 0.5, 0.75], 'linear-linear')]
    for m in mu:
        m.c = np.linspace(0.0, 1.0, len(m.x))
    energy = [1.0e-5, 2.0e7]
    d = openmc.data.AngleDistribution(energy, mu)
    d.to_hdf5(h5group)
    new = openmc.data.AngleDistribution.from_hdf5(h5group)
    np.testing.assert_allclose(new.energy, energy)
    assert len(new.mu) == 2
    for a, b in zip(mu, new.mu):
        _assert_univariate_equal(a, b)


def test_uncorrelated(h5group):
    mu = Tabular([-1.0, 1.0], [0.5, 0.5], 'histogram')
    mu.c = np.array([0.0, 1.0])
    angle = openmc.data.AngleDistribution([1.0, 2.0e7], [mu, mu])
    energy = openmc.data.LevelInelastic(1.0e6, 0.9)
    d = openmc.data.UncorrelatedAngleEnergy(angle, energy)
    d.to_hdf5(h5group)
    new = openmc.data.AngleEnergy.from_hdf5(h5group)
    assert isinstance(new, openmc.data.UncorrelatedAngleEnergy)
    assert new.energy == energy
    np.testing.assert_allclose(new.angle.energy, [1.0, 2.0e7])

    # Energy-only distribution (no angle group written)
    d = openmc.data.UncorrelatedAngleEnergy(energy=energy)
    del h5group.file['dist']
    g = h5group.file.create_group('dist')
    d.to_hdf5(g)
    assert 'angle' not in g
    new = openmc.data.AngleEnergy.from_hdf5(g)
    assert new.angle is None


def test_correlated(h5group):
    energy = [1.0e6, 2.0e7]
    eout = []
    mu = []
    for _ in energy:
        e = Tabular([0.0, 1.0e6, 2.0e6], [5e-7, 5e-7, 0.0], 'histogram')
        e.c = np.array([0.0, 0.5, 1.0])
        eout.append(e)
        mus = []
        for _ in e.x:
            m = Tabular([-1.0, 1.0], [0.5, 0.5], 'histogram')
            m.c = np.array([0.0, 1.0])
            mus.append(m)
        mu.append(mus)
    d = openmc.data.CorrelatedAngleEnergy([2], [2], energy, eout, mu)
    d.to_hdf5(h5group)
    assert h5group.attrs['type'] == b'correlated'
    new = openmc.data.AngleEnergy.from_hdf5(h5group)
    assert isinstance(new, openmc.data.CorrelatedAngleEnergy)
    np.testing.assert_allclose(new.energy, energy)
    for a, b in zip(eout, new.energy_out):
        _assert_univariate_equal(a, b)
    for mus_a, mus_b in zip(mu, new.mu):
        assert len(mus_a) == len(mus_b)
        for a, b in zip(mus_a, mus_b):
            _assert_univariate_equal(a, b)


@pytest.mark.parametrize("cls,args", [
    (openmc.data.ArbitraryTabulated, ([1.0], [])),
    (openmc.data.GeneralEvaporation, (None, None, 0.0)),
])
def test_unsupported_hdf5(h5group, cls, args):
    with pytest.raises(NotImplementedError):
        cls(*args).to_hdf5(h5group)


def test_unknown_energy_distribution_type(h5group):
    h5group.attrs['type'] = np.bytes_('bogus')
    with pytest.raises(ValueError):
        openmc.data.EnergyDistribution.from_hdf5(h5group)
