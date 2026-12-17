"""DecayRate MGXS need delayed groups; a missing setting should give a
clear error rather than a TypeError deep in tally creation (#2818)."""

import openmc
import openmc.mgxs
import pytest


@pytest.fixture
def geometry():
    mat = openmc.Material()
    mat.add_nuclide('U235', 1.0)
    mat.set_density('g/cm3', 10.0)
    sphere = openmc.Sphere(r=10.0, boundary_type='vacuum')
    return openmc.Geometry([openmc.Cell(fill=mat, region=-sphere)])


def make_library(geometry, num_delayed_groups):
    lib = openmc.mgxs.Library(geometry)
    lib.energy_groups = openmc.mgxs.EnergyGroups([0.0, 0.625, 20.0e6])
    lib.domain_type = 'material'
    lib.mgxs_types = ['delayed-nu-fission', 'decay-rate']
    if num_delayed_groups:
        lib.num_delayed_groups = num_delayed_groups
    return lib


def test_library_decay_rate_without_delayed_groups(geometry):
    lib = make_library(geometry, 0)
    with pytest.raises(ValueError, match='num_delayed_groups'):
        lib.build_library()


def test_library_decay_rate_with_delayed_groups(geometry):
    lib = make_library(geometry, 6)
    lib.build_library()
    tallies = openmc.Tallies()
    lib.add_to_tallies(tallies)
    scores = {score for tally in tallies for score in tally.scores}
    assert 'decay-rate' in scores
    for tally in tallies:
        if 'decay-rate' in tally.scores:
            dg_filter = tally.find_filter(openmc.DelayedGroupFilter)
            assert list(dg_filter.bins) == [1, 2, 3, 4, 5, 6]


def test_decay_rate_without_delayed_groups(geometry):
    mat = next(iter(geometry.get_all_materials().values()))
    decay_rate = openmc.mgxs.DecayRate(
        domain=mat, domain_type='material',
        energy_groups=openmc.mgxs.EnergyGroups([0.0, 20.0e6]))
    with pytest.raises(ValueError, match='delayed groups'):
        decay_rate.tallies

    # Other delayed MGXS types sum over delayed groups when none are given
    beta = openmc.mgxs.Beta(
        domain=mat, domain_type='material',
        energy_groups=openmc.mgxs.EnergyGroups([0.0, 20.0e6]))
    assert len(beta.tallies) == 2
