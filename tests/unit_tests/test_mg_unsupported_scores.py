"""Scores without multigroup data must be rejected in multigroup mode instead
of silently tallying zero."""

import openmc
import pytest


@pytest.fixture
def mg_model(run_in_tmpdir):
    groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
    xsdata = openmc.XSdata('mat', groups)
    xsdata.order = 0
    xsdata.set_total([1.0])
    xsdata.set_absorption([0.5])
    xsdata.set_scatter_matrix([[[0.5]]])
    lib = openmc.MGXSLibrary(groups)
    lib.add_xsdata(xsdata)
    lib.export_to_hdf5('mgxs.h5')

    mat = openmc.Material()
    mat.set_density('macro', 1.0)
    mat.add_macroscopic('mat')

    model = openmc.Model()
    model.materials = openmc.Materials([mat])
    model.materials.cross_sections = 'mgxs.h5'
    sphere = openmc.Sphere(r=10.0, boundary_type='vacuum')
    model.geometry = openmc.Geometry([openmc.Cell(fill=mat, region=-sphere)])
    model.settings.energy_mode = 'multi-group'
    model.settings.run_mode = 'fixed source'
    model.settings.batches = 2
    model.settings.particles = 10
    model.settings.source = openmc.IndependentSource(
        space=openmc.stats.Point())
    return model


@pytest.mark.parametrize('score', [
    'fission-q-prompt',
    'fission-q-recoverable',
])
def test_unsupported_mg_score(mg_model, score):
    tally = openmc.Tally()
    tally.scores = ['flux', score]
    mg_model.tallies = [tally]
    with pytest.raises(RuntimeError, match='not supported in multi-group'):
        mg_model.run()


@pytest.mark.parametrize('score', ['heating', 'heating-local'])
def test_heating_mg_score(mg_model, score):
    tally = openmc.Tally()
    tally.scores = [score]
    mg_model.tallies = [tally]
    with pytest.raises(RuntimeError, match='multi-group mode'):
        mg_model.run()


def test_supported_mg_scores(mg_model):
    tally = openmc.Tally()
    tally.scores = ['flux', 'total', 'absorption', 'scatter', 'events']
    mg_model.tallies = [tally]
    mg_model.run(apply_tally_results=True)
    assert (tally.mean > 0.0).all()
