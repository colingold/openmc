"""Check that the shared secondary bank does not reuse random number streams
after a statepoint restart or after openmc.lib.reset()."""

import numpy as np
import openmc
import openmc.lib
import pytest


@pytest.fixture
def shared_bank_model(run_in_tmpdir):
    # One-group multigroup library written on the fly so that no external
    # nuclear data is needed
    groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
    xsdata = openmc.XSdata("mat", groups)
    xsdata.order = 0
    xsdata.set_total([0.5])
    xsdata.set_absorption([0.1])
    xsdata.set_scatter_matrix(np.array([[[0.4]]]))
    mg_library = openmc.MGXSLibrary(groups)
    mg_library.add_xsdata(xsdata)
    mg_library.export_to_hdf5("mgxs.h5")

    mat = openmc.Material()
    mat.set_density("macro", 1.0)
    mat.add_macroscopic("mat")
    materials = openmc.Materials([mat])
    materials.cross_sections = "mgxs.h5"

    boundary = openmc.Sphere(r=10.0, boundary_type="vacuum")
    geometry = openmc.Geometry([openmc.Cell(fill=mat, region=-boundary)])

    settings = openmc.Settings(run_mode="fixed source", batches=2,
                               particles=100)
    settings.energy_mode = "multi-group"
    settings.seed = 1
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box((-5., -5., -5.), (5., 5., 5.)))
    settings.shared_secondary_bank = True
    settings.statepoint = {"batches": [1, 2]}

    tally = openmc.Tally()
    tally.scores = ["flux"]
    return openmc.Model(geometry=geometry, materials=materials,
                        settings=settings, tallies=[tally])


def _flux_sum(path):
    with openmc.StatePoint(path, autolink=False) as sp:
        return sp.get_tally(scores=["flux"]).sum.item()


def test_restart_matches_uninterrupted(shared_bank_model):
    sp_final = shared_bank_model.run(output=False)
    first = _flux_sum("statepoint.1.h5")
    uninterrupted = _flux_sum(sp_final) - first

    sp_restart = shared_bank_model.run(output=False,
                                       restart_file="statepoint.1.h5")
    restarted = _flux_sum(sp_restart) - first

    # Batch 2 after a restart must not replay batch 1 and must reproduce the
    # uninterrupted batch 2
    assert restarted != pytest.approx(first)
    assert restarted == pytest.approx(uninterrupted)


def test_reset_does_not_reuse_streams(shared_bank_model):
    shared_bank_model.settings.batches = 1
    shared_bank_model.settings.statepoint = {"batches": [1]}
    shared_bank_model.export_to_model_xml()
    tally_id = shared_bank_model.tallies[0].id

    with openmc.lib.run_in_memory(output=False):
        openmc.lib.run(output=False)
        flux1 = openmc.lib.tallies[tally_id].mean.sum()
        openmc.lib.reset()
        openmc.lib.run(output=False)
        flux2 = openmc.lib.tallies[tally_id].mean.sum()

    assert flux1 != pytest.approx(flux2)
