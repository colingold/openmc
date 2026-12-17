import openmc
import pytest


@pytest.mark.parametrize('score', ['fission-q-prompt', 'fission-q-recoverable'])
def test_unsupported_mg_score(run_in_tmpdir, score):
    groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
    xsdata = openmc.XSdata('mat', groups)
    xsdata.order = 0
    xsdata.set_total([1.0])
    xsdata.set_absorption([1.0])
    xsdata.set_scatter_matrix([[[0.0]]])
    library = openmc.MGXSLibrary(groups)
    library.add_xsdata(xsdata)
    library.export_to_hdf5('mgxs.h5')

    mat = openmc.Material()
    mat.set_density('macro', 1.0)
    mat.add_macroscopic('mat')
    sphere = openmc.Sphere(r=1.0, boundary_type='vacuum')
    model = openmc.Model(geometry=openmc.Geometry(
        [openmc.Cell(fill=mat, region=-sphere)]))
    model.materials = openmc.Materials([mat])
    model.materials.cross_sections = 'mgxs.h5'
    model.settings.energy_mode = 'multi-group'
    model.settings.run_mode = 'fixed source'
    model.settings.batches = 1
    model.settings.particles = 1
    tally = openmc.Tally()
    tally.scores = [score]
    model.tallies = [tally]
    with pytest.raises(RuntimeError, match='multi-group mode'):
        model.run()
