"""Incoming crossings of curved mesh faces must be filed under the face that
was actually crossed (openmc-dev/openmc#4278)."""

import math

import numpy as np
import openmc
import pytest


R = 0.4572


@pytest.fixture
def model(run_in_tmpdir):
    # One-group library so the test needs no external nuclear data; the only
    # cell is void, so particles stream in straight lines
    groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
    xsdata = openmc.XSdata("dummy", groups)
    xsdata.order = 0
    xsdata.set_total([1.0])
    xsdata.set_absorption([1.0])
    xsdata.set_scatter_matrix(np.array([[[0.0]]]))
    library = openmc.MGXSLibrary(groups)
    library.add_xsdata(xsdata)
    library.export_to_hdf5("mgxs.h5")
    # An (unused) material is needed for the library to be written out
    mat = openmc.Material()
    mat.set_density("macro", 1.0)
    mat.add_macroscopic("dummy")
    materials = openmc.Materials([mat])
    materials.cross_sections = "mgxs.h5"

    box = openmc.model.RectangularParallelepiped(
        -3, 3, -3, 3, -3, 3, boundary_type="vacuum")
    geometry = openmc.Geometry([openmc.Cell(region=-box)])

    mesh = openmc.CylindricalMesh(
        r_grid=[0.0, R / 2, R], phi_grid=[0.0, 2 * math.pi],
        z_grid=[-1.0, 1.0])
    tally = openmc.Tally()
    tally.filters = [openmc.MeshSurfaceFilter(mesh)]
    tally.scores = ["current"]

    settings = openmc.Settings(run_mode="fixed source", batches=1,
                               particles=1)
    settings.energy_mode = "multi-group"

    return openmc.Model(geometry, materials, settings,
                        openmc.Tallies([tally]))


# Particles move along +x in the z = 0 plane, so only r faces are crossed.
# Expected r-face bins per element:
# [r-min out, r-min in, r-max out, r-max in] for element 1, then element 2
@pytest.mark.parametrize("start, expected", [
    # enters from outside, misses the inner shell
    ((-2.0, 0.35, 0.0), [0, 0, 0, 0, 0, 0, 1, 1]),
    # enters from outside, crosses the inner shell
    ((-2.0, 0.10, 0.0), [0, 0, 1, 1, 1, 1, 1, 1]),
    # starts in element 2, crosses the inner shell
    ((-0.35, 0.05, 0.0), [0, 0, 1, 1, 1, 1, 1, 0]),
    # starts in element 2, misses the inner shell
    ((-0.30, 0.25, 0.0), [0, 0, 0, 0, 0, 0, 1, 0]),
])
def test_cylindrical_r_face_crossings(model, start, expected):
    model.settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(start),
        angle=openmc.stats.Monodirectional((1.0, 0.0, 0.0)),
    )
    tally = model.tallies[0]
    with openmc.StatePoint(model.run(output=False)) as sp:
        # 12 surface bins per element; the first four are the r faces
        mean = sp.tallies[tally.id].mean.reshape(2, 12)[:, :4].ravel()
    np.testing.assert_array_equal(mean.astype(int), expected)
