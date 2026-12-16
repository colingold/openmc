"""Surface IDs too large to tell apart from region operators must be refused."""

import openmc
import pytest


@pytest.fixture
def mg_library(run_in_tmpdir):
    groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
    xsdata = openmc.XSdata('mat', groups)
    xsdata.order = 0
    xsdata.set_total([1.0])
    xsdata.set_absorption([1.0])
    xsdata.set_scatter_matrix([[[0.0]]])
    library = openmc.MGXSLibrary(groups)
    library.add_xsdata(xsdata)
    library.export_to_hdf5('mgxs.h5')
    return 'mgxs.h5'


def half_sphere_model(plane_id, cross_sections):
    mat = openmc.Material()
    mat.set_density('macro', 1.0)
    mat.add_macroscopic('mat')
    materials = openmc.Materials([mat])
    materials.cross_sections = cross_sections

    sphere = openmc.Sphere(r=10.0, boundary_type='vacuum')
    plane = openmc.XPlane(surface_id=plane_id)
    geometry = openmc.Geometry([
        openmc.Cell(fill=mat, region=-sphere & +plane),
        openmc.Cell(region=-sphere & -plane),
    ])

    settings = openmc.Settings()
    settings.energy_mode = 'multi-group'
    settings.run_mode = 'fixed source'
    settings.batches = 1
    settings.particles = 10
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point((1.0, 0.0, 0.0)))
    return openmc.Model(geometry, materials, settings)


def test_largest_valid_surface_id(mg_library):
    # OP_UNION is INT32_MAX - 4; one below it is still a surface
    model = half_sphere_model(2147483642, mg_library)
    model.run()


@pytest.mark.parametrize('plane_id', [
    2147483643,  # OP_UNION
    2147483645,  # OP_COMPLEMENT
    2147483647,  # OP_LEFT_PAREN
])
def test_too_large_surface_id(mg_library, plane_id):
    model = half_sphere_model(plane_id, mg_library)
    with pytest.raises(RuntimeError, match='invalid surface reference'):
        model.run()


@pytest.mark.parametrize('token', ['99999999999', '-99999999999', '-', '+'])
def test_unparsable_region_token(mg_library, token):
    # A surface ID that does not fit in an int, or a lone sign, used to
    # abort OpenMC with an uncaught std::stoi exception
    model = half_sphere_model(3, mg_library)
    cell = list(model.geometry.root_universe.cells.values())[1]
    cell.region = None
    model.export_to_model_xml()
    with open('model.xml') as f:
        xml = f.read()
    xml = xml.replace(f'<cell id="{cell.id}"',
                      f'<cell region="{token}" id="{cell.id}"', 1)
    with open('model.xml', 'w') as f:
        f.write(xml)
    with pytest.raises(RuntimeError, match='invalid surface reference'):
        openmc.run()
