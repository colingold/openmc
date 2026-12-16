import h5py
import numpy as np
import pytest

import openmc


@pytest.fixture
def statepoint_like(tmp_path):
    """Write a minimal file with the statepoint layout of two tallies."""
    path = tmp_path / 'statepoint.h5'
    with h5py.File(path, 'w') as f:
        f.attrs['tallies_present'] = 1
        f['runtime/simulation'] = 1.0
        tallies = f.create_group('tallies')
        tallies.attrs['n_tallies'] = 2
        tallies.attrs['ids'] = [7, 8]

        mesh = tallies.create_group('meshes/mesh 3')
        mesh['type'] = b'regular'
        mesh['dimension'] = [2, 1, 1]
        mesh['lower_left'] = [0., 0., 0.]
        mesh['upper_right'] = [2., 1., 1.]

        filt = tallies.create_group('filters/filter 4')
        filt['type'] = b'mesh'
        filt['bins'] = 3
        filt['n_bins'] = 2

        filt = tallies.create_group('filters/filter 5')
        filt['type'] = b'energy'
        filt['bins'] = [0., 1., 20.e6]
        filt['n_bins'] = 2

        deriv = tallies.create_group('derivatives/derivative 6')
        deriv['independent variable'] = b'nuclide_density'
        deriv['material'] = 1
        deriv['nuclide'] = b'U235'

        # Tally with two filters, two nuclides and two scores
        t = tallies.create_group('tally 7')
        t.attrs['multiply_density'] = 0
        t['name'] = b'my tally'
        t['estimator'] = b'tracklength'
        t['n_realizations'] = 10
        t['n_filters'] = 2
        t['filters'] = [4, 5]
        t['nuclides'] = [b'U235', b'total']
        t['score_bins'] = [b'flux', b'fission']
        t['derivative'] = 6
        results = np.zeros((4, 4, 2))
        results[..., 0] = np.arange(16).reshape(4, 4)
        results[..., 1] = np.arange(16).reshape(4, 4)**2
        t['results'] = results

        # Tally without filters
        t = tallies.create_group('tally 8')
        t['estimator'] = b'collision'
        t['n_realizations'] = 5
        t['n_filters'] = 0
        t['nuclides'] = [b'total']
        t['score_bins'] = [b'total']
        t['results'] = np.ones((1, 1, 2))

    return path


def test_tally_from_hdf5(statepoint_like):
    with h5py.File(statepoint_like, 'r') as f:
        tally = openmc.Tally.from_hdf5(f['tallies/tally 7'])

    assert tally.id == 7
    assert tally.name == 'my tally'
    assert tally.estimator == 'tracklength'
    assert not tally.multiply_density
    assert tally.nuclides == ['U235', 'total']
    assert tally.scores == ['flux', 'fission']

    mesh_filter, energy_filter = tally.filters
    assert isinstance(mesh_filter, openmc.MeshFilter)
    assert mesh_filter.id == 4
    assert mesh_filter.mesh.id == 3
    assert tuple(mesh_filter.mesh.dimension) == (2, 1, 1)
    assert isinstance(energy_filter, openmc.EnergyFilter)
    np.testing.assert_allclose(energy_filter.values, [0., 1., 20.e6])

    assert tally.derivative.id == 6
    assert tally.derivative.variable == 'nuclide_density'
    assert tally.derivative.material == 1
    assert tally.derivative.nuclide == 'U235'

    # Results are read lazily from the file after it was closed
    assert tally.num_realizations == 10
    assert tally.sum.shape == (4, 2, 2)
    np.testing.assert_allclose(tally.sum.ravel(), np.arange(16))
    np.testing.assert_allclose(tally.mean.ravel(), np.arange(16) / 10)


def test_tally_from_hdf5_given_meshes_and_derivatives(statepoint_like):
    mesh = openmc.RegularMesh(mesh_id=3)
    mesh.dimension = (2, 1, 1)
    mesh.lower_left = (0., 0., 0.)
    mesh.upper_right = (2., 1., 1.)
    deriv = openmc.TallyDerivative(6, 'density', 1)
    with h5py.File(statepoint_like, 'r') as f:
        tally = openmc.Tally.from_hdf5(
            f['tallies/tally 7'], meshes={3: mesh}, derivatives={6: deriv})
    assert tally.filters[0].mesh is mesh
    assert tally.derivative is deriv


def test_tally_from_hdf5_no_filters(statepoint_like):
    with h5py.File(statepoint_like, 'r') as f:
        tally = openmc.Tally.from_hdf5(f['tallies/tally 8'])
    assert tally.id == 8
    assert tally.name == ''
    assert tally.filters == []
    assert tally.derivative is None
    assert tally.mean.shape == (1, 1, 1)
    np.testing.assert_allclose(tally.mean, 0.2)


def test_tally_from_hdf5_internal(statepoint_like):
    with h5py.File(statepoint_like, 'r+') as f:
        f['tallies/tally 8'].attrs['internal'] = 1
    with h5py.File(statepoint_like, 'r') as f:
        with pytest.raises(ValueError, match='internal'):
            openmc.Tally.from_hdf5(f['tallies/tally 8'])


def test_tally_derivative_from_hdf5(statepoint_like):
    with h5py.File(statepoint_like, 'r') as f:
        deriv = openmc.TallyDerivative.from_hdf5(
            f['tallies/derivatives/derivative 6'])
    assert deriv.id == 6
    assert deriv.variable == 'nuclide_density'
    assert deriv.material == 1
    assert deriv.nuclide == 'U235'


def test_tally_from_hdf5_matches_statepoint(run_in_tmpdir):
    """Tally.from_hdf5 agrees with StatePoint.tallies for a real run."""
    # One-group multigroup library so that no nuclear data is needed
    groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
    xs = openmc.XSdata('mat', groups)
    xs.order = 0
    xs.set_total([1.0])
    xs.set_absorption([0.5])
    xs.set_scatter_matrix([[[0.5]]])
    mg_library = openmc.MGXSLibrary(groups)
    mg_library.add_xsdata(xs)
    mg_library.export_to_hdf5('mgxs.h5')

    mat = openmc.Material()
    mat.set_density('macro', 1.0)
    mat.add_macroscopic('mat')
    materials = openmc.Materials([mat])
    materials.cross_sections = 'mgxs.h5'

    box = openmc.model.RectangularParallelepiped(
        -1., 1., -1., 1., -1., 1., boundary_type='vacuum')
    cell = openmc.Cell(fill=mat, region=-box)
    model = openmc.Model(geometry=openmc.Geometry([cell]), materials=materials)
    model.settings.energy_mode = 'multi-group'
    model.settings.run_mode = 'fixed source'
    model.settings.particles = 100
    model.settings.batches = 3
    model.settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(), energy=openmc.stats.Discrete([1.0e6], [1.0]))

    mesh = openmc.RegularMesh()
    mesh.lower_left = (-1., -1., -1.)
    mesh.upper_right = (1., 1., 1.)
    mesh.dimension = (2, 2, 1)
    tally = openmc.Tally(name='mesh tally')
    tally.filters = [openmc.MeshFilter(mesh)]
    tally.scores = ['flux', 'absorption']
    model.tallies = [tally]

    sp_path = model.run()

    with openmc.StatePoint(sp_path) as sp:
        expected = sp.tallies[tally.id]
        group = sp._f[f'tallies/tally {tally.id}']
        result = openmc.Tally.from_hdf5(group)
        expected_mean = expected.mean.copy()

    assert result.id == expected.id
    assert result.name == 'mesh tally'
    assert result.scores == expected.scores
    assert result.filters[0].mesh.id == mesh.id
    np.testing.assert_allclose(result.mean, expected_mean)
