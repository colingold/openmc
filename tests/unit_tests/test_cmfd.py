"""Unit tests for input handling in openmc.cmfd that don't require running a
simulation."""
import warnings

import numpy as np
import pytest

from openmc.cmfd import CMFDMesh, CMFDRun, _CMFD_NOACCEL


def _regular_mesh(**kwargs):
    m = CMFDMesh()
    m.lower_left = kwargs.pop('lower_left', [-10.0, -10.0, -5.0])
    m.dimension = kwargs.pop('dimension', [2, 4, 1])
    for k, v in kwargs.items():
        setattr(m, k, v)
    return m


def test_mesh_defaults():
    m = CMFDMesh()
    assert m.mesh_type == 'regular'
    for attr in ('lower_left', 'upper_right', 'dimension', 'width', 'energy',
                 'albedo', 'map', 'grid'):
        assert getattr(m, attr) is None
    # repr of a mesh with nothing set used to raise TypeError
    assert 'Lower left' in repr(m)
    m.mesh_type = 'rectilinear'
    assert 'X-grid' in repr(m)
    with pytest.warns(RuntimeWarning):
        m.lower_left = np.array([0.0, 1.0])
    m.mesh_type = 'regular'
    assert 'Lower left  = 0.0, 1.0' in repr(m)


@pytest.mark.parametrize("attr,value,exc", [
    ('lower_left', [0.0], ValueError),
    ('lower_left', [0.0, 0.0, 0.0, 0.0], ValueError),
    ('lower_left', ['a', 'b'], TypeError),
    ('dimension', [2, 0], ValueError),
    ('dimension', [2.0, 2.0], TypeError),
    ('width', [1.0, -1.0], ValueError),
    ('energy', [-1.0, 1.0], ValueError),
    ('albedo', [1.0]*5, ValueError),
    ('albedo', [1.0]*5 + [1.5], ValueError),
    ('map', [0, 1, 2], ValueError),
    ('mesh_type', 'unstructured', ValueError),
    ('grid', [[0.0, 1.0], [0.0, 1.0]], ValueError),
    ('grid', [[0.0, 1.0], [0.0, 1.0], [0.0]], ValueError),
])
def test_mesh_validation(attr, value, exc):
    m = CMFDMesh()
    with pytest.raises(exc):
        setattr(m, attr, value)


def test_mesh_type_warnings():
    m = CMFDMesh()
    with pytest.warns(RuntimeWarning):
        m.grid = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    m.mesh_type = 'rectilinear'
    with pytest.warns(RuntimeWarning):
        m.lower_left = [0.0, 0.0, 0.0]
    with pytest.warns(RuntimeWarning):
        m.width = [1.0, 1.0, 1.0]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        m.grid = [[0.0, 1.0], [0.0, 1.0], [0.0, 2.0, 3.0]]
    assert all(isinstance(g, np.ndarray) for g in m.grid)


def test_run_defaults():
    r = CMFDRun()
    assert r.tally_begin == 1 and r.solver_begin == 1
    assert r.mesh is None
    assert r.window_type == 'none'
    assert r.adjoint_type == 'physical'
    assert r.gauss_seidel_tolerance == [1.e-10, 1.e-5]
    assert not any(r.display.values())


@pytest.mark.parametrize("attr,value,exc", [
    ('tally_begin', 0, ValueError),
    ('solver_begin', 1.0, TypeError),
    ('ref_d', ['a'], TypeError),
    ('display', {'bogus': True}, ValueError),
    ('display', {'balance': 1}, TypeError),
    ('downscatter', 1, TypeError),
    ('feedback', 'yes', TypeError),
    ('cmfd_ktol', '1e-8', TypeError),
    ('norm', None, TypeError),
    ('adjoint_type', 'other', ValueError),
    ('window_type', 'sliding', ValueError),
    ('window_size', 0, ValueError),
    ('power_monitor', 0, TypeError),
    ('run_adjoint', 0, TypeError),
    ('w_shift', 'big', TypeError),
    ('stol', None, TypeError),
    ('spectral', None, TypeError),
    ('reset', [1.5], TypeError),
    ('write_matrices', 'no', TypeError),
    ('gauss_seidel_tolerance', [1e-10], ValueError),
    ('use_all_threads', 1, TypeError),
    ('mesh', 'mesh', TypeError),
])
def test_run_validation(attr, value, exc):
    r = CMFDRun()
    with pytest.raises(exc):
        setattr(r, attr, value)


def test_run_display_updates_keys():
    r = CMFDRun()
    r.display = {'balance': True, 'entropy': True}
    assert r.display == {'balance': True, 'dominance': False,
                         'entropy': True, 'source': False}


def test_run_ref_d_converted_to_array():
    r = CMFDRun()
    r.ref_d = [1.4, 0.4]
    assert isinstance(r.ref_d, np.ndarray)
    np.testing.assert_allclose(r.ref_d, [1.4, 0.4])


def test_window_size_warning():
    r = CMFDRun()
    with pytest.warns(RuntimeWarning):
        r.window_size = 5
    r.window_type = 'rolling'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        r.window_size = 5
    assert r.window_size == 5


def test_run_mesh_width_from_upper_right():
    m = _regular_mesh(upper_right=[10.0, 10.0, 5.0])
    r = CMFDRun()
    r.mesh = m
    np.testing.assert_allclose(r.mesh.width, [10.0, 5.0, 10.0])


def test_run_mesh_upper_right_from_width():
    m = _regular_mesh(width=[1.0, 2.0, 3.0])
    r = CMFDRun()
    r.mesh = m
    np.testing.assert_allclose(r.mesh.upper_right, [-8.0, -2.0, -2.0])


@pytest.mark.parametrize("kwargs", [
    # Neither width nor upper right
    {},
    # Both width and upper right
    {'width': [1.0, 1.0, 1.0], 'upper_right': [1.0, 1.0, 1.0]},
    # Upper right not greater than lower left
    {'upper_right': [10.0, -10.0, 5.0]},
    # Mismatched lengths
    {'upper_right': [10.0, 10.0]},
    {'width': [1.0, 1.0]},
])
def test_run_mesh_invalid_regular(kwargs):
    m = _regular_mesh(**kwargs)
    with pytest.raises(ValueError):
        CMFDRun().mesh = m


def test_run_mesh_missing_required():
    m = CMFDMesh()
    m.lower_left = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match='dimension'):
        CMFDRun().mesh = m
    m = CMFDMesh()
    m.dimension = [1, 1, 1]
    with pytest.raises(ValueError, match='lower left'):
        CMFDRun().mesh = m


def test_run_mesh_rectilinear():
    m = CMFDMesh()
    m.mesh_type = 'rectilinear'
    m.grid = [[0.0, 1.0, 3.0], [0.0, 2.0], [0.0, 1.0, 2.0, 4.0]]
    r = CMFDRun()
    r.mesh = m
    assert list(r.mesh.dimension) == [2, 1, 3]

    m = CMFDMesh()
    m.mesh_type = 'rectilinear'
    with pytest.raises(ValueError, match='grid'):
        CMFDRun().mesh = m


def test_check_convergence():
    r = CMFDRun()
    r.cmfd_ktol = 1e-5
    r.stol = 1e-3
    s = np.array([1.0, 2.0, 0.0])
    conv, serr = r._check_convergence(s, s.copy(), 1.0, 1.0, 1, 1)
    assert conv and serr == 0.0

    # Source error is the RMS relative difference over positive entries
    s_o = np.array([0.9, 2.0, 5.0])
    conv, serr = r._check_convergence(s, s_o, 1.0, 1.0, 1, 1)
    assert not conv
    assert serr == pytest.approx(np.sqrt(0.1**2/3))

    # Eigenvalue error alone prevents convergence
    conv, _ = r._check_convergence(s, s.copy(), 1.0, 1.1, 1, 1)
    assert not conv


def test_set_coremap():
    r = CMFDRun()
    r._indices = np.array([2, 2, 1, 1], dtype=np.int32)
    # User map is given with x varying fastest
    r._coremap = np.array([1, 0, 1, 1])
    r._set_coremap()
    assert r._mat_dim == 3
    assert r._coremap.shape == (2, 2, 1)
    assert r._coremap[0, 0, 0] == 0
    assert r._coremap[1, 0, 0] == _CMFD_NOACCEL
    assert r._coremap[0, 1, 0] == 1
    assert r._coremap[1, 1, 0] == 2
