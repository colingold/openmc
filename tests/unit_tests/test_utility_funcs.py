from pathlib import Path

import h5py
import pytest

import openmc
from openmc.utility_funcs import (
    change_directory, h5py_file_or_group, input_path, set_xml_input_path)


def test_input_path_empty_not_resolved():
    """An empty filename represents "no file" (e.g., an in-memory mesh or
    DAGMC universe read back from a summary/statepoint that was never
    written with a source file, see UnstructuredMesh.from_hdf5 and
    DAGMCUniverse.from_hdf5) and should stay empty rather than being
    resolved to the current working directory."""
    with openmc.config.patch('resolve_paths', True):
        assert input_path('') == Path()


def test_input_path_nonempty_resolved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with openmc.config.patch('resolve_paths', True):
        assert input_path('foo.h5') == (tmp_path / 'foo.h5').resolve()


def test_input_path_relative_to_xml_dir(tmp_path, monkeypatch):
    xml_dir = tmp_path / 'inputs'
    xml_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    with openmc.config.patch('resolve_paths', True):
        with set_xml_input_path(xml_dir / 'model.xml'):
            # Relative paths are resolved against the XML file's directory
            assert input_path('mesh.h5') == (xml_dir / 'mesh.h5').resolve()
            # Absolute paths are left alone
            abs_path = (tmp_path / 'other.h5').resolve()
            assert input_path(abs_path) == abs_path
        # Context is restored on exit
        assert input_path('mesh.h5') == (tmp_path / 'mesh.h5').resolve()


def test_input_path_not_resolved_when_disabled():
    with openmc.config.patch('resolve_paths', False):
        assert input_path('a/b.h5') == Path('a/b.h5')


def test_change_directory(tmp_path):
    orig = Path.cwd()
    target = tmp_path / 'new' / 'nested'
    with change_directory(target):
        # Missing directories are created
        assert Path.cwd() == target.resolve()
    assert Path.cwd() == orig

    with change_directory(tmpdir=True):
        tmp = Path.cwd()
        assert tmp != orig
    assert Path.cwd() == orig
    # The temporary directory is removed afterwards
    assert not tmp.exists()

    # The original directory is restored even if an exception is raised
    try:
        with change_directory(target):
            raise RuntimeError
    except RuntimeError:
        pass
    assert Path.cwd() == orig


def test_change_directory_requires_argument():
    with pytest.raises(ValueError):
        with change_directory():
            pass


def test_h5py_file_or_group(tmp_path):
    path = tmp_path / 'test.h5'
    with h5py_file_or_group(path, 'w') as f:
        assert isinstance(f, h5py.File)
        f.create_group('a')['x'] = 1
    # File is closed after the context
    assert not f
    with h5py.File(path, 'r') as fh:
        group = fh['a']
        with h5py_file_or_group(group) as g:
            assert g is group
        # An existing group is not closed
        assert group['x'][()] == 1
