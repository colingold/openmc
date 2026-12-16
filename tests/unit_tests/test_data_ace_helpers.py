"""Unit tests for helper functions in openmc.data.ace that don't need ACE
data."""
import pytest

from openmc.data.ace import get_libraries_from_xsdir, get_metadata


@pytest.mark.parametrize("zaid,scheme,expected", [
    (92235, 'nndc', ('U235', 'U', 92, 235, 0)),
    (1001, 'nndc', ('H1', 'H', 1, 1, 0)),
    (6000, 'nndc', ('C0', 'C', 6, 0, 0)),
    (95342, 'nndc', ('Am242_m1', 'Am', 95, 242, 1)),
    (73480, 'nndc', ('Ta180_m1', 'Ta', 73, 180, 1)),
    # MCNP: Am242 is the one exception where 95242 is metastable
    (95242, 'mcnp', ('Am242_m1', 'Am', 95, 242, 1)),
    (95642, 'mcnp', ('Am242', 'Am', 95, 242, 0)),
    (92635, 'mcnp', ('U235_m1', 'U', 92, 235, 1)),
    # Newer SZA format: 1000000*S + ZA
    (1095242, 'mcnp', ('Am242', 'Am', 95, 242, 0)),
    (1092235, 'mcnp', ('U235_m1', 'U', 92, 235, 1)),
    (1052127, 'mcnp', ('Te127_m1', 'Te', 52, 127, 1)),
])
def test_get_metadata(zaid, scheme, expected):
    assert get_metadata(zaid, scheme) == expected


def test_get_metadata_invalid():
    with pytest.raises(TypeError):
        get_metadata('92235')
    with pytest.raises(ValueError):
        get_metadata(92235, 'endf')


def test_libraries_from_xsdir(tmp_path):
    (tmp_path / 'data').mkdir()
    xsdir = tmp_path / 'xsdir'
    xsdir.write_text(
        "datapath=/ignored\n"
        "atomic weight ratios\n"
        "  1001 0.999167\n"
        "Directory\n"
        "1001.80c 0.999167 data/h1.ace 0 1 1 100 0 0 2.5301E-08\n"
        "92235.80c 233.0248 data/u235.ace 0 1 1 200 0 0 2.5301E-08\n"
        "92238.80c 236.0058 data/u238.ace 0 1 1 300 0 0 +\n"
        "    2.5301E-08\n"
        "1002.80c 1.996800 data/h1.ace 0 1 200 100 0 0 2.5301E-08\n"
        "\n"
    )
    libs = get_libraries_from_xsdir(xsdir)
    data = (tmp_path / 'data').resolve()
    # Duplicates are removed and order is preserved
    assert libs == [data / 'h1.ace', data / 'u235.ace', data / 'u238.ace']


def test_libraries_from_xsdir_missing_directory(tmp_path):
    xsdir = tmp_path / 'xsdir'
    xsdir.write_text("atomic weight ratios\n 1001 0.999167\n")
    with pytest.raises(RuntimeError, match='directory'):
        get_libraries_from_xsdir(xsdir)
