"""Unit tests for openmc.model.borated_water and deprecated prism helpers."""
import pytest

import openmc
import openmc.model


def _mass_fraction(mat, element):
    nucs = [n for n in mat.get_nuclides()
            if openmc.data.zam(n)[0] == openmc.data.ATOMIC_NUMBER[element]]
    return sum(mat.get_mass_density(n) for n in nucs) / mat.get_mass_density()


@pytest.mark.parametrize("ppm", [0.0, 500.0, 2000.0])
def test_borated_water_composition(ppm):
    w = openmc.model.borated_water(ppm, 300.0, 15.5)
    assert _mass_fraction(w, 'B') == pytest.approx(ppm*1e-6, rel=1e-6, abs=1e-12)
    # H:O atom ratio is always 2:1
    dens = w.get_nuclide_atom_densities()
    n_h = sum(v for k, v in dens.items() if k.startswith('H'))
    n_o = sum(v for k, v in dens.items() if k.startswith('O'))
    assert n_h / n_o == pytest.approx(2.0)
    # Solution density is the water density divided by the water fraction
    rho = openmc.data.water_density(300.0, 15.5)
    assert w.get_mass_density() == pytest.approx(rho / (1 - ppm*1e-6))
    assert w.temperature == 300.0
    assert 'c_H_in_H2O' in [sab[0] for sab in w._sab]


@pytest.mark.parametrize("temp,unit", [
    (300.0, 'K'), (26.85, 'C'), (80.33, 'F')])
def test_borated_water_temperature_units(temp, unit):
    w = openmc.model.borated_water(0.0, temp, temp_unit=unit)
    assert w.temperature == pytest.approx(300.0, abs=1e-6)
    assert w.get_mass_density() == pytest.approx(
        openmc.data.water_density(300.0), rel=1e-6)


def test_borated_water_pressure_units():
    w_mpa = openmc.model.borated_water(0.0, 500.0, 15.5)
    w_psi = openmc.model.borated_water(0.0, 500.0, 15.5/0.006895,
                                       press_unit='psi')
    assert w_psi.get_mass_density() == pytest.approx(
        w_mpa.get_mass_density(), rel=1e-9)


def test_borated_water_explicit_density_and_kwargs():
    w = openmc.model.borated_water(1000.0, density=0.7, name='coolant',
                                   material_id=4321)
    assert w.name == 'coolant'
    assert w.id == 4321
    assert w.get_mass_density() == pytest.approx(0.7 / (1 - 1e-3))


def test_borated_water_invalid_units():
    with pytest.raises(ValueError):
        openmc.model.borated_water(0.0, 300.0, temp_unit='R')
    with pytest.raises(ValueError):
        openmc.model.borated_water(0.0, 300.0, press_unit='bar')


def test_deprecated_prisms():
    with pytest.warns(FutureWarning):
        r = openmc.model.rectangular_prism(2.0, 4.0)
    assert isinstance(r, openmc.Region)
    assert (0.9, 1.9, 0.0) in r
    assert (1.1, 0.0, 0.0) not in r

    with pytest.warns(FutureWarning):
        h = openmc.model.hexagonal_prism(edge_length=1.0)
    assert (0.0, 0.0, 0.0) in h
    assert (0.0, 1.5, 0.0) not in h

    with pytest.warns(FutureWarning):
        h2 = openmc.model.get_hexagonal_prism(edge_length=1.0)
    assert (0.0, 0.9, 0.0) in h2
