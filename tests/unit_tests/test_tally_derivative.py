"""Unit tests for openmc.TallyDerivative."""
import lxml.etree as ET
import pytest

import openmc


def test_attributes_and_validation():
    d = openmc.TallyDerivative(variable='density', material=3)
    assert d.variable == 'density'
    assert d.material == 3
    assert d.nuclide is None
    with pytest.raises(ValueError):
        d.variable = 'pressure'
    with pytest.raises(TypeError):
        d.variable = 1
    with pytest.raises(TypeError):
        d.material = 'fuel'
    with pytest.raises(TypeError):
        d.nuclide = 235


def test_auto_ids():
    d1 = openmc.TallyDerivative()
    d2 = openmc.TallyDerivative()
    assert d1.id != d2.id


@pytest.mark.parametrize("variable,nuclide", [
    ('density', None),
    ('temperature', None),
    ('nuclide_density', 'Xe135'),
])
def test_xml_roundtrip(variable, nuclide):
    d = openmc.TallyDerivative(variable=variable, material=7, nuclide=nuclide)
    elem = d.to_xml_element()
    assert elem.tag == 'derivative'
    assert elem.get('variable') == variable
    assert elem.get('material') == '7'
    assert elem.get('nuclide') == nuclide

    # Round trip through a string to exercise the real XML path
    elem = ET.fromstring(ET.tostring(elem))
    new_d = openmc.TallyDerivative.from_xml_element(elem)
    assert new_d.id == d.id
    assert new_d.variable == variable
    assert new_d.material == 7
    assert new_d.nuclide == nuclide


def test_nuclide_only_written_for_nuclide_density():
    d = openmc.TallyDerivative(variable='density', material=1, nuclide='U235')
    assert d.to_xml_element().get('nuclide') is None
    assert 'Nuclide' not in repr(d)
    d.variable = 'nuclide_density'
    assert d.to_xml_element().get('nuclide') == 'U235'
    assert 'U235' in repr(d)


def test_tally_derivative_in_tallies_xml(run_in_tmpdir):
    deriv = openmc.TallyDerivative(variable='temperature', material=2)
    t1 = openmc.Tally()
    t1.scores = ['flux']
    t1.derivative = deriv
    t2 = openmc.Tally()
    t2.scores = ['total']
    t2.derivative = deriv
    tallies = openmc.Tallies([t1, t2])
    tallies.export_to_xml()

    root = ET.parse('tallies.xml').getroot()
    # The shared derivative is written exactly once
    assert len(root.findall('derivative')) == 1

    new_tallies = openmc.Tallies.from_xml('tallies.xml')
    d1 = new_tallies[0].derivative
    d2 = new_tallies[1].derivative
    assert d1.variable == 'temperature' and d1.material == 2
    assert d1.id == d2.id == deriv.id
