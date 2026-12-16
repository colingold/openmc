"""Unit tests for openmc.Trigger that don't require running a simulation."""
import lxml.etree as ET
import pytest

import openmc


def test_attributes_and_validation():
    t = openmc.Trigger('rel_err', 0.05)
    assert t.trigger_type == 'rel_err'
    assert t.threshold == 0.05
    assert t.ignore_zeros is False
    assert t.scores == []
    with pytest.raises(ValueError):
        t.trigger_type = 'max'
    with pytest.raises(TypeError):
        t.threshold = '0.1'
    with pytest.raises(TypeError):
        t.ignore_zeros = 1


def test_scores_deduplicated():
    t = openmc.Trigger('std_dev', 1.0)
    t.scores = ['flux', 'total', 'flux']
    assert t.scores == ['flux', 'total']


def test_scores_bare_string_rejected():
    # A bare string used to be split into single-character scores
    t = openmc.Trigger('std_dev', 1.0)
    with pytest.raises(TypeError):
        t.scores = 'flux'
    with pytest.raises(TypeError):
        t.scores = [1, 2]


def test_equality():
    a = openmc.Trigger('variance', 1e-3)
    b = openmc.Trigger('variance', 1e-3)
    assert a == b
    b.scores = ['flux']
    assert a != b
    assert a != openmc.Trigger('variance', 1e-2)
    assert a != openmc.Trigger('variance', 1e-3, ignore_zeros=True)


@pytest.mark.parametrize("ignore_zeros", [True, False])
@pytest.mark.parametrize("scores", [[], ['flux'], ['flux', 'absorption']])
def test_xml_roundtrip(ignore_zeros, scores):
    t = openmc.Trigger('rel_err', 0.025, ignore_zeros=ignore_zeros)
    t.scores = scores
    elem = t.to_xml_element()
    assert elem.tag == 'trigger'
    assert (elem.get('ignore_zeros') == 'true') == ignore_zeros
    assert elem.get('scores') == (' '.join(scores) if scores else None)

    elem = ET.fromstring(ET.tostring(elem))
    new = openmc.Trigger.from_xml_element(elem)
    assert new == t
    assert new.ignore_zeros is ignore_zeros
    assert new.scores == scores


def test_tally_triggers_in_xml(run_in_tmpdir):
    t = openmc.Tally()
    t.scores = ['flux']
    trig = openmc.Trigger('std_dev', 0.5)
    trig.scores = ['flux']
    t.triggers = [trig]
    openmc.Tallies([t]).export_to_xml()
    new = openmc.Tallies.from_xml('tallies.xml')[0]
    assert len(new.triggers) == 1
    assert new.triggers[0] == trig
