"""Basic unit tests for openmc.deplete.IndependentOperator instantiation

"""

from pathlib import Path

import pytest

from openmc import Material
from openmc.deplete import (
    IndependentOperator, MicroXS, Chain, PredictorIntegrator, Results)

CHAIN_PATH = Path(__file__).parents[1] / "chain_simple.xml"
ONE_GROUP_XS = Path(__file__).parents[1] / "micro_xs_simple.csv"


def test_operator_init():
    """The test uses a temporary dummy chain. This file will be removed
    at the end of the test, and only contains a depletion_chain node."""
    volume = 1
    nuclides = {'U234': 8.922411359424315e+18,
                'U235': 9.98240191860822e+20,
                'U238': 2.2192386373095893e+22,
                'U236': 4.5724195495061115e+18,
                'O16': 4.639065406771322e+22,
                'O17': 1.7588724018066158e+19}
    flux = 1.0
    micro_xs = MicroXS.from_csv(ONE_GROUP_XS)
    chain = Chain.from_xml(CHAIN_PATH)
    IndependentOperator.from_nuclides(
        volume, nuclides, flux, micro_xs, chain, nuc_units='atom/cm3')

    fuel = Material(name="uo2")
    fuel.add_element("U", 1, percent_type="ao", enrichment=4.25)
    fuel.add_element("O", 2)
    fuel.set_density("g/cc", 10.4)
    fuel.depletable = True
    fuel.volume = 1
    materials = [fuel]
    fluxes = [1.0]
    micros = [micro_xs]
    IndependentOperator(materials, fluxes, micros, CHAIN_PATH)


def test_error_handling():
    micro_xs = MicroXS.from_csv(ONE_GROUP_XS)
    fuel = Material(name="oxygen")
    fuel.add_element("O", 2)
    fuel.set_density("g/cc", 1)
    fuel.depletable = True
    fuel.volume = 1
    materials = [fuel]
    fluxes = [1.0, 2.0]
    micros = [micro_xs]
    with pytest.raises(ValueError, match=r"The length of fluxes \(2\)"):
        IndependentOperator(materials, fluxes, micros, CHAIN_PATH)


def test_source_rate_units(run_in_tmpdir, capsys):
    fuel = Material()
    fuel.add_nuclide('U235', 1.0)
    fuel.add_nuclide('U238', 20.0)
    fuel.set_density('atom/b-cm', 0.02)
    fuel.depletable = True
    fuel.volume = 1.0
    micro_xs = MicroXS.from_csv(ONE_GROUP_XS)

    def make_operator(normalization_mode, prev_results=None):
        return IndependentOperator(
            [fuel], [1.0], [micro_xs], CHAIN_PATH,
            normalization_mode=normalization_mode, prev_results=prev_results)

    # Units are shown in the log and stored in the results file
    op = make_operator('fission-q')
    assert op.source_rate_units == 'W'
    PredictorIntegrator(op, [1.0], power=100.0).integrate()
    assert 'source=100.0 W' in capsys.readouterr().out
    results = Results('depletion_results.h5')
    assert results[0].source_rate_units == 'W'

    # Restarting with source rates in other units is refused
    op = make_operator('source-rate', prev_results=results)
    assert op.source_rate_units == 'neutron/s'
    with pytest.raises(ValueError, match=r'\[W\]'):
        PredictorIntegrator(op, [1.0], source_rates=1e10)
