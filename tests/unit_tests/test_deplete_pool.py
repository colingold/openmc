"""Unit tests for openmc.deplete.pool.deplete, the function that forms and
solves the Bateman equations for every material."""
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

import openmc.deplete
from openmc.deplete import pool
from openmc.deplete.cram import CRAM48

CHAIN_PATH = Path(__file__).parents[1] / 'chain_simple.xml'


@pytest.fixture(scope='module')
def chain():
    return openmc.deplete.Chain.from_xml(CHAIN_PATH)


@pytest.fixture
def rates(chain):
    names = [nuc.name for nuc in chain.nuclides]
    rr = openmc.deplete.ReactionRates(['1', '2'], names, chain.reactions)
    rr[:] = 0.0
    fis = rr.index_rx['fission']
    cap = rr.index_rx['(n,gamma)']
    rr[0, rr.index_nuc['U235'], fis] = 1e-5
    rr[0, rr.index_nuc['Xe135'], cap] = 1e-4
    rr[1, rr.index_nuc['U238'], cap] = 2e-6
    rr[1, rr.index_nuc['U235'], fis] = 3e-6
    return rr


@pytest.fixture
def n0(chain):
    n_nuc = len(chain.nuclides)
    return [np.linspace(1e10, 2e10, n_nuc), np.full(n_nuc, 5e9)]


@pytest.fixture(params=[False, True], ids=['serial', 'multiprocessing'])
def multiprocessing(request, monkeypatch):
    monkeypatch.setattr(pool, 'USE_MULTIPROCESSING', request.param)
    monkeypatch.setattr(pool, 'NUM_PROCESSES', 2)
    return request.param


def _reference(chain, rates, n0, dt):
    out = []
    for i, n in enumerate(n0):
        A = chain.form_matrix(rates[i], chain.fission_yields[0]).toarray()
        out.append(scipy.linalg.expm(A*dt) @ n)
    return out


def test_deplete_matches_matrix_exponential(chain, rates, n0, multiprocessing):
    dt = 3600.0
    result = pool.deplete(CRAM48, chain, n0, rates, dt)
    assert len(result) == 2
    for res, ref in zip(result, _reference(chain, rates, n0, dt)):
        np.testing.assert_allclose(res, ref, rtol=1e-10)


def test_deplete_zero_time_is_identity(chain, rates, n0, multiprocessing):
    result = pool.deplete(CRAM48, chain, n0, rates, 0.0)
    for res, n in zip(result, n0):
        np.testing.assert_allclose(res, n, rtol=1e-12)


def test_deplete_passes_substeps(chain, rates, n0, monkeypatch):
    monkeypatch.setattr(pool, 'USE_MULTIPROCESSING', False)
    seen = []

    def func(A, n, dt, substeps):
        seen.append((A.shape, dt, substeps))
        return n

    pool.deplete(func, chain, n0, rates, 10.0, substeps=4)
    n_nuc = len(chain.nuclides)
    assert seen == [((n_nuc, n_nuc), 10.0, 4)]*2


def test_deplete_custom_matrix_func(chain, rates, n0, monkeypatch):
    monkeypatch.setattr(pool, 'USE_MULTIPROCESSING', False)
    calls = []

    def matrix_func(chain_, rates_, fission_yields, scale):
        calls.append(scale)
        return scale * chain_.form_matrix(rates_, fission_yields)

    dt = 100.0
    result = pool.deplete(CRAM48, chain, n0, rates, dt, None, matrix_func,
                          None, None, 1, [2.0, 2.0])
    assert calls == [2.0, 2.0]
    # Doubling the matrix is the same as doubling the time step
    for res, ref in zip(result, _reference(chain, rates, n0, 2*dt)):
        np.testing.assert_allclose(res, ref, rtol=1e-10)


def test_deplete_fission_yield_mismatch(chain, rates, n0, monkeypatch):
    monkeypatch.setattr(chain, 'fission_yields', [chain.fission_yields[0]]*3)
    with pytest.raises(ValueError, match='fission yield'):
        pool.deplete(CRAM48, chain, n0, rates, 1.0)


def test_deplete_per_material_fission_yields(chain, rates, n0, monkeypatch):
    monkeypatch.setattr(pool, 'USE_MULTIPROCESSING', False)
    fy = chain.fission_yields[0]
    monkeypatch.setattr(chain, 'fission_yields', [fy, fy])
    dt = 60.0
    result = pool.deplete(CRAM48, chain, n0, rates, dt)
    for res, ref in zip(result, _reference(chain, rates, n0, dt)):
        np.testing.assert_allclose(res, ref, rtol=1e-10)


@pytest.mark.parametrize("n_items", [0, 1, 5])
def test_distribute_single_rank(n_items):
    items = list(range(n_items))
    assert pool._distribute(items) == items
