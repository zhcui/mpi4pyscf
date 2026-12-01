#!/usr/bin/env python

import pytest
import numpy
from pyscf import gto, scf
from mpi4pyscf import scf as mpi_scf

@pytest.fixture
def get_mol(scope='module'):
    mol = gto.M(atom='H 0 -.5 0; H 0 .5 4; H -1.1 0.2 0.2; H 0.6 0.5 0.4',
                basis='cc-pvdz')
    return mol


def test_jk(get_mol):
    mol = get_mol
    nao = mol.nao
    numpy.random.seed(1)
    dm = numpy.random.random((2,nao,nao))
    mf = mpi_scf.RHF(mol)

    vj, vk = mf.get_jk(mol, dm, hermi=0)
    vj0, vk0 = scf.hf.get_jk(mol, dm, hermi=0)
    assert abs(vj0-vj).max() < 1e-9
    assert abs(vk0-vk).max() < 1e-9
    vj = mf.get_j(mol, dm, hermi=0)
    vk = mf.get_k(mol, dm, hermi=0)
    assert abs(vj0-vj).max() < 1e-9
    assert abs(vk0-vk).max() < 1e-9

    dm = dm + dm.transpose(0,2,1)
    vj, vk = mpi_scf.hf.get_jk(mol, dm, hermi=1)
    vj0, vk0 = scf.hf.get_jk(mol, dm)
    assert abs(vj0-vj).max() < 1e-9
    assert abs(vk0-vk).max() < 1e-9
    vj = mpi_scf.hf.get_j(mol, dm, hermi=1)
    vk = mpi_scf.hf.get_k(mol, dm, hermi=1)
    assert abs(vj0-vj).max() < 1e-9
    assert abs(vk0-vk).max() < 1e-9

def test_mpi_uhf(get_mol):
    mol = get_mol
    mf = mpi_scf.UHF(mol)
    # Converge well below the 1e-9 assertion; direct_scf_tol=1e-9 screening
    # alone shifts this energy by ~2e-9.
    mf.conv_tol = 1e-12
    mf.kernel()
    assert abs(mf.e_tot - -1.8562369268171945) < 1e-9

def test_init_guess_atom(get_mol):
    # The 'atom' guess has zero inter-atomic blocks (for UHF, only without the
    # default spin-symmetry breaking). dm_cond must be rebuilt for every J/K
    # call, or those quartets stay screened out for the whole SCF.
    mol = get_mol
    for mpi_cls, cls in [(mpi_scf.RHF, scf.RHF), (mpi_scf.UHF, scf.UHF)]:
        mf = mpi_cls(mol)
        mf0 = cls(mol)
        mf.init_guess = mf0.init_guess = 'atom'
        if cls is scf.UHF:
            mf.init_guess_breaksym = mf0.init_guess_breaksym = False
        mf.kernel()
        eref = mf0.kernel()
        assert abs(mf.e_tot - eref) < 1e-8


@pytest.mark.parametrize('dtype', ['int64', numpy.dtype('double').newbyteorder('S')])
def test_jk_dm_dtype(dtype):
    # MPI and _VHFOpt.set_dm require native float64 for the same dm on all ranks.
    # nao=92 gives several basis groups.
    mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
                basis='aug-cc-pvtz')
    dm = numpy.random.default_rng(1).integers(-2, 3, (mol.nao, mol.nao))
    dm = dm + dm.T
    vj, vk = mpi_scf.RHF(mol).get_jk(mol, dm.astype(dtype))
    vj0, vk0 = scf.hf.get_jk(mol, dm.astype(float))
    assert abs(vj - vj0).max() < 1e-9
    assert abs(vk - vk0).max() < 1e-9


def test_jk_rejection_leaves_pool_usable(get_mol):
    mol = get_mol
    dm = mol.RHF().get_init_guess()
    mf = mpi_scf.RHF(mol)
    for get_matrix in (mf.get_j, mf.get_k, mf.get_jk):
        with pytest.raises(NotImplementedError, match='short-range Coulomb'):
            get_matrix(mol, dm, omega=-.2)
        with pytest.raises(NotImplementedError, match='complex density matrix'):
            get_matrix(mol, dm.astype(complex))
    vj, vk = mf.get_jk(mol, dm)
    vj0, vk0 = scf.hf.get_jk(mol, dm)
    assert abs(vj - vj0).max() < 1e-9
    assert abs(vk - vk0).max() < 1e-9
