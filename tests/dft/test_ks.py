#!/usr/bin/env python

import pytest
import numpy
from pyscf import gto, dft
from mpi4pyscf import dft as mpi_dft

@pytest.fixture
def get_mol(scope='module'):
    mol = gto.M(atom='''
O 0 0     0
H 0 -.757 .587
H 0  .757 .587''',
                basis='cc-pvdz')
    return mol


def test_veff(get_mol):
    mol = get_mol
    nao = mol.nao
    numpy.random.seed(1)
    dm = numpy.random.random((2,nao,nao))
    dm = dm + dm.transpose(0,2,1)
    dm *= .01
    dm += mol.UKS(xc='blyp').get_init_guess()

    mf = mpi_dft.RKS(mol)
    mf.xc = 'b3lyp'
    vxc = mf.get_veff(mol, dm)
    mf0 = mol.RKS(xc='b3lyp')
    vxc0 = mf0.get_veff(mol, dm)
    assert abs(vxc0-vxc).max() < 1e-9

    mol1 = mol.copy()
    mol1.spin = 2
    mf = mpi_dft.UKS(mol1)
    mf.xc = 'b3lyp'
    vxc = mf.get_veff(mol1, dm)
    mf0 = mol1.UKS(xc='b3lyp')
    vxc0 = mf0.get_veff(mol1, dm)
    assert abs(vxc0-vxc).max() < 1e-9

def test_veff_branch_consistency():
    # All ranks must take the same full vs incremental J/K branch. Set on
    # rank 0 only: direct_scf=False, or _eri (e.g. from scf.addons.convert_to_*).
    # nao=92 gives several J/K jobs, so ranks taking different branches
    # would give a wrong Veff.
    mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
                basis='aug-cc-pvtz')
    eri = mol.intor('int2e', aosym='s8')
    for mpi_cls, cls in [(mpi_dft.RKS, dft.RKS), (mpi_dft.UKS, dft.UKS)]:
        dm1 = cls(mol).get_init_guess()
        ddm = numpy.random.default_rng(2).random(dm1.shape) * 1e-3
        dm2 = dm1 + ddm + ddm.swapaxes(-1, -2)
        for xc in ('pbe', 'b3lyp'):  # J-only and J/K incremental branches
            v2_ref = cls(mol, xc=xc).get_veff(mol, dm2)
            for direct_scf, _eri in [(False, None), (True, eri)]:
                mf = mpi_cls(mol)
                mf.xc = xc
                mf.direct_scf = direct_scf
                mf._eri = _eri
                v1 = mf.get_veff(mol, dm1)
                v2 = mf.get_veff(mol, dm2, dm_last=dm1, vhf_last=v1)
                assert abs(v2 - v2_ref).max() < 1e-7

def test_veff_user_omega(get_mol):
    # KohnShamDFT.omega is stored in mf._numint; workers must use the
    # user-set value for their share of the grid and of K_LR.
    mol = get_mol
    for mpi_cls, cls in [(mpi_dft.RKS, dft.RKS), (mpi_dft.UKS, dft.UKS)]:
        dm = cls(mol).get_init_guess()
        mf = mpi_cls(mol)
        mf.xc = 'camb3lyp'
        mf.omega = .25
        vxc = mf.get_veff(mol, dm)
        mf0 = cls(mol, xc='camb3lyp')
        mf0.omega = .25
        vxc0 = mf0.get_veff(mol, dm)
        assert abs(vxc - vxc0).max() < 1e-9


def test_mpi_uks(get_mol):
    mol = get_mol
    mf = mpi_dft.UKS(mol)
    # Use the same B3LYP/VWN5 definition in MPI and serial PySCF.
    mf.xc = 'b3lyp5'
    mf.direct_scf_tol = 1e-9
    mf.kernel()
    eref = mol.UKS(xc='b3lyp5').run().e_tot
    assert abs(mf.e_tot - eref) < 1e-9


def test_veff_rejection_leaves_pool_usable(get_mol):
    mol = get_mol
    for mpi_cls, cls in [(mpi_dft.RKS, dft.RKS), (mpi_dft.UKS, dft.UKS)]:
        dm = cls(mol).get_init_guess()
        mf = mpi_cls(mol, xc='wb97m_v')
        with pytest.raises(NotImplementedError, match='NLC functional'):
            mf.get_veff(dm=dm)
        mf.xc = 'camb3lyp'
        mf.omega = -.2
        with pytest.raises(NotImplementedError, match='short-range Coulomb'):
            mf.get_veff(dm=dm)
        mf.omega = .25
        with pytest.raises(NotImplementedError, match='complex density matrix'):
            mf.get_veff(dm=dm.astype(complex))
        vxc = mf.get_veff(dm=dm)
        mf0 = cls(mol, xc=mf.xc)
        mf0.omega = mf.omega
        vxc0 = mf0.get_veff(dm=dm)
        assert abs(vxc - vxc0).max() < 1e-9

