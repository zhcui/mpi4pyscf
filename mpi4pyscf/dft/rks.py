#!/usr/bin/env python

import platform
import time
import numpy
from pyscf import lib
from pyscf.dft import rks
from pyscf import __config__
NELEC_ERROR_TOL = getattr(__config__, 'dft_rks_prune_error_tol', 0.02)

from mpi4pyscf.lib import logger
from mpi4pyscf.scf import hf as mpi_hf
from mpi4pyscf.tools import mpi

comm = mpi.comm
rank = mpi.rank


def get_veff(mf, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
    if dm is None:
        dm = mf.make_rdm1()
    hybrid_coeffs = _veff_hybrid_coeffs(mf, dm, dm_last, vhf_last)
    return _get_veff(mf, dm, dm_last, vhf_last, hermi, hybrid_coeffs)


def _veff_hybrid_coeffs(mf, dm, dm_last, vhf_last):
    # Validate before dispatch so unsupported inputs do not abort the workers.
    if mf.do_nlc():
        raise NotImplementedError('NLC functional')
    ni = mf._numint
    hybrid = ni.libxc.is_hybrid_xc(mf.xc)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    mpi_hf._check_jk_inputs(dm, omega if hybrid else None)
    if mf.direct_scf and getattr(vhf_last, 'vk' if hybrid else 'vj', None) is not None:
        mpi_hf._check_jk_inputs(dm_last, None)
    return hybrid, omega, alpha, hyb


@mpi.parallel_call(skip_args=[1, 2, 3])
def _get_veff(mf, dm, dm_last, vhf_last, hermi, hybrid_coeffs):
    t0 = (logger.process_clock(), logger.perf_counter())
    mf.unpack_(comm.bcast(mf.pack()))
    mol = mf.mol
    ni = mf._numint
    hybrid, omega, alpha, hyb = hybrid_coeffs

    # Broadcast the large input arrays here.
    if any(comm.allgather(dm is mpi.Message.SkippedArg)):
        dm = mpi.bcast_tagged_array(dm)

    if any(comm.allgather(dm_last is mpi.Message.SkippedArg)):
        dm_last = mpi.bcast_tagged_array(dm_last)

    if any(comm.allgather(vhf_last is mpi.Message.SkippedArg)):
        vhf_last = mpi.bcast_tagged_array(vhf_last)

    ground_state = (isinstance(dm, numpy.ndarray) and dm.ndim == 2)

    if mf.grids.coords is None:
        _setup_grids_(mf, dm)
        t0 = logger.timer(mf, 'setting up grids', *t0)

    if hermi == 2:  # because rho = 0
        n, exc, vxc = 0, 0, 0
    else:
        n, exc, vxc = ni.nr_rks(mol, mf.grids, mf.xc, dm)
        n = comm.allreduce(n)
        exc = comm.allreduce(exc)
        vxc = mpi.reduce(vxc)
        logger.debug(mf, 'nelec by numeric integration = %s', n)
        t0 = logger.timer(mf, 'vxc', *t0)

    # Every rank must take the same full/incremental J/K branch, so the
    # condition uses only rank-consistent state: direct_scf (in pack())
    # and the broadcast vhf_last. mf._eri is not sent to workers (it can
    # be set on rank 0 by scf.addons.convert_to_*), and MPI J/K never
    # read it.
    if not hybrid:
        vk = None
        if (mf.direct_scf and
            getattr(vhf_last, 'vj', None) is not None):
            ddm = numpy.asarray(dm) - numpy.asarray(dm_last)
            vj = mf.get_j(mol, ddm, hermi)
            vj += vhf_last.vj
        else:
            vj = mf.get_j(mol, dm, hermi)
        vxc += vj
    else:
        if (mf.direct_scf and
            getattr(vhf_last, 'vk', None) is not None):
            ddm = numpy.asarray(dm) - numpy.asarray(dm_last)
            vj, vk = mf.get_jk(mol, ddm, hermi)
            vk *= hyb
            if omega != 0:  # For range separated Coulomb
                vklr = mf.get_k(mol, ddm, hermi, omega=omega)
                vklr *= (alpha - hyb)
                vk += vklr
            vj += vhf_last.vj
            vk += vhf_last.vk
        else:
            vj, vk = mf.get_jk(mol, dm, hermi)
            vk *= hyb
            if omega != 0:
                vklr = mf.get_k(mol, dm, hermi, omega=omega)
                vklr *= (alpha - hyb)
                vk += vklr
        vxc += vj - vk * .5

        if ground_state:
            exc -= numpy.einsum('ij,ji', dm, vk) * .5 * .5

    if ground_state:
        ecoul = numpy.einsum('ij,ji', dm, vj) * .5
    else:
        ecoul = None

    vxc = lib.tag_array(vxc, ecoul=ecoul, exc=exc, vj=vj, vk=vk)
    return vxc


def _setup_grids_(mf, dm):
    mol = mf.mol
    grids = mf.grids

    if rank == 0:
        grids.build(with_non0tab=False)
        ngrids = comm.bcast(grids.weights.size)
        grids.coords = numpy.array_split(grids.coords, mpi.pool.size)
        grids.weights = numpy.array_split(grids.weights, mpi.pool.size)
    else:
        ngrids = comm.bcast(None)
    grids.coords = mpi.scatter(grids.coords)
    grids.weights = mpi.scatter(grids.weights)

    ground_state = (isinstance(dm, numpy.ndarray) and dm.ndim == 2)
    if mf.small_rho_cutoff > 1e-20 and ground_state:
        rho = mf._numint.get_rho(mol, dm, grids, mf.max_memory)
        n = comm.allreduce(numpy.dot(rho, grids.weights))
        if abs(n-mol.nelectron) < NELEC_ERROR_TOL*n:
            rw = rho * grids.weights
            idx = abs(rw) > mf.small_rho_cutoff / ngrids
            logger.alldebug1(mf, 'Drop grids %d',
                             grids.weights.size - numpy.count_nonzero(idx))
            grids.coords  = numpy.asarray(grids.coords [idx], order='C')
            grids.weights = numpy.asarray(grids.weights[idx], order='C')

    grids.non0tab = grids.make_mask(mol, grids.coords)

    return grids


@mpi.register_class
class RKS(rks.RKS, mpi_hf.RHF):

    get_jk = mpi_hf.SCF.get_jk
    get_j = mpi_hf.SCF.get_j
    get_k = mpi_hf.SCF.get_k

    @lib.with_doc(rks.RKS.get_veff.__doc__)
    def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        assert(mol is None or mol is self.mol)
        return get_veff(self, None, dm, dm_last, vhf_last, hermi)

    def pack(self):
        return {'verbose': self.verbose,
                'direct_scf': self.direct_scf,
                'direct_scf_tol': self.direct_scf_tol,
                'xc': self.xc,
                'nlc': self.nlc,
                'omega': self.omega,
                'small_rho_cutoff': self.small_rho_cutoff, }

    def unpack_(self, mf_dic):
        # KohnShamDFT.omega is a property stored in self._numint; updating
        # self.__dict__ would leave the workers' _numint.omega unchanged.
        mf_dic = dict(mf_dic)
        self._numint.omega = mf_dic.pop('omega')
        self.__dict__.update(mf_dic)
        return self

    def dump_flags(self, verbose=None):
        mpi_info = mpi.platform_info()
        if rank == 0:
            rks.RKS.dump_flags(self, verbose)
            lib.logger.debug(self, 'MPI info (rank, host, pid)  %s', mpi_info)
        return self

