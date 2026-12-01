#!/usr/bin/env python
# mpirun -np 2 python test_mp2.py

import numpy
from pyscf import lib
from pyscf import gto
from pyscf import scf
from pyscf import mp
from mpi4pyscf import mp as mpimp

mol = gto.Mole()
mol.atom = [
    [8 , (0. , 0.     , 0.)],
    [1 , (0. , -0.757 , 0.587)],
    [1 , (0. , 0.757  , 0.587)]]
mol.basis = 'cc-pvdz'
mol.build()
mf = scf.RHF(mol).run()
pt0 = mp.RMP2(mf)
e = pt0.kernel()[0]

pt = mpimp.RMP2(mf)
emp2 = pt.kernel()[0]
print(emp2 - e)
assert abs(emp2 - e) < 1e-10
# SS/OS components are summed over ranks separately from e_corr
assert abs(pt.e_corr_ss - pt0.e_corr_ss) < 1e-10
assert abs(pt.e_corr_os - pt0.e_corr_os) < 1e-10

# rank 0 holds the slab t2[oloc0:oloc1] of PySCF's t2[i,j,a,b]
emp2, t2 = pt.kernel(with_t2=True)
oloc0, oloc1 = mpimp.mp2._task_location(pt.nocc, 0)
print(abs(t2 - pt0.t2[oloc0:oloc1]).max())
assert abs(t2 - pt0.t2[oloc0:oloc1]).max() < 1e-10

