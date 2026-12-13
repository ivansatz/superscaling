"""Affine prior-weighted ridge on nested samples."""
import numpy as np
from scipy.linalg import solve
VAR=16/(8*(np.pi**2/6))*np.repeat(np.arange(1,65,dtype=float)**-2,2)


def pcg(H,rhs):
    """Jacobi-preconditioned gradient iterations on the full-data quadratic."""
    w=np.zeros_like(rhs)
    r=rhs.copy()
    pre=1/np.diag(H)
    z=pre*r
    d=z.copy()
    rz=r@z
    goal=1e-11*max(1.,np.linalg.norm(rhs))
    for k in range(1,513):
        Hd=H@d
        step=rz/(d@Hd)
        w+=step*d
        r-=step*Hd
        if np.linalg.norm(r)<=goal:
            return w,k,float(np.linalg.norm(H@w-rhs)/max(1.,np.linalg.norm(rhs)))
        z=pre*r
        new=r@z
        d=z+(new/rz)*d
        rz=new
    raise RuntimeError('gradient iterations did not converge')
