"""Compact-prior posterior integration. No Gaussian-prior substitution."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.special import ndtri,logsumexp,zeta
from scipy.linalg import cholesky,solve_triangular,cho_solve
from scipy.stats import qmc
P,Q,S,L=2.,8.,2.,4.


def sample_data(angles,ratio,seed,n=3960,J=64):
    j=np.arange(1,J+1,dtype=float)
    tau=np.sqrt(L**2/zeta(S)*j**-S)
    rad=np.array([np.sqrt(np.random.default_rng(seed+33*k).beta(1,3)) for k in range(J)])
    phi=np.array([np.random.default_rng(seed+33*k+1).uniform(0,2*np.pi) for k in range(J)])
    u=np.c_[rad*np.cos(phi),rad*np.sin(phi)].ravel()
    # Separate streams preserve paired prefixes under a change in J.
    x=np.empty((n,2*J))
    src=np.resize(np.repeat(np.arange(len(ratio)),ratio),n)
    ang=np.asarray(angles)[src]
    cs=np.cos(ang)
    sn=np.sin(ang)
    for k in range(J):
        rr=np.random.default_rng(seed+1000003*(k+1))
        a=rr.normal(size=n)*(k+1)**(-P/2)
        b=rr.normal(size=n)*(k+1)**(-Q/2)
        x[:,2*k]=cs*a-sn*b
        x[:,2*k+1]=sn*a+cs*b
    xt=x*np.repeat(tau,2)
    eta=xt@u
    eps=np.random.default_rng(seed+900000007).normal(size=n)
    return xt,eta+eps,np.repeat(tau**2*j**-P,2)


def proposal(x,y):
    d=x.shape[1]
    h=x.T@x+8*np.eye(d)
    cf=cholesky(h,lower=True)
    mu=cho_solve((cf,True),x.T@y)
    return mu,cf


def integrate(x,y,weights,seed,power=12,scrambles=4):
    mu,cf=proposal(x,y)
    d=len(mu)
    J=d//2
    K=min(J,12)
    h=2*K
    H=cf@cf.T
    ch=cholesky(H[:h,:h],lower=True)
    shift=cho_solve((ch,True),H[:h,h:])
    G=x.T@x
    xy=x.T@y
    results=[]
    means=[]
    ess=[]
    maxw=[]
    for b in range(scrambles):
        un=qmc.Sobol(d,scramble=True,seed=seed+1009*b).random_base2(power)
        z=ndtri(np.clip(un[:,:h],1e-12,1-1e-12))
        u=np.empty_like(un)
        rad=np.sqrt(1-(1-un[:,h::2])**(1/3))
        ph=2*np.pi*un[:,h+1::2]
        u[:,h::2]=rad*np.cos(ph)
        u[:,h+1::2]=rad*np.sin(ph)
        u[:,:h]=mu[:h]-(u[:,h:]-mu[h:])@shift.T+solve_triangular(ch.T,z.T,lower=False).T
        r2=(u[:,:h].reshape(-1,K,2)**2).sum(2)
        valid=(r2<1).all(1)
        lw=np.full(len(u),-np.inf)
        uv=u[valid]
        ll=uv@xy-.5*np.sum((uv@G)*uv,axis=1)
        lw[valid]=ll+(2*np.log1p(-r2[valid])).sum(1)+.5*(z[valid]**2).sum(1)
        lw-=logsumexp(lw)
        w=np.exp(lw)
        mean=w@u
        means.append(mean)
        ess.append(1/(w@w))
        maxw.append(w.max())
        risk=np.sum(weights*(w@(u*u)-mean*mean))
        results.append(float(risk))
    return dict(risk=float(np.mean(results)),integration_se=float(np.std(results,ddof=1)/np.sqrt(scrambles)),
            min_ess=float(min(ess)),max_weight=float(max(maxw)),mean=np.mean(means,0),scramble_risks=results)
