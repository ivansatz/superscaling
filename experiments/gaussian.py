"""Original compact-prior Gaussian experiment, using exact data statistics.

The independent block proposal includes the exact compact prior. Importance
weights restore every empirical cross-block term of the Gaussian likelihood.
No expected-Gram substitution or Gaussian-prior substitution is used.
"""

import numpy as np
from scipy.special import zeta,logsumexp
from scipy.sparse.linalg import LinearOperator,cg

P=2.
Q=8.
S=2.
L=4.


def spectra(J):
    j=np.arange(1,J+1,dtype=float)
    return j**-P,j**-Q,L**2/zeta(S)*j**-S


def tail_energy(J):return float(L**2/(4*zeta(S))*zeta(P+S,J+1))


def prior(J,rng):
    rad=np.sqrt(rng.beta(1,3,size=J))
    ang=rng.uniform(0,2*np.pi,size=J)
    return np.c_[rad*np.cos(ang),rad*np.sin(ang)].ravel()


def design_basis(angles,counts):
    z=np.dot(np.asarray(counts)/sum(counts),np.exp(2j*np.asarray(angles)))
    psi=.5*np.angle(z) if abs(z)>1e-12 else 0.
    return np.asarray(angles)-psi


def block_covariances(J,angles):
    w,b,tau=spectra(J)
    out=[]
    for a in angles:
        co,si=np.cos(a),np.sin(a)
        out.append(np.c_[tau*(co*co*w+si*si*b),tau*co*si*(w-b),tau*(si*si*w+co*co*b)])
    return out


def choose_J(n,angles,ratio,relative_tail=.01):
    # Finite-coordinate van Trees bound is a lower bound for infinite Bayes risk.
    mix=sum(c*r for c,r in zip(block_covariances(50000,angles),ratio))/sum(ratio)
    a,c,b=mix.T
    dif=np.hypot(a-b,2*c)
    plus=(a+b+dif)/2
    # Stable smaller eigenvalue, preserving b_j in aligned designs.
    minus=(a*b-c*c)/plus
    w,bb,tau=spectra(len(a))
    minus=np.maximum(minus,tau*bb)
    lb=float(np.sum(w*tau*(1/(12+n*plus)+1/(12+n*minus))))
    J=max(64,int(np.ceil((L**2/(4*zeta(S)*(P+S-1)*relative_tail*lb))**(1/(P+S-1)))))
    return J,lb


def data_statistics(n,J,angles,ratio,seed,true=None,raw=False):
    """Return factors F_s with G_s=F_s.T F_s and b=X.T y.

For n_s>=d a Bartlett draw gives exactly the Wishart Gram law. For smaller
source budgets, direct Gaussian rows give the corresponding singular law.
"""
    rng=np.random.default_rng(seed)
    ratio=np.asarray(ratio,int)
    counts=(int(n)//ratio.sum())*ratio
    if counts.sum()!=n:raise ValueError('Budget must be divisible by sum(ratio).')
    angles=design_basis(angles,counts)
    if true is None:true=prior(J,np.random.default_rng(seed+900001))
    w,b,tau=spectra(J)
    d=2*J
    factors=[]
    rhs=np.zeros(d)
    diag=np.zeros((J,3))
    for ns,angle in zip(counts,angles):
        if raw or ns<d:
            Z=rng.normal(size=(int(ns),d))
        else:
            # A is a Bartlett lower-triangular factor for a standard Wishart draw.
            A=np.zeros((d,d))
            ii=np.tril_indices(d,-1)
            A[ii]=rng.normal(size=len(ii[0]))
            del ii
            np.fill_diagonal(A,np.sqrt(rng.chisquare(ns-np.arange(d))))
            Z=A.T.copy()
            del A
        e=Z[:,::2].copy()
        o=Z[:,1::2].copy()
        e*=np.sqrt(w*tau)
        o*=np.sqrt(b*tau)
        co,si=np.cos(angle),np.sin(angle)
        Z[:,::2]=co*e-si*o
        Z[:,1::2]=si*e+co*o
        del e,o
        factors.append(Z)
        y=Z@true+rng.normal(size=Z.shape[0])
        rhs+=Z.T@y
        diag[:,0]+=(Z[:,::2]**2).sum(0)
        diag[:,1]+=(Z[:,::2]*Z[:,1::2]).sum(0)
        diag[:,2]+=(Z[:,1::2]**2).sum(0)
    return factors,rhs,diag,true,np.repeat(w*tau,2),counts


def from_raw(x,y,weights):
    J=x.shape[1]//2
    diag=np.c_[(x[:,::2]**2).sum(0),(x[:,::2]*x[:,1::2]).sum(0),(x[:,1::2]**2).sum(0)]
    return [x],x.T@y,diag,np.zeros(2*J),weights,np.array([len(y)])


def gram_action(factors,u):return sum(F.T@(F@u) for F in factors)


def center(factors,rhs,diag):
    d=len(rhs)
    di=np.empty(d)
    di[::2]=diag[:,0]+8
    di[1::2]=diag[:,2]+8
    op=LinearOperator((d,d),matvec=lambda v:gram_action(factors,v)+8*v)
    pre=LinearOperator((d,d),matvec=lambda v:v/di)
    mu,info=cg(op,rhs,M=pre,rtol=1e-10,atol=1e-12,maxiter=2000)
    if info:raise RuntimeError(('center CG failed',info))
    # A center need not lie in the prior support, since q includes exact support.
    r=rhs-gram_action(factors,mu)
    return mu,r


def block_draws(mu,residual,diag,N,rng):
    """Exact rejection draws from independent 2-D compact-prior posteriors."""
    J=len(mu)//2
    a=diag[:,0]+8
    c=diag[:,1]
    b=diag[:,2]+8
    la=np.sqrt(a)
    lc=c/la
    lb=np.sqrt(b-lc*lc)
    # Linear term of block proposal: G_j mu_j + residual_j.
    # Proposal Gaussian adds 8I to G_j; ridge centering makes its mean mu.
    t0=diag[:,0]*mu[::2]+c*mu[1::2]+residual[::2]
    t1=c*mu[::2]+diag[:,2]*mu[1::2]+residual[1::2]
    m1=(t1-lc*t0/la)/(lb*lb)
    m0=(t0-c*m1)/a
    out=np.empty((N,J,2))
    row,col=np.indices((N,J))
    row=row.ravel()
    col=col.ravel()
    attempts=0
    accepted=0
    while len(row):
        z=rng.normal(size=(len(row),2))
        v1=z[:,1]/lb[col]
        v0=(z[:,0]-lc[col]*v1)/la[col]
        v0+=m0[col]
        v1+=m1[col]
        r2=v0*v0+v1*v1
        ok=r2<1
        logacc=np.full(len(row),-np.inf)
        logacc[ok]=2*np.log1p(-r2[ok])+4*r2[ok]-(2-np.log(4))
        take=np.log(rng.random(len(row)))<logacc
        out[row[take],col[take],0]=v0[take]
        out[row[take],col[take],1]=v1[take]
        attempts+=len(row)
        accepted+=int(take.sum())
        row=row[~take]
        col=col[~take]
        if attempts>10000*N*J:raise RuntimeError('Block rejection sampling stalled.')
    return out.reshape(N,2*J),accepted/attempts


def integrate(stat,seed,draws=128,batches=4,relative_se=.01,max_draws=32768):
    factors,rhs,diag,true,qw,counts=stat
    mu,residual=center(factors,rhs,diag)
    all_r=[]
    all_m=[]
    ess=[]
    maxw=[]
    acc=[]
    N=draws
    while True:
        all_r=[]
        all_m=[]
        ess=[]
        maxw=[]
        acc=[]
        seconds=[]
        dmeans=[]
        # One larger matrix multiplication reduces repeated factor reads at the
        # large dimensions. Keep the same independent proposals and batch weights.
        combined=N<=1024
        proposals=[]
        full_quads=None
        if combined:
            proposals=[block_draws(mu,residual,diag,N,np.random.default_rng(seed+1009*k)) for k in range(batches)]
            all_du=np.concatenate([v[0]-mu for v in proposals])
            full_quads=sum(np.sum((F@all_du.T)**2,axis=0) for F in factors)
            del all_du
        for k in range(batches):
            u,acceptance=proposals[k] if combined else block_draws(mu,residual,diag,N,np.random.default_rng(seed+1009*k))
            du=u-mu
            d0=du[:,::2]
            d1=du[:,1::2]
            block_quad=(d0*d0*diag[:,0]+2*d0*d1*diag[:,1]+d1*d1*diag[:,2]).sum(1)
            quad=full_quads[k*N:(k+1)*N] if combined else sum(np.sum((F@du.T)**2,axis=0) for F in factors)
            lw=-.5*(quad-block_quad)
            lw-=logsumexp(lw)
            wt=np.exp(lw)
            dm=wt@du
            # Centered moments avoid cancellation for well-estimated coordinates.
            rr=float(qw@(wt@(du*du)-dm*dm))
            all_r.append(rr)
            seconds.append(float(qw@(wt@(du*du))))
            dmeans.append(dm)
            all_m.append(mu+dm)
            ess.append(float(1/(wt@wt)))
            maxw.append(float(wt.max()))
            acc.append(acceptance)
        dm=np.asarray(dmeans)
        total=dm.sum(0)
        cross=(total*total-(dm*dm).sum(0))/(batches*(batches-1))
        risk=float(np.mean(seconds)-qw@cross)
        avg=dm.mean(0)
        influence=np.asarray(seconds)-2*(dm*(qw*avg)).sum(1)+qw@(avg*avg)
        se=float(np.std(influence,ddof=1)/np.sqrt(batches))
        # Cross-batch means remove the usual sample-mean-square bias when weights
        # are constant. Self-normalized importance ratios still need refinement.
        passed=se<=relative_se*risk and min(ess)>=100 and max(maxw)<=.05
        if passed or N>=max_draws:break
        N*=2
    return dict(risk=risk,integration_se=se,min_ess=min(ess),max_weight=max(maxw),draws=N,
        batches=batches,passed=bool(passed),mean=np.mean(all_m,axis=0),batch_risks=all_r,
        acceptance=float(np.mean(acc)))
