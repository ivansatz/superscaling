"""Large-budget training for the five-degree pair via exact Gaussian sufficient statistics."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from scipy.sparse.linalg import cg, LinearOperator
ROOT=Path(__file__).resolve().parent
NB=2*np.rint(np.geomspace(1e6,1e12,19)/2).astype(np.int64)
V1=16/(8*(np.pi**2/6))
ANG=np.deg2rad(5)
JT=8192
OUT=ROOT.parent/'results'/'wide_records'


def rotate(x,a):
    ca,sa=np.cos(a),np.sin(a)
    return np.column_stack((ca*x[:,0]-sa*x[:,1],sa*x[:,0]+ca*x[:,1]))


def teacher(r,dim=JT):
    j=np.arange(1,dim+1,dtype=float)
    radii=np.sqrt(r.beta(1,3,dim))
    angles=r.uniform(0,2*np.pi,dim)
    return (np.sqrt(8*V1)/j*radii)[:,None]*np.c_[np.cos(angles),np.sin(angles)]


def bartlett(r,df,d):
    B=np.zeros((d,d))
    for i in range(1,d):
        r.standard_normal(i,out=B[i,:i])
    B[np.diag_indices(d)]=np.sqrt(r.chisquare(df-np.arange(d)))
    return B


class Source:
    def __init__(self,r,n,phi,s,theta):
        self.k=k=n//2
        J=len(s)
        j=np.arange(1,len(theta)+1,dtype=float)
        # Matrix M maps a standard normal to one rescaled block in mixture eigen-coordinates.
        self.scale=s
        self.a=phi-ANG/2
        self.sd=np.c_[j[:J]**-1,j[:J]**-4]
        self.B=bartlett(r,k-1,2*J)
        self.mu=np.r_[self.M(r.standard_normal(2*J))/np.sqrt(k),1/np.sqrt(n)]
        tail=rotate(theta[J:],-phi)
        sigma=np.sqrt(1+np.sum(tail**2*np.c_[j[J:]**-2,j[J:]**-8]))
        true_w=np.r_[(rotate(theta[:J],-ANG/2)/s).ravel(),0.]
        score_noise=np.r_[self.M(self.B@r.standard_normal(2*J)),0.]
        self.rhs=self.gram(true_w)+sigma*(score_noise+np.sqrt(k)*self.mu*r.normal())
    def M(self,z):
        return (rotate(self.sd*z.reshape(-1,2),self.a)*self.scale).ravel()
    def MT(self,z):
        return (self.sd*rotate(self.scale*z.reshape(-1,2),-self.a)).ravel()
    def gram(self,v):
        centered=self.M(self.B@(self.B.T@self.MT(v[:-1])))
        return np.r_[centered,0.] + self.k*self.mu*(self.mu@v)


def scaling(n,J):
    j=np.arange(1,J+1,dtype=float)
    w=j**-2
    b=j**-8
    small=b+(w-b)*np.sin(ANG/2)**2
    return 1/np.sqrt(n*np.c_[w+b-small,small]+(j*j/V1)[:,None])


def fit_model(n,J,R,s,rhs,theta,debug=False):
    maxJ=len(s)
    d=2*J
    take=np.r_[np.arange(d),2*maxJ]
    reg=np.r_[(s[:J]**2*(np.arange(1,J+1)**2/V1)[:,None]).ravel(),0.]
    def Hv(v):
        padded=np.zeros(2*maxJ+1)
        padded[take]=v
        return sum(src.gram(padded)[take] for src in R)+reg*v
    ticks=[]
    op=LinearOperator((d+1,d+1),matvec=Hv,dtype=float)
    w,info=cg(op,rhs[take],rtol=2e-14,atol=0.,maxiter=128,callback=lambda x:ticks.append(1))
    if info:raise RuntimeError(('failed CG',info))
    rel=np.linalg.norm(Hv(w)-rhs[take])/np.linalg.norm(rhs[take])
    if debug:
        A=np.column_stack([Hv(v) for v in np.eye(d+1)])
        np.testing.assert_allclose(w,np.linalg.solve(A,rhs[take]),rtol=5e-10,atol=1e-9)
    coef=rotate(s[:J]*w[:-1].reshape(-1,2),ANG/2)
    bias=w[-1]/np.sqrt(n)
    j=np.arange(1,len(theta)+1,dtype=float)
    delta=theta.copy()
    delta[:J]-=coef
    risk=np.sum(delta**2*(j**-2)[:,None])+bias*bias
    return risk,len(ticks),rel,np.r_[coef.ravel(),bias]


def run(t):
    path=OUT/f'{t}.npz'
    if path.exists():return
    theta=teacher(np.random.default_rng([193774,t]))
    rows=[]
    weights={}
    for i,n in enumerate(NB):
        rng=np.random.default_rng([193775,t,i])
        J=max(64,int(np.ceil(5*(n*V1*np.sin(ANG/2)**2)**.25)))
        double=t<8 and i in (0,9,18)
        dim=2*J if double else J
        s=scaling(n,dim)
        R=[Source(rng,n,phi,s,theta) for phi in [0,ANG]]
        rhs=R[0].rhs+R[1].rhs
        for fitted in ([J,2*J] if double else [J]):
            risk,it,rel,w=fit_model(n,fitted,R,s,rhs,theta,debug=(t==0 and i==0))
            rows.append((n,J,fitted,risk,it,rel));weights[f'w{i}_{fitted}']=w
        del R
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,rows=rows,theta=theta,**weights)
    path.with_suffix('.tmp').replace(path)
    print(t,flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--tasks',type=int,choices=range(1,49),default=48,metavar='1..48')
    args=parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:list(pool.map(run,range(args.tasks)))
