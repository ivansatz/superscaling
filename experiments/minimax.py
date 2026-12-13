"""Exact expected risk and independent Gaussian training for the proof estimator."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
P=2.
L=4.
M=60000


def gaps(label,j):
    maximum=int(j[-1])
    a=np.zeros(maximum+1,dtype=bool)
    if label=='Standalone':return np.ones(len(j),dtype=bool)
    if label.startswith('beta='):
        beta=float(label.split('=')[1]);r=np.arange(1,int(maximum**(1-beta))+2,dtype=float);ix=np.ceil(r**(1/(1-beta))).astype(int)
    elif label.startswith('Critical'):
        g=float(label.split('=')[1]);r=np.arange(1,int(np.log(maximum)**g)+2,dtype=float);v=r**(1/g);ix=np.ceil(np.exp(v[v<=np.log(maximum)])).astype(int)
    elif label=='Finite gaps':ix=np.array([2,4])
    elif label=='Dyadic gaps':ix=2**np.arange(1,int(np.log2(maximum))+1)
    elif label=='Super-sparse gaps':ix=np.array([2**(2**r) for r in range(6) if 2**(2**r)<=maximum])
    elif label=='Full complementarity':ix=np.array([],dtype=int)
    else:raise ValueError(label)
    ix=ix[(ix>=2)&(ix<=maximum)]
    a[ix]=True
    return a[j.astype(int)]


def arr(label,q):
    j=np.arange(1,M+2,dtype=float)
    w=j**-P
    b=j**-q
    gap=gaps(label,j)
    ca=np.c_[w,b]
    cb=np.c_[np.where(gap,w,b),np.where(gap,b,w)]
    lam=(ca+cb)/2
    T=np.r_[0,np.cumsum((w[:,None]/lam).sum(1))]
    ng=np.minimum.accumulate(np.where(gap,np.arange(len(j)),len(j))[::-1])[::-1]
    no=np.minimum.accumulate(np.where(~gap,np.arange(len(j)),len(j))[::-1])[::-1]
    return dict(w=w,b=b,gap=gap,ca=ca,cb=cb,lam=lam,T=T,ng=ng,no=no,M=M)


def optimum(a,n):
    m=np.arange(a['M']+1);tr=a['T'][m];inside=(tr+1)/n;inside[0]=0
    tails=[]
    for nex in [a['ng'],a['no']]:
        pos=nex[m];good=pos<len(a['w']);v=np.zeros(len(m));k=pos[good]
        v[good]=a['w'][k]+tr[good]*a['lam'][k].max(1)/n;tails.append(v)
    h=np.array([inside,*tails])
    risk=tr/n+L**2*h.max(0)
    risk[0]=L**2
    cut=int(risk.argmin())
    best=float(risk[cut])
    cat=int(h[:,cut].argmax())
    worst=0 if cat==0 else int([a['ng'],a['no']][cat-1][cut])
    assert (1+L**2)*a['T'][a['M']+1]/n>best
    assert (a['M']+2.)**-P*(1+a['T'][cut]/n)<h[:,cut].max()
    return cut,worst,best


def train_statistics(a,n,cut,worst,reps,seed):
    rng=np.random.default_rng(seed)
    if not cut:return np.full(reps,L**2)
    ac=a['ca'][:cut].ravel();bc=a['cb'][:cut].ravel();la=a['lam'][:cut].ravel();qw=np.repeat(a['w'][:cut],2)
    vals=[]
    for start in range(0,reps,64):
        k=min(64,reps-start)
        xy=np.zeros((k,len(ac)))
        for cov,cl in [(ac,a['ca'][worst,0]),(bc,a['cb'][worst,0])]:
            vy=1+L**2*cl
            sy=vy*rng.chisquare(n//2,size=k)
            cc=cov.copy()
            if worst<cut:cc[2*worst]/=vy
            xy+=rng.normal(size=xy.shape)*np.sqrt(sy[:,None]*cc)
            if worst<cut:xy[:,2*worst]+=L*cl/vy*sy
        est=xy/(n*la)
        if worst<cut:est[:,2*worst]-=L
        risk=(est*est)@qw
        if worst>=cut:risk+=L**2*a['w'][worst]
        vals.extend(risk)
    return np.array(vals)


def main():
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run the first budget of each design.")
    parser.add_argument("--analytic", action="store_true", help="Only check the exact estimator risks.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    from .designs import GAPS, gap_grid
    data = pd.DataFrame([(p, i, c, n) for p, cases in GAPS.items()
                         for i, c in enumerate(cases) for n in gap_grid(p)],
                        columns=["panel", "series", "condition", "n"])
    reference = root / "data/risk.csv.gz"
    if reference.exists():
        data = data.merge(pd.read_csv(reference, float_precision="round_trip"),
                          how="left", on=["panel", "series", "condition", "n"], validate="1:1")
    base = np.unique(np.r_[np.arange(60, 1001, 4), np.arange(10**9, 10**10 + 1, 50000000),
                           2 * np.round(np.geomspace(1100, 1e12, 101) / 2)]).astype(np.int64)
    extra = np.arange(10**11, 10**12 + 1, 15000000000, dtype=np.int64)
    rows = []
    for (panel, case), group in data[data.panel >= 4].groupby(["panel", "condition"]):
        a = arr(case, {4: 2.75, 5: 3.0, 6: 8.0}[panel])
        for idx, row in enumerate((group.head(1) if args.smoke else group).itertuples()):
            n = row.n
            cut, worst, risk = optimum(a, n)
            if reference.exists():
                np.testing.assert_allclose(risk, row.analytic_risk, rtol=1e-8, atol=1e-18)
            if args.analytic:
                continue
            # Recover the two historical seed grids where available. The mild
            # and standalone simulations use new, fixed streams.
            seed = 31000001 + 100003 * panel + 10007 * row.series + idx
            if panel == 5 and case != "Standalone":
                arm = 1 if case.endswith("0.5") else 3
                seed = 771001 + arm * 10007 + idx * 101
            elif panel == 6:
                if n in base:
                    seed = 771001 + (4 + row.series) * 10007 + int(np.searchsorted(base, n)) * 101
                else:
                    assert n in extra
                    seed = 991103 + row.series * 10007 + int(np.searchsorted(extra, n)) * 101
            v = train_statistics(a, n, cut, worst, 1024, seed)
            rows.append((panel, case, n, cut, worst + 1, risk, seed, v.mean(), v.std(ddof=1)/32, len(v)))
        print(panel, case, "verified", flush=True)
    if not args.analytic:
        dest = root / "results" / ("smoke" if args.smoke else "runs")
        dest.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["panel", "condition", "n", "cutoff", "worst_block", "analytic_risk",
                                    "seed", "mean_risk", "standard_error", "independent_units"]).to_csv(
            dest / "minimax.csv", index=False)


if __name__ == "__main__":
    main()
