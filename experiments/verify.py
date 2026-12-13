"""Verify counts, plotted means, and truncation bounds without refitting any posterior.
Run: python -m experiments.verify (requires numpy, scipy, pandas). Units are fractions unless marked pct.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import zeta
base=Path(__file__).resolve().parents[1]/'data'
outdir=base.parent/'results'
outdir.mkdir(exist_ok=True)
if not (base/'bayes.csv.gz').exists():
    raise SystemExit('Extract the measurement bundle in the repository root before running make verify.')
df=pd.read_csv(base/'bayes.csv.gz',float_precision='round_trip')
plot=pd.read_csv(base/'risk.csv.gz',float_precision='round_trip').query('panel<=3')[['condition','n','mean_risk']].drop_duplicates(['condition','n'])
assert len(df)==56088 and not df.duplicated(['grid','file','n']).any()
summ=df.assign(wrisk=df.risk*df.weight).groupby(['grid','condition','n','batch']).agg(weight=('weight','sum'),risk=('wrisk','sum'),rows=('risk','size')).reset_index()
assert abs(summ.weight-1).max()<1e-12
means=summ.groupby(['condition','n']).risk.mean().reset_index().merge(plot,validate='1:1')
assert len(means)==len(plot)==1104 and abs(means.risk/means.mean_risk-1).max()<1e-9
alpha=summ[summ.condition.str.startswith('Alpha')]
counts=alpha.groupby(['grid','condition','n']).agg(batches=('batch','size'),per_batch=('rows','min'),largest=('rows','max'),total=('rows','sum')).reset_index()
assert (counts.batches==4).all() and (counts.per_batch==counts.largest).all()
s=counts.groupby(['grid','condition','batches','per_batch','total']).n.size().rename('budgets').reset_index()
print(s.to_string(index=False),flush=True)
s.to_csv(outdir/'batch_counts.csv',index=False)
# Balanced allocation: write the eigenvalues of each mixed 2-by-2 block
# via the mean of its doubled-angle unit vectors. Compute the smaller
# eigenvalue without subtracting two almost equal numbers.
j=np.arange(1,50001,dtype=float)
L=4.
eps=1e-18
tau2=L*L/zeta(2)*j**-2
strong=tau2*j**-2
weak=tau2*j**-8


def evaluate(data):
    ns=data.n.to_numpy()
    Js=data.J.to_numpy()
    phi=np.array(json.loads(data.angles.iloc[0]))
    k=len(phi)
    assert (ns%k==0).all()
    a=(np.sin(phi[:,None]-phi[None,:])**2).sum()/(k**2*(1+abs(np.exp(2j*phi).mean())))
    small=weak+a*(strong-weak)
    big=strong-a*(strong-weak)
    prefix=data.grid.iloc[0]=='prefix'
    h=np.maximum(np.sqrt(ns/k)-np.sqrt(2*Js)-np.sqrt(2*np.log(2*k/eps)),0)**2
    lower=np.empty(len(ns))
    head=np.empty(len(ns))
    kap=np.empty(len(ns))
    for i,(n,J) in enumerate(zip(ns,Js)):
        end=J if prefix else 50000
        terms=strong[:end]*(1/(12+n*small[:end])+1/(12+n*big[:end]))
        head[i]=terms[:J].sum()
        lower[i]=terms.sum()
        mu=k*h[i]*np.maximum(small[:J]-32*np.finfo(float).eps*(strong[:J]+weak[:J]),0.)
        kap[i]=np.max(strong[:J]/(4+mu))
    if not prefix:
        exact_J=np.maximum(64,np.ceil((L**2/(4*zeta(2)*3*.01*lower))**(1/3))).astype(int)
        assert np.all(Js==exact_J)
    else:assert (Js==64).all()
    T=L**2/(4*zeta(2))*zeta(4.,Js+1)
    gram=(T+4*T*np.minimum(2*Js,ns)*kap+4*L**2*eps*(h>0))/lower
    v=(4*T).astype(np.longdouble)
    logM=np.log(np.longdouble(4*L**2)/head)
    r0=2*np.sqrt(logM/ns)/v
    grid=np.vstack([r0*z for z in [.25,.5,1,2,4]]+[np.full_like(r0,z) for z in [1.001,2,4,10]])
    r=np.clip(grid,1.001,1+np.longdouble('.95')/v)
    psi=-ns/(2*r)*((r-1)*np.log1p(v)+np.log1p(-(r-1)*v))
    gamma=np.min(logM/r+np.maximum(0,psi),axis=0)
    inflation=np.expm1(gamma)+T/head
    hold=np.asarray(inflation/(1+inflation),float)
    return pd.DataFrame({'gram':gram,'holder':hold,'bound':np.minimum(gram,hold)},index=data.index)
blocks=[]
for (group,angles),z in df.groupby(['grid','angles'],sort=False):
    test=z.drop_duplicates(['n','J'])
    computed=evaluate(test)
    tmp=test[['n','J']].join(computed)
    joined=z.reset_index().merge(tmp,on=['n','J'],validate='m:1').set_index('index')
    blocks.append(joined)
out=pd.concat(blocks).sort_index()
assert len(out)==len(df)
print('Max absolute discrepancy against archived bounds:',abs(out.bound-out.archived_bound).max())
assert abs(out.bound-out.archived_bound).max()<1e-10
out['tighter']=np.where(out.gram<out.holder,'Gram','Holder')
out['bound_pct']=out.bound*100
m=out.loc[out.groupby(['grid','condition']).bound.idxmax(),['grid','condition','file','n','J','gram','holder','bound','bound_pct','tighter']]
print(m.to_string(index=False))
m.to_csv(outdir/'maxima_by_design.csv',index=False)
print(out.groupby('grid').bound_pct.max().to_string())
