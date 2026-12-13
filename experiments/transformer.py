"""Factorized attention, literal forward-pass checks and AdamW with EMA."""
from pathlib import Path
import numpy as np
import ctypes as ct
from .matched_data import epoch_indices
ROOT=Path(__file__).resolve().parent/'attention'
BASE=ct.POINTER(ct.c_double)


def ptr(a):
    return None if a is None else a.ctypes.data_as(BASE)
lib=ct.CDLL(str(ROOT/'adam.so')).attention
lib.argtypes=[BASE,BASE,BASE,ct.c_int,BASE,BASE]
lib.restype=ct.c_double


def predict(x,p):
    out=np.empty(len(x))
    lib(ptr(x),None,ptr(p),len(x),None,ptr(out))
    return out

from numpy.ctypeslib import ndpointer
L=ct.CDLL(str(ROOT/'adam.so'))
DP=ndpointer(np.float64,flags='C_CONTIGUOUS');IP=ndpointer(np.int32,flags='C_CONTIGUOUS')
L.train_adam.argtypes=[DP,DP,DP,IP,ct.c_int,IP,ct.c_int,DP,ct.c_double,ct.c_double]
L.train_adam.restype=None
L.network_coeff.argtypes=[DP,DP]
L.network_coeff.restype=None
L.network_objective.argtypes=[DP,DP,ct.c_int,DP,DP]
L.network_objective.restype=ct.c_double
LR=.002
WD=.05


def initial(rep):
    r=np.random.default_rng(1070001+rep)
    def u(n,fan):return r.uniform(-1/np.sqrt(fan),1/np.sqrt(fan),n)
    return np.r_[.035*r.normal(size=512),.035*r.normal(size=8),u(16,2),u(8,2),u(64,8),u(64,8),u(8,8),u(1,8)]


def projected(p):
    a=np.empty(133)
    L.network_coeff(p,a)
    return a


def forward_literal(x,p):
    pos=p[:512].reshape(64,8)
    q=p[512:520]
    h=x@p[520:536].reshape(8,2).T+p[536:544]+pos
    a=(h@p[544:608].reshape(8,8).T)@q/np.sqrt(8.)
    a=np.exp(a-a.max(1,keepdims=True))
    a/=a.sum(1,keepdims=True)
    return (a[:,:,None]*(h@p[608:672].reshape(8,8).T)).sum(1)@p[672:680]+p[680]


def check():
    r=np.random.default_rng(81524)
    x=r.normal(size=(12,64,2))
    p=initial(314)
    y=r.normal(size=12)
    assert np.max(abs(forward_literal(x,p)-predict(x,projected(p))))<1e-12
    g=np.empty(681)
    L.network_objective(x,y,12,p,g)
    for k in range(6):
        v=r.normal(size=681)
        h=1e-5
        delta=((forward_literal(x,p+h*v)-y)**2).sum()-((forward_literal(x,p-h*v)-y)**2).sum()
        assert abs(delta/(2*h)-g@v)<1e-5
L.train_adam_averaged.argtypes=[DP,DP,DP,IP,ct.c_int,IP,ct.c_int,DP,DP,ct.c_double,ct.c_double]
L.train_adam_averaged.restype=None


def trajectory(x,y,rep,n,checks):
    p=initial(rep)
    order=epoch_indices(n,max(checks),rep)
    ck=np.asarray(sorted(checks),dtype=np.int32)
    raw=np.empty((len(ck),681))
    ema=np.empty_like(raw)
    L.train_adam_averaged(x,y,p,order,int(ck[-1]),ck,len(ck),raw,ema,LR,WD)
    return ck,raw,ema
