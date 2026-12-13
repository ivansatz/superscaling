"""Unmodified data, source angle, and minibatch functions from the matched Transformer archive."""

import numpy as np

J=64
TEST=2048
JIDX=np.arange(1,J+1,dtype=float)
W=JIDX**-2

CONDITIONS=('fixed5','tail_low','tail_critical','tail_high')


def data(rep,nmax=3960):
    r=np.random.default_rng(570001+rep)
    radii=np.sqrt(r.beta(1,3,J))
    a=2*np.pi*r.random(J)
    theta=(4/np.sqrt(np.pi**2/6)*JIDX[:,None]**-1*radii[:,None]*np.stack((np.cos(a),np.sin(a)),axis=-1)).astype('float32')
    z=np.random.default_rng(670001+rep).standard_normal((nmax,J,2),dtype=np.float32)
    z*=np.sqrt(np.stack([W,JIDX**-8],axis=-1)).astype('float32')
    eps=np.random.default_rng(770001+rep).standard_normal(nmax,dtype=np.float32)
    test=np.random.default_rng(870001+rep).standard_normal((TEST,J,2),dtype=np.float32)*np.sqrt(W).astype('float32')[None,:,None]
    return theta,z,eps,np.ascontiguousarray(test,dtype=float),(test*theta).sum((1,2)).astype(float)


def epoch_indices(n,steps,rep):
    rng=np.random.default_rng(np.random.SeedSequence([1170001,rep,n]))
    total=steps*128
    return np.concatenate([rng.permutation(n).astype('int32') for _ in range((total+n-1)//n)])[:total]


def angles(rep):
    rng=np.random.default_rng(np.random.SeedSequence([1368029,rep]))
    u=((rep-1000)%8+rng.random())/8
    return [[0.],[0.,90.],[0.,90*u],[0.,90*u,90*rng.random()]]


def get_xy(z,eps,teacher,ang):
    a=np.deg2rad(ang)
    idx=np.arange(len(z))%len(a)
    c=np.cos(a).astype('float32')[idx,None];s=np.sin(a).astype('float32')[idx,None]
    x=np.stack([c*z[:,:,0]-s*z[:,:,1],s*z[:,:,0]+c*z[:,:,1]],axis=-1)
    y=((x*teacher).sum((1,2))+eps).astype(float)
    return np.ascontiguousarray(x,dtype=float),y


def condition_angles(task):
    rng = np.random.default_rng(np.random.SeedSequence([1368029, task]))
    u = ((task - 1000) % 8 + rng.random()) / 8
    return dict(zip(CONDITIONS, [5., *(90 * u ** (1/(2*alpha)) for alpha in (.1, .75, 1.5))]))
