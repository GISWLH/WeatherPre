"""R5.1-SR: 1.5 deg weekly means of the 41 R5.1 channels -> 0.25 deg, conserving every 1.5 deg cell mean.
Fine = cubic interpolation + fitted seasonal detail + local anomaly slope + wind response over terrain. Members also receive rain and
OLR from the texture model T7b and paired historical residuals. Fitted on 102 weeks of 2000-2016, selected on 2017-2019."""
import numpy as np
from scipy.sparse import csr_matrix
from .core import NAMES

LAT=90-.25*np.arange(720)
LON=.25*np.arange(1440)
AREA=np.cos(np.deg2rad(LAT)).clip(0)[:,None]
def ownership():
    i,j=np.ogrid[:720,:1440]
    r=(i+3)//6-((i%6==3)&(j%2==0))
    c=(j+3)//6-((j%6==3)&(i%2==0))
    ix=r.clip(0,119)*240+c%240
    # Spherical areas between mid-latitudes, with both polar caps included.
    edge=np.sin(np.deg2rad(np.r_[90,LAT[:-1]-.125,-90]))
    w=np.broadcast_to(-np.diff(edge)[:,None],ix.shape).copy()
    w/=np.bincount(ix.ravel(),weights=w.ravel())[ix]
    return ix.astype('i4'),w
CELL,W=ownership()
A=csr_matrix((W.ravel(),(CELL.ravel(),np.arange(CELL.size))),shape=(28800,CELL.size))
def down(y):
    return (A@y.ravel()).reshape(120,240)
def kernel(n,cubic,wrap):
    i=np.arange(n*6)
    t=(i%6)/6
    if cubic:
        w=np.stack([-.5*t*(1-t)**2,1-2.5*t*t+1.5*t**3,.5*t+2*t*t-1.5*t**3,-.5*t*t*(1-t)])
        j=i//6+np.arange(-1,3)[:,None]
    else:
        w=np.stack([1-t,t])
        j=i//6+np.arange(2)[:,None]
    j=j%n if wrap else j.clip(0,n-1)
    return csr_matrix((w.astype('f4').ravel(),(np.tile(i,len(j)),j.ravel())),shape=(6*n,n))
K=[(kernel(120,b,False),kernel(240,b,True)) for b in (False,True)]
def up(x,cubic=True):
    y,z=K[cubic]
    return np.ascontiguousarray((z@(y@x.astype('f4',copy=False)).T).T)
def season(w):
    p=2*np.pi*w/52
    return np.array([1,np.cos(p),np.sin(p),np.cos(2*p),np.sin(2*p)],'f4')
def phase(start):
    d=np.datetime64(start)
    return int((d-d.astype('datetime64[Y]')).astype(int))/7
LIMITS={v:(0.,1.) for v in ('tcc','siconc','swvl')}
LIMITS.update({v:(0.,None) for v in ('tp','q500','q700','q850','tsr','ssr','olr')})
LIMITS['sst']=(270.,315.)
def source_target(C,j):
    return np.minimum(C[0],C[1]) if j==1 else target(NAMES[j],C[j])
def target(v,x):
    if v in LIMITS: return np.clip(x,*LIMITS[v])
    return x

def conserve(y,c,v,steps=3):
    """Smooth coarse correction followed by an exact local correction.
    Move towards the active bound in proportion to available headroom."""
    c=target(v,c).astype('f8')
    lo,hi=LIMITS.get(v,(None,None))
    y=target(v,y).astype('f4',copy=False)
    for _ in range(steps):
        e=c-down(y)
        y=target(v,y+up(e))
    b=down(y)
    e=c-b
    if lo is None: return (y+e.ravel()[CELL]).astype('f4')
    mul=np.ones_like(b)
    plus=e>=0
    mul[~plus]=(c[~plus]-lo)/(b[~plus]-lo)
    if hi is not None: mul[plus]=(hi-c[plus])/np.maximum(hi-b[plus],1.e-15)
    add=c-b*mul
    return target(v,(y*mul.ravel()[CELL]+add.ravel()[CELL]).astype('f4'))

CONDITION={'w500':('u850','v850'),'u10':('u850','v850'),'v10':('u850','v850'),
           'sshf':('u10','v10'),'slhf':('u10','v10'),'t2m':('u10','v10'),'d2m':('u10','v10')}
# One donor week per calendar month and half-month phase, 2000-2016 only.
TRAIN=[(y,(j*52//6+(y-2000)*3)%52) for y in range(2000,2017) for j in range(6)]
KEYS=[min(TRAIN,key=lambda k:abs(k[1]-i)+.01*abs(k[0]-2000-(3*i)%17)) for i in range(0,52,3)]
def donor(w,seed):
    dist=np.abs((np.array([k[1] for k in KEYS])-w+26)%52-26)
    return int(np.argsort(dist)[seed%3])
def coupled(v,driver,b,region):
    return b[:,0][region]*driver[0]+b[:,1][region]*driver[1]

class SuperRes:
    """`load(name)` returns the array `name` of the SR weights, `settings` = (choice, wind, joint)."""
    def __init__(self, load, settings, sd):
        self.load, self.settings, self.SD = load, settings, sd
        self.CL = load('coarse_clim')

    def fields(self, coarse, start, pair=None, drift=None, seed=0):
        """coarse (41, 120, 240) weekly mean in physical units (OLR positive upward, rain mm/day), `start` first day of the week.
        -> dict name -> (720, 1440). `pair`: T7b rain and OLR of the same member (mm/day, W/m2)."""
        return dict(zip(NAMES, self.predict(np.asarray(coarse, 'f4'), phase(start), self.settings, pair, drift, seed)))

    def estimate(self,c,j,w,mode,drift=0.,a=None):
        u=up(c)
        if mode=='cubic': return u
        if a is None:a=self.load(NAMES[j])
        h=season(w)
        y=u+(h@a[:5].reshape(5,-1).astype('f4')).reshape(u.shape)*self.SD[j]
        if mode=='slope':
            clim=(h@self.CL[:,j].reshape(5,-1)).reshape(c.shape)
            y+=a[5].astype('f4')*up(c-drift-clim)
        return y

    def winds(self,C,v,w):
        h=season(w)
        for name in CONDITION[v]:
            j=NAMES.index(name)
            m=(h@self.CL[:,j].reshape(5,-1)).reshape(120,240)
            yield up((C[j]-m)/self.SD[j])

    def adjustment(self,C,v,w):
        f=self.load('wind_'+v)
        u,r=self.winds(C,v,w)
        return self.SD[NAMES.index(v)]*(u*f[0].astype('f4')+r*f[1].astype('f4'))
    def model(self,C,v,w,choices,wind,drift=None):
        j=NAMES.index(v)
        y=self.estimate(C[j],j,w,choices[v],0. if drift is None else drift[j])
        if wind.get(v,0):
            y+=wind[v]*self.adjustment(C if drift is None else C-drift,v,w)
        return y

    def drivers(self,C,w,choices,wind,pair,drift=None):
        # Pair already on the conservative grid. Compare like with like.
        p=conserve(self.model(C,'tp',w,choices,wind,drift),C[3],'tp')
        r=conserve(self.model(C,'olr',w,choices,wind,drift),C[4],'olr')
        return np.sqrt(pair[0])-np.sqrt(p),(pair[1]-r)/10

    def zones(self):
        ocean=self.load('ocean')
        return np.minimum((np.abs(LAT[:,None])/30).astype(int),2)*2+ocean.astype(int)
    def decode(self,v,i):
        z=self.load('innov_'+v)[i].astype('f4')
        return np.sign(z)*(z/48.)**2
    def sample_detail(self,v,params,driver,region,i):
        b=np.array(params['beta'],dtype='f4')
        return (params['strength']*self.SD[NAMES.index(v)])*(coupled(v,driver,b,region)+self.decode(v,i))

    def predict(self,C,w,settings,pair=None,dr=None,seed=0):
        modes,wind,joint=settings
        if pair is not None:
            p,r=[conserve(z.astype('f4'),C[j],NAMES[j]) for z,j in zip(pair,(3,4))]
            driver=self.drivers(C,w,modes,wind,(p,r),dr)
            region=self.zones()
            i=donor(w,seed)
        for j,v in enumerate(NAMES):
            if pair is not None and j in (3,4):
                yield (p,r)[j-3]
                continue
            y=self.model(C,v,w,modes,wind,dr)
            if pair is not None and v in joint and joint[v]['strength']>0:
                y+=self.sample_detail(v,joint[v],driver,region,i)
            if v=='t2m':
                t2=conserve(y,C[j],v)
                yield t2
            elif v=='d2m':
                d=conserve(y,C[j],v)
                yield t2-conserve(t2-d,C[0]-C[1],'tp')
            else:
                yield conserve(y,C[j],v)
