"""T7b, the texture model of R5.1: 0.25 deg weekly rain and OLR given the 1.5 deg weather of the seven days of the week.
Trained on ERA5 pairs only (coarse ERA5 -> fine ERA5, 2000-2016), so it adds structure and no forecast skill.
Target: (standardised fine field - interpolated coarse field) / sd of that difference."""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from ..hub import autocast
from .core import IX
DI = [IX[n] for n in ("tp", "olr", "u850", "v850", "w500", "q700")]      # channels read day by day
class Conv(nn.Conv2d):
    glob=False
    def forward(s,x): p=s.kernel_size[0]//2; return super().forward(F.pad(F.pad(x,(p,p,0,0),mode='circular' if Conv.glob else 'replicate'),(0,0,p,p),mode='replicate') if p else x)
class B(nn.Module):
    def __init__(s,a,b,e,drop=0.): super().__init__(); s.n1=nn.GroupNorm(a//16,a); s.c1=Conv(a,b,3); s.e=nn.Linear(e,2*b); s.n2=nn.GroupNorm(b//16,b); s.d=nn.Dropout(drop); s.c2=Conv(b,b,3); s.k=nn.Conv2d(a,b,1) if a!=b else nn.Identity(); nn.init.zeros_(s.c2.weight); nn.init.zeros_(s.c2.bias)
    def forward(s,x,e): h=s.c1(F.silu(s.n1(x))); g,t=s.e(e)[:,:,None,None].chunk(2,1); return s.k(x)+s.c2(s.d(F.silu(s.n2(h)*(1+g)+t)))
class TexNet(nn.Module):
    def __init__(s,nat=8,co=83+4,w=(48,96,192,320,384),n=2,drop=.05):
        super().__init__(); s.cfg=dict(nat=nat,co=co,w=tuple(w),n=n,drop=drop); e=384; s.register_buffer('f',torch.exp(torch.linspace(math.log(.25),math.log(64.),64))); s.emb=nn.Sequential(nn.Linear(128+4,e),nn.SiLU(),nn.Linear(e,e),nn.SiLU()); s.i=Conv(2+nat,w[0],3); s.c=nn.Sequential(nn.Conv2d(co,w[2],1),nn.SiLU(),Conv(w[2],w[2],3)); s.D=nn.ModuleList(); s.U=nn.ModuleList(); s.ds=nn.ModuleList(); s.us=nn.ModuleList()
        for i,b in enumerate(w): s.D.append(nn.ModuleList([B(b,b,e,drop if i>1 else 0.) for _ in range(n)])); i+1<len(w) and s.ds.append(nn.Conv2d(4*b,w[i+1],1))
        for i in reversed(range(len(w)-1)): s.us.append(nn.Conv2d(w[i+1],4*w[i],1)); s.U.append(nn.ModuleList([B(2*w[i] if j==0 else w[i],w[i],e,drop if i>1 else 0.) for j in range(n)]))
        s.n=nn.GroupNorm(w[0]//16,w[0]); s.o=Conv(w[0],2,3); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s,x,cn,na,co,sea):
        y=cn[:,None]*s.f*math.pi; e=s.emb(torch.cat([y.sin(),y.cos(),sea],1)); h=s.i(torch.cat([x,na],1)); K=[]
        for i,L in enumerate(s.D):
            if i==2: h=h+s.c(co)
            for m in L: h=m(h,e)
            if i<len(s.ds): K.append(h); h=s.ds[i](F.pixel_unshuffle(h,2))
        for u,L in zip(s.us,s.U):
            h=torch.cat([F.pixel_shuffle(u(h),2),K.pop()],1)
            for m in L: h=m(h,e)
        return s.o(F.silu(s.n(h)))
class EDM(nn.Module):
    def __init__(s,net): super().__init__(); s.net=net
    def forward(s,x,sig,c):
        q=sig.float()[:,None,None,None]; r=(q*q+1).sqrt()
        with autocast(x.device): f=s.net(x/r,sig.log()/4,*c)
        return x/(r*r)+q/r*f.float()
class Conditions:
    """Inputs of T7b for one week and the way back to mm/day and W/m2."""
    def __init__(s,core,mean,sd,static):
        s.c=core; dev=s.dev=core.dev; s.m=torch.from_numpy(mean[:,:,:720]).half().to(dev); s.sd=torch.from_numpy(sd[:,:,:720]).half().to(dev); s.st=torch.tensor(static[:,:720],dtype=torch.float32,device=dev)
        LA,LO=np.meshgrid(np.deg2rad(89.625-np.arange(180)),np.deg2rad(np.arange(360)+.375),indexing='ij'); s.geo=torch.tensor(np.stack([np.sin(LA),np.cos(LA),np.sin(LO),np.cos(LO)]),dtype=torch.float32,device=dev)
    def up(s,z,n): # 1.5 deg points -> centres of n-cell blocks of the 0.25 deg grid (periodic); n=1: 0.25 deg points
        z=torch.cat([z,z[:,:,-1:]],2); z=torch.cat([z,z[...,:1]],-1); H,W=720//n,1440//n; o=(n-1)/2*.25; la=(torch.arange(H,device=s.dev)*n*.25+o)/90-1; lo=(torch.arange(W,device=s.dev)*n*.25+o)/180-1; return F.grid_sample(z,torch.stack(torch.meshgrid(la,lo,indexing='ij')[::-1],-1)[None].expand(len(z),-1,-1,-1),mode='bilinear',align_corners=True)
    def norms(s,d): # weekly normalisation at any start day (linear between calendar weeks)
        j=np.array([(np.datetime64('1979-01-01')+int(x)).astype('datetime64[D]') for x in d]); doy=(j-j.astype('datetime64[Y]')).astype(int); f=np.minimum(doy/7,51.); w=np.floor(f).astype(int); q=torch.tensor(f-w,dtype=torch.float32,device=s.dev)[:,None,None,None]; return tuple((1-q)*x[w].float()+q*x[(w+1)%52].float() for x in (s.m,s.sd))
    def __call__(s,b,d):
        """b (B,7,41,120,240) daily standardised anomalies of the week that starts on day d -> native conditions, coarse conditions, season, base field, norms"""
        c=s.c; b=b.float(); m,sd=s.norms(d); cl=sum(c.clim(np.asarray(d)+t) for t in range(7))/7; wk=b.mean(1); p=wk[:,[3,4]]*c.sd[[3,4]][:,None,None]+cl[:,[3,4]]; p=s.up(p,1); z=torch.cat([(p[:,:1].clamp_min(0).sqrt()-m[:,:1])/sd[:,:1],(-p[:,1:]-240-m[:,1:])/sd[:,1:]],1).clamp(-12,12)
        co=torch.cat([s.up(torch.cat([b[:,:,DI].flatten(1,2),wk],1),4),s.geo[None].expand(len(b),-1,-1,-1)],1); na=torch.cat([z,m[:,:1]-1.2,m[:,1:]/40,sd[:,:1]*2-1,sd[:,1:]/10-1,s.st[None].expand(len(b),-1,-1,-1)],1); return na,co,c.season(np.asarray(d)+3),z,(m,sd)
    @staticmethod
    def phys(x,m,sd): z=x*sd+m; return torch.cat([z[:,:1].clamp_min(0).square(),z[:,1:]+240],1)
@torch.no_grad()
def sample(edm,c,noise,gen,steps=20,smax=160.,smin=.02,rho=7.,eta=.5):
    """Stochastic multistep sampler; `gen` supplies the noise added between steps and is shared by all maps of one forecast."""
    dev=noise.device; Conv.glob=True; s=(smax**(1/rho)+torch.linspace(0,1,steps,device=dev)*(smin**(1/rho)-smax**(1/rho)))**rho; s=torch.cat([s,s.new_zeros(1)]); x=noise*s[0]; old=None
    for i in range(steps):
        D=edm(x,s[i].expand(len(x)),c); t=s[i+1]
        if t==0: return D
        h=(s[i]/t).log(); d=D
        if old is not None: r=(s[i-1]/s[i]).log()/h; d=(1+1/(2*r))*D-old/(2*r)
        x=(t/s[i])*x-torch.expm1(-h)*d if eta==0 else (t/s[i])*torch.exp(-eta*h)*x-torch.expm1(-(1+eta)*h)*d+t*(-torch.expm1(-2*eta*h)).clamp_min(0).sqrt()*torch.randn(x.shape,device=dev,generator=gen); old=D
