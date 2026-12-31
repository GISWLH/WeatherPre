"""CAS-Canglong R5.1 daily stepper (DayNet): state of day d and d-1 (41 anomaly channels, 1.5 deg, 120 x 240) -> state of day d+1.
Convolution blocks at 3 deg, global attention at 6 deg with rotary positions (longitude periodic), full-resolution skip. The conditioning vector carries season and, for the ensemble version, 32 random numbers (one draw = one coherent perturbation of the whole map)."""
import math,torch,torch.nn as nn,torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
def pad(x,p): return F.pad(F.pad(x,(p,p,0,0),mode='circular'),(0,0,p,p),mode='replicate')
class Conv(nn.Conv2d):
    def forward(s,x): return super().forward(pad(x,s.kernel_size[0]//2) if s.kernel_size[0]>1 else x)
class RMS(nn.Module):
    def __init__(s,d): super().__init__(); s.g=nn.Parameter(torch.ones(d))
    def forward(s,x): return F.rms_norm(x.float(),(x.shape[-1],)).to(x.dtype)*s.g
class CB(nn.Module): # depthwise 7x7 + channel mixing, channels last inside
    def __init__(s,d,e): super().__init__(); s.w=Conv(d,d,7,groups=d); s.n=RMS(d); s.a=nn.Linear(d,4*d); s.b=nn.Linear(4*d,d); s.e=nn.Linear(e,3*d); nn.init.zeros_(s.e.weight); nn.init.zeros_(s.e.bias); nn.init.zeros_(s.b.weight); nn.init.zeros_(s.b.bias)
    def forward(s,x,e):
        g,t,r=s.e(e)[:,None,None].chunk(3,-1); h=s.n(s.w(x).permute(0,2,3,1))*(1+g)+t; return x+(s.b(F.gelu(s.a(h)))*(1+r)).permute(0,3,1,2)
def rope(H,W,h): # h = head dim; half of the pairs turn with latitude, half with longitude at whole wavenumbers
    n=h//4; la=torch.arange(H)[:,None].expand(H,W).reshape(-1).float(); lo=torch.arange(W)[None].expand(H,W).reshape(-1).float()
    fa=torch.exp(torch.linspace(0,math.log(1/50),n)); k=torch.unique(torch.exp(torch.linspace(0,math.log(W//2),4*n)).round())[:n]; k=torch.cat([k,torch.arange(1,n+1-len(k)).float()]) if len(k)<n else k
    a=torch.cat([la[:,None]*fa,lo[:,None]*k*2*math.pi/W],1); return a.cos(),a.sin()
def turn(x,c,s): a,b=x.chunk(2,-1); return torch.cat([a*c-b*s,a*s+b*c],-1)
class TB(nn.Module):
    def __init__(s,d,e,h=64,drop=0.,path=0.): super().__init__(); s.h=d//h; s.n1=RMS(d); s.n2=RMS(d); s.q=nn.Linear(d,3*d,bias=False); s.o=nn.Linear(d,d); s.a=nn.Linear(d,8*d//3*2); s.b=nn.Linear(8*d//3,d); s.e=nn.Linear(e,6*d); s.drop=drop; s.path=path; s.qn=RMS(h); s.kn=RMS(h); [nn.init.zeros_(z) for z in (s.e.weight,s.e.bias,s.o.weight,s.o.bias,s.b.weight,s.b.bias)]
    def dp(s,x): return x*(torch.rand(len(x),1,1,device=x.device)>=s.path)/(1-s.path) if s.training and s.path>0 else x
    def forward(s,x,e,c,n):
        g,t,r,g2,t2,r2=s.e(e)[:,None].chunk(6,-1); B,N,D=x.shape; q,k,v=s.q(s.n1(x)*(1+g)+t).reshape(B,N,3,s.h,-1).permute(2,0,3,1,4)
        q,k=turn(s.qn(q),c,n).to(v.dtype),turn(s.kn(k),c,n).to(v.dtype); h=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(B,N,D); x=x+s.dp(s.o(h)*(1+r))
        u,w=s.a(s.n2(x)*(1+g2)+t2).chunk(2,-1); return x+s.dp(F.dropout(s.b(F.silu(u)*w),s.drop,s.training)*(1+r2))
class DayNet(nn.Module):
    def __init__(s,C=41,extra=41+2+4,d0=96,d1=256,d2=576,n1=3,n2=10,nz=32,drop=.1,path=.1,ckpt=False,nm=0):
        super().__init__(); s.cfg=dict(C=C,extra=extra,d0=d0,d1=d1,d2=d2,n1=n1,n2=n2,nz=nz,drop=drop,path=path,**(dict(nm=nm) if nm else {})); e=256; s.nm=nm; s.nz=nz; s.ckpt=ckpt
        s.emb=nn.Sequential(nn.Linear(4+nz,e),nn.SiLU(),nn.Linear(e,e)); s.i=Conv(2*C+extra,d0,3); s.d1=nn.Conv2d(4*d0,d1,1); s.a=nn.ModuleList([CB(d1,e) for _ in range(n1)]); s.d2=nn.Conv2d(4*d1,d2,1)
        s.t=nn.ModuleList([TB(d2,e,drop=drop,path=path*i/max(1,n2-1)) for i in range(n2)]); s.u2=nn.Conv2d(d2,4*d1,1); s.m1=nn.Conv2d(2*d1,d1,1); s.b=nn.ModuleList([CB(d1,e) for _ in range(n1)]); s.u1=nn.Conv2d(d1,4*d0,1); s.m0=Conv(2*d0,d0,3); s.o=Conv(d0,C,3); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
        if nm: s.mi=Conv(nm,d1,3); s.ae=nn.Linear(2,e); [nn.init.zeros_(q) for q in (s.mi.weight,s.mi.bias,s.ae.weight,s.ae.bias)] # background of the past weeks at 3 deg and its age; zero at the start, so an older model is unchanged
        c,n=rope(30,60,64); s.register_buffer('rc',c,persistent=False); s.register_buffer('rs',n,persistent=False)
    def r(s,m,*a): return checkpoint(m,*a,use_reentrant=False) if s.ckpt and s.training else m(*a)
    def forward(s,x,sea,z=None,mem=None,age=None):
        """x (B, 2C+extra, 120, 240); sea (B,4); z (B,nz) or None -> increment in units of the daily change"""
        e=s.emb(torch.cat([sea,z if z is not None else sea.new_zeros(len(sea),s.nz)],1)); h0=s.i(x); h1=s.d1(F.pixel_unshuffle(F.gelu(h0),2))
        if s.nm and mem is not None: h1=h1+s.mi(mem); a=age.float()[:,None]; e=e+s.ae(torch.cat([a/42,torch.exp(-a/5)],1))
        for m in s.a: h1=s.r(m,h1,e)
        h=s.d2(F.pixel_unshuffle(h1,2)); B,D,H,W=h.shape; h=h.flatten(2).transpose(1,2)
        for m in s.t: h=s.r(m,h,e,s.rc,s.rs)
        h=F.pixel_shuffle(s.u2(h.transpose(1,2).reshape(B,D,H,W)),2); h=s.m1(torch.cat([h,h1],1))
        for m in s.b: h=s.r(m,h,e)
        return s.o(F.gelu(s.m0(torch.cat([F.pixel_shuffle(s.u1(h),2),h0],1))))
