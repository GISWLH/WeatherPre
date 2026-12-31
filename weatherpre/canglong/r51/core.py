"""Climatology, normalisation and one daily step of CAS-Canglong R5.1. Day 0 = 1979-01-01; grid 1.5 deg, 90N..88.5S, 0..358.5E."""
import numpy as np, torch
from ..hub import autocast
NAMES = ['t2m','d2m','msl','tp','olr','sst','swvl','stl','tcc','u10','v10','slhf','sshf','ssr','str','tsr','siconc'] + \
        [f'{v}{p}' for v in 'ztuv' for p in (200,300,500,700,850)] + ['q500','q700','q850','w500']
IX = {n: i for i, n in enumerate(NAMES)}

def day(s):
    return int((np.datetime64(str(s)[:10]) - np.datetime64('1979-01-01')).astype(int))

class Core:
    def __init__(s, meta, dev='cuda'):
        s.dev = torch.device(dev); assert [str(n) for n in meta['names']] == NAMES
        T = lambda a: torch.tensor(a, dtype=torch.float32, device=s.dev)
        s.sd, s.coef, s.tm = T(meta['sd']), T(meta['coef']), float(meta['tmid'])
        LA, LO = np.meshgrid(np.deg2rad(90 - 1.5 * np.arange(120)), np.deg2rad(1.5 * np.arange(240)), indexing='ij')
        st = meta['static']; st = (st - st.mean((1, 2), keepdims=True)) / (st.std((1, 2), keepdims=True) + 1e-6)
        s.static = T(np.concatenate([st, np.stack([np.sin(LA), np.cos(LA), np.sin(LO), np.cos(LO)])]))
        c = s.clim(np.arange(0, 365, 30) + day('2000-01-01')); s.cm = c.mean((0, 2, 3)); s.cs = c.std((0, 2, 3)); s._lp = {}
    def clim(s, d):
        """Trend + four annual harmonics, fitted on 1979-2016; physical units."""
        d = np.asarray(d, 'f8'); p = 2 * np.pi * d / 365.2425; c = [np.ones_like(d), (d - s.tm) / 3652.425]
        for k in range(1, 5): c += [np.cos(k * p), np.sin(k * p)]
        return torch.einsum('bp,pchw->bchw', torch.tensor(np.stack(c, -1), dtype=torch.float32, device=s.dev), s.coef)
    def season(s, d):
        p = 2 * np.pi * np.asarray(d, 'f8') / 365.2425
        return torch.tensor(np.stack([np.sin(p), np.cos(p), np.sin(2 * p), np.cos(2 * p)], 1), dtype=torch.float32, device=s.dev)
    def step(s, net, x, p, d, z, ts):
        """x day d, p day d-1 (standardised anomalies, B x 41 x 120 x 240), z random numbers -> day d+1"""
        c = (s.clim(d) - s.cm[:, None, None]) / s.cs[:, None, None]
        i = torch.cat([x, p, c, s.static[None].expand(len(x), -1, -1, -1)], 1).contiguous(memory_format=torch.channels_last)
        with autocast(s.dev): o = net(i, s.season(d), z)
        return (x + o.float() * ts[:, None, None]).clamp(-30, 30)
    def lp(s, n, a, b):
        """Low pass by physical wavenumber along longitude and latitude: 1 up to wave a, 0 from wave b."""
        if (a, b) not in s._lp:
            h = lambda k: .5 + .5 * torch.cos(((k - a) / (b - a)).clamp(0, 1) * np.pi)
            c = torch.cos(torch.deg2rad(90 - 1.5 * torch.arange(120, device=s.dev))).clamp_min(.05)
            s._lp[a, b] = (h(torch.arange(121, device=s.dev)[None] / c[:, None]), h(torch.arange(121, device=s.dev).float())[:, None])
        hx, hy = s._lp[a, b]; q = torch.fft.irfft(torch.fft.rfft(n.float(), dim=-1) * hx, n=240, dim=-1)
        return torch.fft.irfft(torch.fft.rfft(torch.cat([q, q.flip(-2)], -2), dim=-2) * hy, n=240, dim=-2)[..., :120, :]
