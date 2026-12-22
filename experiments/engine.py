"""Analytic score machines (IS / LS / ELS / boundary-broken ELS) with per-pixel provenance.

Re-implementation of Kamb & Ganguli (ICML 2025), eqs. (3)-(10), as batched matrix products.
Checked against the official modules in check_engine.py.
"""
import math, os, gzip, pickle
import numpy as np
import torch
import torch.nn.functional as F

DEV = 'cuda'
W = os.environ.get('ELS_HOME', '/var/tmp/els')  # holds repo/ (official code), data/ and out/


def beta(t):
    """Noise variance 1 - alpha_bar(t); the 'legacy' cosine schedule of the official code."""
    return 1 - math.cos(t / 1.008 * math.pi / 2) ** 2


def load_data(name, root=f'{W}/data'):
    """Training images in [-1, 1], 32x32, same preprocessing as the official get_dataset."""
    if name == 'cifar10':
        xs, ys = [], []
        for i in range(1, 6):
            d = pickle.load(open(f'{root}/cifar-10-batches-py/data_batch_{i}', 'rb'), encoding='bytes')
            xs.append(d[b'data']); ys += d[b'labels']
        x = torch.tensor(np.concatenate(xs)).view(-1, 3, 32, 32).float() / 255
        return x * 2 - 1, torch.tensor(ys)
    import os
    folder = {'mnist': 'MNIST', 'fashion': 'FashionMNIST'}[name]
    cache = f'{root}/{name}_32.pt'
    if os.path.exists(cache):
        return torch.load(cache)
    from PIL import Image
    import torchvision.transforms.functional as TF
    raw = np.frombuffer(open(f'{root}/{folder}/raw/train-images-idx3-ubyte', 'rb').read(), np.uint8, offset=16).reshape(-1, 28, 28)
    y = np.frombuffer(open(f'{root}/{folder}/raw/train-labels-idx1-ubyte', 'rb').read(), np.uint8, offset=8)
    # PIL bilinear resize, as torchvision.transforms.Resize does on PIL input
    x = torch.stack([TF.to_tensor(TF.resize(Image.fromarray(im), [32, 32])) for im in raw])
    out = (x * 2 - 1, torch.tensor(y.copy()).long())
    torch.save(out, cache)
    return out


_SRC = r"""
#define S 8192
#define NT 256
extern "C" __global__ void red(const float* G, const float* qn, const float* pn, const float* cen, int P, int nseg, int c,
                               float ta, float a2, float ib2, float* om, float* od, float* on, int* oi) {
  __shared__ float L[S]; __shared__ float tm[NT]; __shared__ int ti[NT]; __shared__ float ts[NT][4];
  int q = blockIdx.x / nseg, seg = blockIdx.x % nseg, th = threadIdx.x, p0 = seg * S;
  int n = min(S, P - p0); const float* g = G + (size_t)q * P + p0; float m = -3.0e38f; int im = 0;
  for (int i = th; i < n; i += NT) { float v = (ta * g[i] - qn[q] - a2 * pn[p0 + i]) * ib2; L[i] = v; if (v > m) { m = v; im = p0 + i; } }
  tm[th] = m; ti[th] = im; __syncthreads();
  for (int s = NT / 2; s > 0; s >>= 1) { if (th < s && tm[th + s] > tm[th]) { tm[th] = tm[th + s]; ti[th] = ti[th + s]; } __syncthreads(); }
  m = tm[0]; float a[4] = {0, 0, 0, 0};
  for (int i = th; i < n; i += NT) { float w = expf(L[i] - m); a[3] += w; for (int j = 0; j < c; j++) a[j] += w * cen[(size_t)(p0 + i) * c + j]; }
  for (int j = 0; j < 4; j++) ts[th][j] = a[j]; __syncthreads();
  for (int s = NT / 2; s > 0; s >>= 1) { if (th < s) for (int j = 0; j < 4; j++) ts[th][j] += ts[th + s][j]; __syncthreads(); }
  if (th == 0) { int o = q * nseg + seg; om[o] = m; oi[o] = ti[0]; od[o] = ts[0][3]; for (int j = 0; j < c; j++) on[o * c + j] = ts[0][j]; }
}
"""
_K = None


def fused_reduce(q, p, qn, pn, cen, a, b2):
    """max / argmax / softmax-weighted mean over all patches, reading the pair matrix once."""
    global _K
    import cupy as cp
    if _K is None: _K = cp.RawModule(code=_SRC).get_function('red')
    G = q @ p.T; Q, P = G.shape; c = cen.shape[1]; ns = (P + 8191) // 8192
    om = torch.empty(Q, ns, device=DEV); od = torch.empty(Q, ns, device=DEV); on = torch.empty(Q, ns, c, device=DEV)
    oi = torch.empty(Q, ns, dtype=torch.int32, device=DEV); cen = cen.contiguous()
    torch.cuda.current_stream().synchronize(); v = lambda z: cp.from_dlpack(z)
    _K((Q * ns,), (256,), (v(G), v(qn), v(pn), v(cen), cp.int32(P), cp.int32(ns), cp.int32(c), cp.float32(2 * a), cp.float32(a * a),
                          cp.float32(1 / (2 * b2)), v(om), v(od), v(on), v(oi)))
    cp.cuda.get_current_stream().synchronize()
    m, j = om.max(1); s = torch.exp(om - m[:, None])
    return m, (od * s).sum(1), (on * s[..., None]).sum(1), oi.gather(1, j[:, None])[:, 0].long()


class Acc:
    """Streaming softmax-weighted mean of patch centres, plus the arg-max patch."""
    def __init__(s, shape, c):
        s.m = torch.full(shape, -float('inf'), device=DEV)
        s.den = torch.zeros(shape, device=DEV); s.num = torch.zeros((*shape, c), device=DEV)
        s.arg = torch.zeros(shape, dtype=torch.long, device=DEV)

    def add(s, logw, num_fn, ids):
        """logw [Q, P]; num_fn(weights[Q,P]) -> [Q, c]; ids [P] global patch id."""
        top, j = logw.max(1)
        new = torch.maximum(s.m, top)
        shrink = torch.exp(s.m - new)
        w = torch.exp(logw - new[:, None])
        s.den = s.den * shrink + w.sum(1)
        s.num = s.num * shrink[:, None] + num_fn(w)
        s.arg = torch.where(top > s.m, ids[j] if ids.dim() == 1 else ids.gather(1, j[:, None])[:, 0], s.arg)
        s.m = new


    def merge(s, m, den, num, arg):
        new = torch.maximum(s.m, m); A = torch.exp(s.m - new); B = torch.exp(m - new)
        s.den = s.den * A + den * B; s.num = s.num * A[:, None] + num * B[:, None]
        s.arg = torch.where(m > s.m, arg, s.arg); s.m = new


@torch.no_grad()
def posterior_mean(x, data, t, k, mode, chunk=None):
    """E[phi0(x) | local patch] for every pixel.

    x [B,c,32,32], data [N,c,32,32] on DEV. mode: 'IS' | 'LS' | 'ELS' (circular x) | 'bbELS'.
    Returns x0 [B,c,32,32] and provenance id [B,32,32] = image*1024 + row*32 + col.
    """
    B, c, H, _ = x.shape; N = len(data); b2 = beta(t); a = math.sqrt(1 - b2); d = k // 2
    out = torch.zeros_like(x); prov = torch.zeros(B, H, H, dtype=torch.long, device=DEV)
    pos = torch.arange(H * H, device=DEV).view(H, H)

    if mode == 'IS':
        acc = Acc((B,), c * H * H); fx = x.flatten(1); xn = (fx ** 2).sum(1)
        for s in range(0, N, 8192):
            f = data[s:s + 8192].flatten(1)
            lw = -(xn[:, None] - 2 * a * fx @ f.T + a * a * (f ** 2).sum(1)[None]) / (2 * b2)
            acc.add(lw, lambda w: w @ f, torch.arange(s, s + len(f), device=DEV))
        return (acc.num / acc.den[:, None]).view_as(x), acc.arg[:, None, None] * 1024 + pos

    if mode == 'LS' or (mode == 'bbELS' and k >= H):
        acc = Acc((B * H * H,), c); step = chunk or max(1, 6000 // B)
        for s in range(0, N, step):
            f = data[s:s + step]
            diff = ((x[:, None] - a * f[None]) ** 2).sum(2)                       # B,n,H,H
            box = F.avg_pool2d(diff, k, 1, d, count_include_pad=True) * k * k       # zero padded window sum
            lw = (-box / (2 * b2)).permute(0, 2, 3, 1).reshape(-1, len(f))
            v = f.permute(2, 3, 0, 1).reshape(H * H, len(f), c)
            ids = (torch.arange(s, s + len(f), device=DEV)[None] * 1024 + pos.view(-1, 1)).repeat(B, 1)
            acc.add(lw, lambda w: torch.einsum('bpn,pnc->bpc', w.view(B, H * H, -1), v).reshape(-1, c), ids)
        return (acc.num / acc.den[:, None]).view(B, H, H, c).permute(0, 3, 1, 2), acc.arg.view(B, H, H)

    def cut(z):  # all k x k patches [n*loc, c*k*k]; a stride view, since CUDA F.unfold launches one kernel per image
        return z.unfold(2, k, 1).unfold(3, k, 1).permute(0, 2, 3, 1, 4, 5).reshape(-1, c * k * k)

    # --- equivariant machines: every query patch is compared with patches from many locations
    def run(q, rows, cols, get_patch, ids_of, n_loc):
        """q [Q, c*k*k] queries -> acc over all training patches of one boundary class."""
        acc = Acc((len(q),), c); qn = (q ** 2).sum(1)
        step = max(1, int(8e8 / (len(q) * n_loc)))
        step = min(step, max(1, int(3e8 / (n_loc * c * k * k))))
        for s in range(0, N, step):
            p = get_patch(data[s:s + step])                                           # [P, c*k*k]
            cen = p.view(-1, c, k * k)[:, :, k * k // 2]
            m, den, num, j = fused_reduce(q, p, qn, (p ** 2).sum(1), cen, a, b2)
            acc.merge(m, den, num, ids_of(s, min(s + step, N))[j])
        return acc.num / acc.den[:, None], acc.arg

    def interior(f):  # valid patches, ordering [image, location]
        return cut(f)
    inn = pos[d:H - d, d:H - d].reshape(-1)
    def ids_int(s, e):
        return (torch.arange(s, e, device=DEV)[:, None] * 1024 + inn[None]).view(-1)

    if mode == 'ELS':
        q = cut(F.pad(x, (d,) * 4, mode='circular'))
        v, g = run(q, None, None, interior, ids_int, len(inn))
        return v.view(B, H, H, c).permute(0, 3, 1, 2), g.view(B, H, H)

    # bbELS: interior / edges / corners, matched by their overlap with the zero-padded border
    q = cut(x); L = H - 2 * d
    v, g = run(q, None, None, interior, ids_int, len(inn))
    out[:, :, d:H - d, d:H - d] = v.view(B, L, L, c).permute(0, 3, 1, 2); prov[:, d:H - d, d:H - d] = g.view(B, L, L)
    xp, line = F.pad(x, (d,) * 4), torch.arange(d, H - d, device=DEV)
    for r in list(range(d)) + list(range(H - d, H)):
        for vert in (False, True):
            def strip(z, padded=False):
                z = z if padded else F.pad(z, (d,) * 4)
                z = z[:, :, r:r + k, d:H + d] if not vert else z[:, :, d:H + d, r:r + k]
                return cut(z)
            loc = r * 32 + line if not vert else line * 32 + r
            ids = lambda s, e, loc=loc: (torch.arange(s, e, device=DEV)[:, None] * 1024 + loc[None]).view(-1)
            v, g = run(strip(xp, True), None, None, strip, ids, L)
            if not vert:
                out[:, :, r, d:H - d] = v.view(B, L, c).permute(0, 2, 1); prov[:, r, d:H - d] = g.view(B, L)
            else:
                out[:, :, d:H - d, r] = v.view(B, L, c).permute(0, 2, 1); prov[:, d:H - d, r] = g.view(B, L)
    # corners see exactly where they are, so they follow the local (LS) rule
    e = 2 * d
    for rs in (0, 1):
        for cs in (0, 1):
            R = slice(0, e) if rs == 0 else slice(H - e, H); C = slice(0, e) if cs == 0 else slice(H - e, H)
            pad = (d if cs == 0 else 0, 0 if cs == 0 else d, d if rs == 0 else 0, 0 if rs == 0 else d)
            Rk = slice(0, d) if rs == 0 else slice(H - d, H); Ck = slice(0, d) if cs == 0 else slice(H - d, H)
            acc = Acc((B * d * d,), c); step = max(1, int(1.5e8 / (B * k * k * c)))
            for s in range(0, N, step):
                f = data[s:s + step]
                diff = F.pad(((x[:, None, :, R, C] - a * f[None, :, :, R, C]) ** 2).sum(2), pad)
                lw = -F.avg_pool2d(diff, k, 1) * k * k / (2 * b2)
                lw = lw.permute(0, 2, 3, 1).reshape(-1, len(f))
                vv = f[:, :, Rk, Ck].permute(2, 3, 0, 1).reshape(d * d, len(f), c)
                ids = (torch.arange(s, s + len(f), device=DEV)[None] * 1024 + pos[Rk, Ck].reshape(-1, 1)).repeat(B, 1)
                acc.add(lw, lambda w: torch.einsum('bpn,pnc->bpc', w.view(B, d * d, -1), vv).reshape(-1, c), ids)
            out[:, :, Rk, Ck] = (acc.num / acc.den[:, None]).view(B, d, d, c).permute(0, 3, 1, 2)
            prov[:, Rk, Ck] = acc.arg.view(B, d, d)
    return out, prov


def ddim_step(x, eps, t, s):
    """Deterministic DDIM update from time t to s < t."""
    bt, bs = beta(t), beta(s); r = math.sqrt((1 - bs) / (1 - bt))
    return x * r + (math.sqrt(bs) - r * math.sqrt(bt)) * eps


@torch.no_grad()
def sample_theory(x, data, scales, mode, nsteps=20, start=None, trace=False):
    """Official machine loops i = nsteps-1 ... 1 (start=None). start=nsteps gives the full 20 updates."""
    x = x.clone(); tr = []
    for i in range(start or nsteps - 1, 0, -1):
        t = i / nsteps; k = int(scales[min(i, len(scales) - 1)]) if scales is not None else 3
        x0, pv = posterior_mean(x, data, t, k, mode)
        if trace: tr.append(dict(t=t, k=k, x=x.cpu(), x0=x0.cpu(), prov=pv.cpu()))
        eps = (x - math.sqrt(1 - beta(t)) * x0) / math.sqrt(beta(t))
        x = ddim_step(x, eps, t, (i - 1) / nsteps)
    return (x, tr) if trace else x


@torch.no_grad()
def sample_net(model, x, nsteps, label=None, trace=False):
    x = x.clone(); tr = []
    for i in range(nsteps, 0, -1):
        t = i / nsteps
        eps = model(torch.full((len(x),), t, device=DEV), x, label=label)
        if trace: tr.append((x - math.sqrt(beta(t)) * eps) / math.sqrt(1 - beta(t)))
        x = ddim_step(x, eps, t, (i - 1) / nsteps)
    return (x, tr) if trace else x


def load_net(fname):
    import sys; sys.path.insert(0, f'{W}/repo')
    m = torch.load(f'{W}/repo/files/{fname}', map_location=DEV, weights_only=False)
    return m.eval()


def load_scales(fname):
    s = torch.load(f'{W}/repo/files/{fname}', map_location='cpu', weights_only=False)
    return [int(v) for v in s]


def pearson(a, b):
    a = a.flatten(1); b = b.flatten(1); a = a - a.mean(1, True); b = b - b.mean(1, True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
