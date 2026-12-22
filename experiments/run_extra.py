"""Experiments that are not in the paper. usage: run_extra.py circ|locality|size|steps ..."""
import sys, os, time, json
from engine import *
from run_main import CFG
KS = [3, 5, 7, 9, 11, 13, 15, 17]


def setup(name):
    ds, ck, sc, eq, cond = CFG[name]
    X, Y = load_data(ds); o = torch.load(f'{W}/out/{name}.pt')
    return X.to(DEV), Y.to(DEV), load_net(ck), load_scales(sc), eq, cond, {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in o.items()}

def by_class(o, n, cond):
    if not cond: return [(None, i) for i in torch.arange(n, device=DEV).split(25)]
    return [(c, torch.where(o['labels'][:n] == c)[0]) for c in range(10) if (o['labels'][:n] == c).any()]

def nearest(out, data):
    """Highest Pearson correlation between each output and any training image: 1 means a verbatim copy."""
    a = out.flatten(1); a = a - a.mean(1, True); a = a / a.norm(dim=1, keepdim=True); best = torch.zeros(len(a), device=DEV)
    for f in data.split(8192):
        b = f.flatten(1); b = b - b.mean(1, True); b = b / b.norm(dim=1, keepdim=True); best = torch.maximum(best, (a @ b.T).max(1)[0])
    return best

def save(tag, r): json.dump(r, open(f'{W}/out/{tag}.json', 'w')); print(tag, 'saved', flush=True)

def circ(nsamp=20):
    """Cosine similarity net vs ELS for every patch size and step, on fresh seeds; then re-run theory with the new scales."""
    name = 'mnist_resnet_circ'; ds, ck, scf, eq, cond = CFG[name]; X = load_data(ds)[0].to(DEV); net = load_net(ck); sc = load_scales(scf); g = torch.Generator().manual_seed(7); n = 50
    seeds = torch.randn(100, 1, 32, 32, generator=torch.Generator().manual_seed(2025)).to(DEV)[:n]  # the seeds of run_main.py
    nets = {f'net{ns}': torch.cat([sample_net(net, z, ns, None) for z in seeds.split(25)]) for ns in (20, 150)}
    x = torch.randn(nsamp, 1, 32, 32, generator=g).to(DEV); cos = torch.zeros(20, len(KS), nsamp)
    for i in range(20, 0, -1):
        t = i / 20; eps = net(torch.full((nsamp,), t, device=DEV), x)
        for j, k in enumerate(KS):
            x0, _ = posterior_mean(x, X[:10000], t, k, 'ELS')  # the official default calibrates on 5000 images
            e = (x - math.sqrt(1 - beta(t)) * x0) / math.sqrt(beta(t))
            cos[i - 1, j] = F.cosine_similarity(e.flatten(1), eps.flatten(1)).cpu()
        x = ddim_step(x, eps, t, (i - 1) / 20); print('circ step', i, [round(v, 4) for v in cos[i - 1].mean(1).tolist()], flush=True)
    best = [int(torch.tensor(KS)[cos[i].argmax(0)].median()) for i in range(20)]
    mono = list(best)
    for i in range(1, 20): mono[i] = max(mono[i], mono[i - 1])
    res = dict(ks=KS, cos=cos.mean(2).tolist(), shipped=sc, recalibrated=best, monotone=mono)
    print('recalibrated', best, 'monotone', mono, flush=True); outs = {}
    for tag, s in (('recalibrated', best), ('monotone', mono)):
        same = [t for t in outs if res[t] == s]
        outs[tag] = outs[same[0]] if same else torch.cat([sample_theory(z, X, s, 'ELS') for z in seeds.split(25)])
        torch.save(outs[tag].cpu(), f'{W}/out/circ_{tag}.pt')
    f = f'{W}/out/{name}.pt'                                    # the shipped scales come from run_main.py
    while not os.path.exists(f): time.sleep(5)
    time.sleep(5); o = torch.load(f, map_location=DEV); assert torch.equal(o['seeds'][:n], seeds); outs['shipped'] = o['els'][:n]
    print('nets agree with run_main.py to', max(float((nets[q] - o[q][:n]).abs().max()) for q in nets), flush=True)
    for tag in outs:
        for q in nets: res[f'r_{tag}_{q}'] = pearson(outs[tag], nets[q]).tolist()
        print(tag, [round(float(np.median(res[f'r_{tag}_{q}'])), 3) for q in nets], flush=True)
    save('circ', res)

def circ_aligned(n=50):
    """Circular MNIST with the windows made to only shrink AND the time offset removed."""
    name = 'mnist_resnet_circ'; X, Y, net, sc, eq, cond, o = setup(name)
    mono = [3, 3, 5, 5, 5, 5, 7, 7, 9, 9, 9, 11, 11, 11, 11, 11, 11, 11, 11, 11]  # printed by circ()
    out = torch.cat([sample_theory(z, X, [3] + mono, eq, start=20) for z in o['seeds'][:n].split(25)])
    res = dict(scales=mono); torch.save(out.cpu(), f'{W}/out/circ_monotone_aligned.pt')
    for q in ('net20', 'net150'):
        res[f'both_{q}'] = pearson(out, o[q][:n]).tolist(); res[f'aligned_{q}'] = pearson(o['els_full'][:n], o[q][:n]).tolist(); res[f'shipped_{q}'] = pearson(o['els'][:n], o[q][:n]).tolist()
    print({k: round(float(np.median(v)), 3) for k, v in res.items() if k != 'scales'}, flush=True); save('circaligned', res)

def locality(name, n=50):
    X, Y, net, sc, eq, cond, o = setup(name); res = dict(ks=[], r=[], copy=[]); keep = {}
    for k in [3, 5, 7, 9, 13, 17, 21, 25, 29, 33, 'calibrated']:
        out = torch.zeros_like(o['seeds'][:n]); cp = torch.zeros(n, device=DEV)
        for c, idx in by_class(o, n, cond):
            d = X[Y == c] if cond else X
            out[idx] = sample_theory(o['seeds'][idx], d, sc if k == 'calibrated' else [k] * 20, 'IS' if k == 33 else eq); cp[idx] = nearest(out[idx], d)
        r = pearson(out, o['net150'][:n]); res['ks'].append(k); res['r'].append(r.tolist()); res['copy'].append(cp.tolist()); keep[str(k)] = out.cpu()
        print(name, 'k', k, f'r={r.median():.3f} copy={cp.median():.3f}', flush=True)
    cp = torch.zeros(n, device=DEV)
    for c, idx in by_class(o, n, cond): cp[idx] = nearest(o['net150'][idx], X[Y == c] if cond else X)
    res['net_copy'] = cp.tolist(); torch.save(keep, f'{W}/out/locality_{name}.pt'); save(f'locality_{name}', res)

def size(name, n=50):
    X, Y, net, sc, eq, cond, o = setup(name); res = dict(N=[], r=[], copy=[], copy_is=[]); keep = {}
    for N in [1, 2, 5, 10, 30, 100, 300, 1000, 3000, 6000]:
        out = torch.zeros_like(o['seeds'][:n]); cp = torch.zeros(n, device=DEV)
        for c, idx in by_class(o, n, cond):
            d = X[Y == c][:N]; out[idx] = sample_theory(o['seeds'][idx], d, sc, eq); cp[idx] = nearest(out[idx], d)
        r = pearson(out, o['net150'][:n]); res['N'].append(min(N, int((Y == 0).sum()))); res['r'].append(r.tolist()); res['copy'].append(cp.tolist()); keep[N] = out.cpu()
        print(name, 'N', N, f'r={r.median():.3f} copy={cp.median():.3f}', flush=True)
    torch.save(keep, f'{W}/out/size_{name}.pt'); save(f'size_{name}', res)

def steps(name, n=30):
    """Theory with a finer time grid; the patch size is read off the calibrated curve at the same t."""
    X, Y, net, sc, eq, cond, o = setup(name); res = {}
    full = [3] + sc                                             # full[i] = scale calibrated for t = i/20
    for ns in (20, 50, 150):
        fine = [full[min(20, max(1, round(i / ns * 20)))] for i in range(ns + 1)]
        out = torch.zeros_like(o['seeds'][:n])
        for c, idx in by_class(o, n, cond): out[idx] = sample_theory(o['seeds'][idx], X[Y == c] if cond else X, fine, eq, nsteps=ns, start=ns)
        res[ns] = {q: pearson(out, o[q][:n]).tolist() for q in ('net20', 'net150')}
        print(name, 'theory steps', ns, {q: round(float(np.median(v)), 3) for q, v in res[ns].items()}, flush=True)
        torch.save(out.cpu(), f'{W}/out/steps{ns}_{name}.pt')
    res['official20'] = {q: pearson(o['els'][:n], o[q][:n]).tolist() for q in ('net20', 'net150')}; save(f'steps_{name}', res)

if __name__ == '__main__':
    for a in sys.argv[1:]:
        f, *r = a.split(':'); t = time.time(); globals()[f](*r); print(a, f'{time.time()-t:.0f}s', flush=True)
