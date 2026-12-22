"""Full 20-step traces with provenance for the samples shown on the page.
<id>.bin: per step (t = 1 ... 0.05): x, x0 theory, x0 network [32*32*c uint8 each], source index, source position [1024 uint16 each]
<id>.webp: atlas of every training image referenced, 64 per row (lossless for grey, quality 88 for colour)."""
import sys, os, json; from engine import *; from run_main import CFG; from PIL import Image
name, ids = sys.argv[1], [int(v) for v in sys.argv[2].split(',')]
ds, ck, sc, eq, cond = CFG[name]; X, Y = load_data(ds); X = X.to(DEV); Y = Y.to(DEV); net = load_net(ck); sc = load_scales(sc)
o = torch.load(f'{W}/out/{name}.pt'); out = f'{W}/out/samples'; os.makedirs(out, exist_ok=True)
u8 = lambda x, r=1.: ((x / r).clamp(-1, 1) * 127.5 + 127.5).round().byte().cpu()
hwc = lambda x: x.permute(1, 2, 0).numpy()
for i in ids:
    z = o['seeds'][i:i + 1].to(DEV); lab = o['labels'][i:i + 1].to(DEV) if cond else None
    glob = torch.where(Y == lab)[0] if cond else torch.arange(len(X), device=DEV); data = X[glob]
    x, tr = sample_theory(z, data, [3] + sc, eq, start=20, trace=True); nx, nt = sample_net(net, z, 20, lab, trace=True)
    n150 = o['net150'][i:i + 1].to(DEV); ideal = o['is'][i:i + 1].to(DEV)
    uniq, inv = torch.unique(torch.stack([s['prov'][0] // 1024 for s in tr]), return_inverse=True)
    assert len(uniq) < 65536
    a = x.flatten(1) - x.mean(); corr = torch.cat([pearson(x.expand(len(f), -1, -1, -1), f) for f in data.split(4096)]); near = int(corr.argmax())
    sid = f'{name}_{i}'; buf = b''
    for s, step in enumerate(tr):
        for im in (u8(step['x'][0], 3.), u8(step['x0'][0]), u8(nt[s][0])): buf += hwc(im).tobytes()
        buf += inv[s].numpy().astype('<u2').tobytes() + (step['prov'][0] % 1024).numpy().astype('<u2').tobytes()
    open(f'{out}/{sid}.bin', 'wb').write(buf)
    src = data[uniq.to(DEV)]; c = src.shape[1]; rows = -(-len(src) // 64); A = np.zeros((rows * 32, 64 * 32, c), np.uint8)
    for j, im in enumerate(u8(src)): A[j // 64 * 32:j // 64 * 32 + 32, j % 64 * 32:j % 64 * 32 + 32] = hwc(im)
    Image.fromarray(A.squeeze()).save(f'{out}/{sid}.webp', **(dict(quality=88, method=6) if c == 3 else dict(lossless=True, method=6)))
    last = tr[-1]; pr = last['prov'][0]
    meta = dict(id=sid, dataset=ds, channels=c, label=int(lab) if cond else None, k=[s['k'] for s in tr], t=[s['t'] for s in tr], sources=len(uniq),
        final_sources=int((pr // 1024).unique().numel()), sources_per_step=[int((s['prov'][0] // 1024).unique().numel()) for s in tr],
        r_net150=pearson(x, n150).item(), r_net20=pearson(x, nx).item(), r_is_net150=pearson(ideal, n150).item(), copy=corr[near].item(),
        dataset_index=glob[uniq.to(DEV)].tolist(), final=u8(x[0]).permute(1, 2, 0).flatten().tolist(), net=u8(n150[0]).permute(1, 2, 0).flatten().tolist(),
        ideal=u8(ideal[0]).permute(1, 2, 0).flatten().tolist(), nearest=u8(data[near]).permute(1, 2, 0).flatten().tolist())
    json.dump(meta, open(f'{out}/{sid}.json', 'w')); print(sid, len(uniq), 'sources', meta['sources_per_step'], f"r={meta['r_net150']:.3f} copy={meta['copy']:.3f}", flush=True)
