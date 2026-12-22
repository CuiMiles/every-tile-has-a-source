"""Sprites (100 columns x 4 rows: theory, theory time-aligned, network 150 steps, ideal machine) and all statistics for the page."""
import json, os, glob; from engine import *; from run_main import CFG; from PIL import Image
PAPER = {  # tables 1 (150 network steps) and 2 (20 steps): ELS, LS, IS, as printed
 'mnist_unet': ((.89,.88,.70),(.84,.83,.69)), 'cifar_unet': ((.90,.87,.41),(.82,.80,.39)), 'fashion_unet': ((.93,.93,.80),(.91,.91,.80)),
 'mnist_resnet': ((.94,.82,.61),(.94,.84,.62)), 'mnist_resnet_circ': ((.77,.36,.15),(.73,.33,.14)), 'cifar_resnet': ((.95,.90,.42),(.90,.86,.43)),
 'cifar_resnet_circ': ((.94,.83,.35),(.90,.80,.36)), 'fashion_resnet': ((.94,.88,.68),(.90,.88,.74))}
med = lambda v: round(float(np.median(np.asarray(v))), 4); res = {}
os.makedirs(f'{W}/out/web', exist_ok=True)
for name in CFG:
    f = f'{W}/out/{name}.pt'
    if not os.path.exists(f): continue
    o = torch.load(f, map_location='cpu'); d = dict(paper=PAPER[name], scales=o['scales'], labels=o['labels'].tolist() if o['labels'] is not None else None)
    for net in ('net150', 'net20'):
        for th in ('els', 'els_full', 'ls', 'is'):
            r = pearson(o[th], o[net]); d[f'{th}_{net}'] = dict(r=med(r), r2=med(r ** 2), all=[round(v, 4) for v in r.tolist()])
        d[f'win_{net}'] = float((pearson(o['els'], o[net]) > pearson(o['is'], o[net])).float().mean())
    d['net20_net150'] = med(pearson(o['net20'], o['net150']))
    c = o['els'].shape[1]; A = np.zeros((4 * 32, 100 * 32, c), np.uint8)
    for j, k in enumerate(('els', 'els_full', 'net150', 'is')):
        for i in range(100): A[j * 32:j * 32 + 32, i * 32:i * 32 + 32] = ((o[k][i].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    Image.fromarray(A.squeeze()).save(f'{W}/out/web/{name}.png', optimize=True); res[name] = d
extra = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f'{W}/out/*.json')}
json.dump(dict(main=res, extra=extra), open(f'{W}/out/web/stats.json', 'w')); print(list(res), list(extra))
