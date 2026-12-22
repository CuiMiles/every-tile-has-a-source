"""Sprites for the sweeps: one row per seed, one column per setting."""
import sys, glob, os; from engine import *; from PIL import Image
u8 = lambda x: ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
def sheet(cols, ids, f):
    c = cols[0].shape[1]; A = np.zeros((len(ids) * 32, len(cols) * 32, c), np.uint8)
    for j, x in enumerate(cols):
        for r, i in enumerate(ids): A[r * 32:r * 32 + 32, j * 32:j * 32 + 32] = u8(x[i])
    Image.fromarray(A.squeeze()).save(f'{W}/out/web/{f}.png', optimize=True); print(f, A.shape)
for name, ids in (('fashion_resnet', [42, 49, 24]), ('cifar_resnet', [1, 44, 39])):
    for kind in ('locality', 'size'):
        p = f'{W}/out/{kind}_{name}.pt'
        if os.path.exists(p):
            d = torch.load(p, map_location='cpu'); net = torch.load(f'{W}/out/{name}.pt', map_location='cpu')['net150']
            sheet([v for k, v in d.items() if k != 'calibrated'] + [net], ids, f'{kind}_{name}')
p = f'{W}/out/circ_monotone.pt'
if os.path.exists(p):  # three rows (network, recalibrated windows, windows that only shrink), one column per seed
    o = torch.load(f'{W}/out/mnist_resnet_circ.pt', map_location='cpu'); rows = [o['net150'], torch.load(f'{W}/out/circ_recalibrated.pt', map_location='cpu'), torch.load(p, map_location='cpu')]
    Image.fromarray(np.concatenate([np.concatenate([u8(x[i]) for i in range(10)], 1) for x in rows], 0).squeeze()).save(f'{W}/out/web/circ.png', optimize=True); print('circ')
