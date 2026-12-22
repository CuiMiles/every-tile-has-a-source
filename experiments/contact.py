"""Contact sheet: rows = ELS theory, network (150 steps), ideal score machine."""
import sys; from engine import *; from PIL import Image, ImageDraw
name = sys.argv[1]; o = torch.load(f'{W}/out/{name}.pt', map_location='cpu'); n = 100; s = 3
r = pearson(o['els'], o['net150'])
def im(x): return ((x.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy()
sheet = Image.new('RGB', (25 * 100, 4 * (3 * 98 + 16)), 'white'); dr = ImageDraw.Draw(sheet)
for i in range(n):
    X, Y = (i % 25) * 100, (i // 25) * (3 * 98 + 16); dr.text((X, Y), f'{i} r={r[i]:.2f}', fill='black')
    for j, k in enumerate(('els', 'net150', 'is')):
        a = im(o[k][i]); a = a.repeat(3, 2) if a.shape[2] == 1 else a
        sheet.paste(Image.fromarray(a).resize((96, 96), 0), (X, Y + 14 + j * 98))
sheet.save(f'{W}/out/sheet_{name}.png')
