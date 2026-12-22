"""Keep only the characters the page uses. usage: subset_fonts.py <font dir> <text file> <out dir>"""
import sys; from fontTools import subset
F, T, O = sys.argv[1:]; chars = set(open(T, encoding='utf8').read()) | {chr(c) for c in range(32, 127)} | set('–—‘’“”…×−√')
for src, dst in (('Marcellus-Regular.ttf', 'marcellus'), ('AlegreyaSans-Regular.ttf', 'alegreyasans'), ('AlegreyaSans-Bold.ttf', 'alegreyasans-bold')):
    o = subset.Options(); o.flavor = 'woff'; o.layout_features = ['*']; f = subset.load_font(f'{F}/{src}', o); s = subset.Subsetter(o)
    keep = [c for c in chars if ord(c) < 0x2300]
    s.populate(text=''.join(keep)); s.subset(f); subset.save_font(f, f'{O}/{dst}.woff', o)
