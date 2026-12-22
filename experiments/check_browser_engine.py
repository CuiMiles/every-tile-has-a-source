import json, sys; from engine import *
j = json.load(open(sys.argv[1])); T = torch.tensor(j['train'], device=DEV).view(-1, 1, 32, 32)
for c in j['cases']:
    x0, pv = posterior_mean(torch.tensor(c['x'], device=DEV).view(1, 1, 32, 32), T, c['t'], c['P'], c['mode'])
    print(c['mode'], c['P'], f"max|dx0|={(x0.flatten().cpu()-torch.tensor(c['x0'])).abs().max():.1e}", 'same provenance', f"{(pv.flatten().cpu()==torch.tensor(c['prov'])).float().mean():.4f}")
f = sample_theory(torch.tensor(j['noise'], device=DEV).view(1, 1, 32, 32), T, [3] + j['sc'], 'ELS', start=20)
print('full run max diff', f"{(f.flatten().cpu()-torch.tensor(j['final'])).abs().max():.1e}")
