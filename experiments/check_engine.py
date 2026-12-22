"""Compare engine.py with the official score modules, and print the shipped scales."""
import sys, glob, os, time, torch
sys.path.insert(0, os.path.join(os.environ.get('ELS_HOME', '/var/tmp/els'), 'repo'))
from engine import *
from utils.idealscore import *
from utils.noise_schedules import cosine_noise_schedule as cns
for f in sorted(glob.glob(f'{W}/repo/files/scales*')):
    print(os.path.basename(f), load_scales(os.path.basename(f)))
for f in sorted(glob.glob(f'{W}/repo/files/backbone*')):
    m = load_net(os.path.basename(f)); print(os.path.basename(f), type(m).__name__, m.backbone.embedding.conditional, type(m.backbone).__name__, sum(p.numel() for p in m.parameters()))
torch.manual_seed(0)
for name in sys.argv[1:]:
    X, Y = load_data(name); data = X[Y == 3][:640]  # multiple of batch_size: official IS/LS/ELS use a per-batch mean, which over-weights a short last batch
    ds = torch.utils.data.TensorDataset(data, torch.zeros(len(data)).long()); data = data.to(DEV)
    x = torch.randn(1, data.shape[1], 32, 32, device=DEV)
    for t, k in ((.95, 17), (.5, 7), (.1, 3)):
        a = math.sqrt(1 - beta(t)); xt = a * data[7:8] + math.sqrt(beta(t)) * x
        for mode, cls in (('IS', IdealScoreModule), ('LS', LocalScoreModule), ('ELS', LocalEquivScoreModule), ('bbELS', LocalEquivBordersScoreModule)):
            off = cls(ds, batch_size=64, schedule=cns)(torch.tensor([t]), xt.clone(), device=DEV, k=k)
            mine, _ = posterior_mean(xt, data, t, k, mode)
            off0 = (xt + beta(t) * off) / a
            print(f'{name} t={t} k={k} {mode:6s} max|dx0|={(off0-mine).abs().max():.2e}  rms={(off0-mine).pow(2).mean().sqrt():.2e}')
