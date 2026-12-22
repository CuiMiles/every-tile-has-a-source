"""Main reproduction: trained networks vs analytic machines on identical noise seeds (paper tables 1 and 2)."""
import sys, time, os
from engine import *
CFG = {  # name: (dataset, checkpoint, scales, equivariant machine, conditional)
 'mnist_resnet':      ('mnist',  'backbone_MNIST_ResNet_zeros.pt', 'scales_MNIST_ResNet_zeros.pt', 'bbELS', False),
 'mnist_unet':        ('mnist',  'backbone_MNIST_UNet_zeros.pt', 'scales_MNIST_UNet_zeros.pt', 'bbELS', False),
 'mnist_resnet_circ': ('mnist',  'backbone_MNIST_ResNet_circular.pt', 'scales_MNIST_ResNet_circular.pt', 'ELS', False),
 'fashion_resnet':    ('fashion','backbone_FashionMNIST_ResNet_zeros_conditional.pt', 'scales_FashionMNIST_ResNet_zeros_conditonal.pt', 'bbELS', True),
 'fashion_unet':      ('fashion','backbone_FashionMNIST_UNet_zeros_conditional.pt', 'scales_FashionMNIST_UNet_zeros_conditonal.pt', 'bbELS', True),
 'cifar_resnet':      ('cifar10','backbone_CIFAR10_ResNet_zeros_conditional.pt', 'scales_CIFAR10_ResNet_zeros_conditional.pt', 'bbELS', True),
 'cifar_unet':        ('cifar10','backbone_CIFAR10_UNet_zeros_conditional.pt', 'scales_CIFAR10_UNet_zeros_conditional.pt', 'bbELS', True),
 'cifar_resnet_circ': ('cifar10','backbone_CIFAR10_ResNet_circular_conditional.pt', 'scales_CIFAR10_ResNet_circular_conditional.pt', 'ELS', True),
}

def report(name, o):
    for net in ('net150', 'net20'):
        line = []
        for th in ('els', 'els_full', 'ls', 'is'):
            if th in o:
                r = pearson(o[th], o[net]); line.append(f'{th}: r={r.median():.3f} r2={(r**2).median():.3f}')
        win = (pearson(o['els'], o[net]) > pearson(o['is'], o[net])).float().mean()
        print(f'{name:18s} {net:6s} ' + ' | '.join(line) + f' | ELS>IS {win:.2f}', flush=True)

if __name__ == '__main__':
    n = int(sys.argv[1]); os.makedirs(f'{W}/out', exist_ok=True)
    for name in sys.argv[2:]:
        ds, ck, sc, eq, cond = CFG[name]; t0 = time.time()
        X, Y = load_data(ds); X = X.to(DEV); Y = Y.to(DEV); net = load_net(ck); scales = load_scales(sc)
        g = torch.Generator().manual_seed(2025)
        seeds = torch.randn(n, X.shape[1], 32, 32, generator=g).to(DEV)
        labels = torch.randint(0, 10, (n,), generator=g).to(DEV) if cond else None
        o = {k: torch.zeros_like(seeds) for k in ('els', 'els_full', 'ls', 'is', 'net20', 'net150')}
        groups = [torch.where(labels == c)[0] for c in range(10)] if cond else list(torch.arange(n, device=DEV).split(25))
        for gi, idx in enumerate(groups):
            if len(idx) == 0: continue
            z = seeds[idx]; data = X[Y == gi] if cond else X; lab = labels[idx] if cond else None
            for ns in (20, 150): o[f'net{ns}'][idx] = sample_net(net, z, ns, lab)
            o['is'][idx] = sample_theory(z, data, scales, 'IS')
            o['ls'][idx] = sample_theory(z, data, scales, 'LS')
            o['els'][idx] = sample_theory(z, data, scales, eq)
            o['els_full'][idx] = sample_theory(z, data, [3] + scales, eq, start=20)  # t=1 start, scale i-1 for step i
            print(f'  {name} group {gi} done {time.time()-t0:.0f}s', flush=True)
        o = {k: v.cpu() for k, v in o.items()}; report(name, o)
        o.update(seeds=seeds.cpu(), labels=labels.cpu() if cond else None, scales=scales)
        torch.save(o, f'{W}/out/{name}.pt')
