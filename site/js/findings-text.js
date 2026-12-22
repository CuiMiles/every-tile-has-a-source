// Text and charts of the "beyond the paper" section. A block is skipped while its data is missing.
export function build(root, stats, { line, dumbbell, models, strip, med, L, el, SERIES }) {
  const X = stats.extra, f = (v, d = 2) => v.toFixed(d), meds = a => a.map(med);
  root.replaceChildren(el('h2', { textContent: L('论文之外，我多做了几个实验', 'Beyond the paper: extra experiments'), style: 'margin-bottom:2.5rem' }));
  const block = (title, paras, draw) => { const box = el('div', { className: 'chart' }), t = el('div', {}, el('h3', { textContent: title }), ...paras.map(p => { const e = el('p'); e.innerHTML = p; return e; })), a = el('article', { className: 'finding' }, t, box); root.append(a); draw(box); };
  const ms = models(stats);

  const cr = stats.main.cifar_resnet;
  block(L('论文里的 r²，其实是 r', 'The paper’s r² is actually r'), [
    L('论文用 r² 衡量公式和网络有多像。我重跑后发现，印在表里的数和皮尔逊相关系数 r 对得上，和 r² 对不上。', 'The paper measures agreement with r². In my runs, the printed numbers match Pearson’s r, not its square.'),
    L('官方评测脚本 <code>eval_script.py</code> 印证了这一点：它把两张图减去均值、归一化，然后直接求点积，得到的就是 r，坐标轴却标成了 r²。', 'The official <code>eval_script.py</code> agrees: it subtracts the mean, normalises both images and takes their dot product. That is r, yet the axis is labelled r².'),
    L(`结论的方向不变，公式仍然远胜背诵机。但“解释了 95% 的方差”这种读法不成立，CIFAR-10 ResNet 上应当是 ${f(cr.els_net150.r2 * 100, 0)}%。本页一律标注 r。`, `The conclusion stands, and the formula still beats the memoriser by a wide margin. But 0.95 should not be read as 95% of variance explained; for the CIFAR-10 ResNet it is ${f(cr.els_net150.r2 * 100, 0)}%. This page always says r.`)
  ], b => dumbbell(b, { rows: ms.map(([n, d]) => [n, d.els_net150.r2, d.els_net150.r, d.paper[0][0]]), marks: [{ name: L('复现的 r²', 'My r²'), color: SERIES[1] }, { name: L('复现的 r', 'My r'), color: SERIES[0] }, { name: L('论文印的“r²”', 'The paper’s “r²”'), color: '#fff', bar: true }], lo: .5, ticks: [.5, .6, .7, .8, .9, 1] }));

  const lo = X.locality_fashion_resnet;
  if (lo) {
    const n = lo.ks.length - 1, r = meds(lo.r), c = meds(lo.copy), best = r.slice(0, n).indexOf(Math.max(...r.slice(0, n))), k = lo.ks[best], whole = L('整图', 'all'), xs = lo.ks.slice(0, n).map(v => v === 33 ? whole : v);
    block(L('窗口越大，抄得越狠', 'The wider the window, the more it copies'), [
      L('论文让窗口随去噪逐步缩小。我把窗口固定在一个大小，从 3×3 试到整张图，其他条件不变，看成品怎么变。', 'The paper shrinks the window as denoising proceeds. I fixed it at one size instead, from 3×3 up to the whole image, and kept everything else the same.'),
      L(`成品和最像的那张训练图的相关系数从 ${f(c[0])} 一路升到 ${f(c[n - 1])}，也就是从乱拼变成原样照抄。和真实网络的吻合度则先升后降，在 ${k}×${k} 时最高，为 ${f(r[best])}。`, `Similarity to the closest training image climbs from ${f(c[0])} to ${f(c[n - 1])}, from scrambled to an exact copy. Agreement with the real network rises and then falls, peaking at ${f(r[best])} for ${k}×${k}.`),
      L(`逐步缩小的窗口能到 ${f(r[n])}，任何固定窗口都追不上。真实网络自己的照抄程度是 ${f(med(lo.net_copy))}，落在两头之间。`, `The shrinking window reaches ${f(r[n])}, which no fixed window matches. The network’s own similarity to its closest training image is ${f(med(lo.net_copy))}, between the two extremes.`)
    ], b => { line(b, { x: xs, series: [{ name: L('和网络的相关系数', 'Correlation with the network'), color: SERIES[0], y: r.slice(0, n) }, { name: L('和最像的训练图的相关系数', 'Correlation with the closest training image'), color: SERIES[1], y: c.slice(0, n) }], yDomain: [.2, 1], yTicks: [.2, .4, .6, .8, 1], xTitle: L('固定的窗口边长', 'Fixed window size'), yTitle: L('相关系数 r（50 份噪声的中位数）', 'Correlation r (median of 50 seeds)') }); strip(b, 'data/web/locality_fashion_resnet.png', n + 1, 3, [...xs, L('网络', 'Net')]); });
  }

  const sf = X.size_fashion_resnet, sc = X.size_cifar_resnet;
  if (sf && sc) {
    const rf = meds(sf.r), rc = meds(sc.r), at = n => sf.N.indexOf(n), end = sf.N.length - 1, xs = sf.N.map((v, i) => i === end ? L('全部', 'all') : v >= 1000 ? v / 1000 + 'k' : v);
    block(L('每类 100 张图就差不多够了', 'A hundred images per class are nearly enough'), [
      L('训练图是公式的全部知识。我只给它每类前 N 张，再和看过全部训练图的 ResNet 比较。', 'Training images are all the formula knows. I gave it only the first N per class, then compared it with a ResNet trained on all of them.'),
      L(`每类 100 张时，吻合度在 Fashion-MNIST 上是 ${f(rf[at(100)])}，在 CIFAR-10 上是 ${f(rc[at(100)])}；用上全部训练图，${f(rf[end]) === f(rc[end]) ? `两边也都只到 ${f(rf[end])}` : `也只到 ${f(rf[end])} 和 ${f(rc[end])}`}。`, `With 100 per class, agreement is ${f(rf[at(100)])} on Fashion-MNIST and ${f(rc[at(100)])} on CIFAR-10. Using every image only brings ${f(rf[end]) === f(rc[end]) ? `both to ${f(rf[end])}` : `them to ${f(rf[end])} and ${f(rc[end])}`}.`),
      L('我的理解是，小块比整图常见得多：换一批图，边缘、色块和纹理还是那些。所以网络学到的更像一套通用零件，而不是某些具体的图。', 'My reading is that patches recur far more than whole images do. Swap the images and the edges, flat areas and textures stay much the same, so the network seems to learn a common stock of parts rather than particular pictures.')
    ], b => { line(b, { x: xs, series: [{ name: 'Fashion-MNIST', color: SERIES[0], y: rf }, { name: 'CIFAR-10', color: SERIES[1], y: rc }], yDomain: [.4, 1], yTicks: [.4, .6, .8, 1], xTitle: L('公式能用的训练图，每类张数', 'Training images per class given to the formula'), yTitle: L('和网络的相关系数 r（50 份噪声的中位数）', 'Correlation r with the network (median of 50 seeds)') }); strip(b, 'data/web/size_cifar_resnet.png', end + 2, 3, [...xs, L('网络', 'Net')]); });
  }

  const diff = ms.map(([n, d]) => [n, d.els_net150.r, d.els_full_net150.r, d.els_full_net150.r - d.els_net150.r]).sort((a, b) => b[3] - a[3]), up = diff.filter(d => d[3] > .005), down = diff.filter(d => d[3] < -.005), top = diff[0];
  block(L('官方循环错开了一步', 'The official loop is off by one step'), [
    L('读官方代码时我注意到，理论采样从 t=0.95 开始，网络从 t=1 开始，标定好的窗口表也跟着错了一格。我把两边对齐，其他不动，重跑了一遍。', 'Reading the official code, I noticed that the theory starts sampling at t=0.95 while the network starts at t=1, which also shifts the calibrated window table by one entry. I aligned the two, changed nothing else, and ran it again.'),
    L(`${ms.length} 个模型里，${up.length} 个更吻合了，提升最大的是 ${top[0]}，从 ${f(top[1])} 到 ${f(top[2])}；${ms.length - up.length - down.length} 个基本不变，${down.length} 个略降。`, `Of ${ms.length} models, ${up.length} agree better, most of all ${top[0]}, from ${f(top[1])} to ${f(top[2])}; ${ms.length - up.length - down.length} barely change and ${down.length} drop slightly.`),
    L(`所以这一步的错位不影响论文的结论，我也不确定作者是不是有意为之。但复现时值得留意：同一个公式只差一步，相关系数就可能差出 ${f(Math.max(...diff.map(d => Math.abs(d[3]))))}。`, `So the offset does not change the paper’s conclusion, and I cannot tell whether it was intended. It is still worth knowing when reproducing the work: one step of offset can move the correlation by as much as ${f(Math.max(...diff.map(d => Math.abs(d[3]))))}.`)
  ], b => dumbbell(b, { rows: ms.map(([n, d]) => [n, d.els_net150.r, d.els_full_net150.r]), marks: [{ name: L('官方循环', 'Official loop'), color: SERIES[1] }, { name: L('对齐后', 'Aligned'), color: SERIES[0] }], lo: .7, ticks: [.7, .8, .9, 1] }));

  const ci = X.circ, ca = X.circaligned;
  if (ci && ca) {
    const flip = a => [...a].reverse(), was = med(ci.r_recalibrated_net150), mono = med(ci.r_monotone_net150), fixed = med(ca.aligned_net150), low = Math.min(...ci.cos[19]);
    block(L('一个猜错的假设', 'A guess that turned out wrong'), [
      L(`论文里 MNIST 环形模型只有 ${f(stats.main.mnist_resnet_circ.paper[0][0])}，明显低于其他模型，原因没有解释。我注意到它的窗口表很怪：别的模型一路缩小，它却先变大再变小。`, `In the paper, the circular MNIST model scores only ${f(stats.main.mnist_resnet_circ.paper[0][0])}, well below the rest, with no explanation. I noticed that its window table looks odd: every other model only shrinks its window, while this one grows first.`),
      L(`我猜是标定失灵。噪声最大的那一步，8 种窗口和网络的余弦相似度都超过 ${Math.floor(low * 1e4) / 1e4}，几乎分不出高低。我重做了一遍标定，窗口照样先变大再变小，便把开头几步改成只缩不增。`, `I guessed that calibration had failed. At the noisiest step, all eight window sizes match the network with a cosine similarity above ${Math.floor(low * 1e4) / 1e4}, almost a tie. I calibrated again, got the same odd shape, and then changed the first steps so that the window only shrinks.`),
      L(`结果更差了，同样 50 份噪声，吻合度从 ${f(was)} 掉到 ${f(mono)}。看来怪表没有错，这个网络一开始就只看很小一片。真正有用的是上面的时间对齐，它把吻合度提到了 ${f(fixed)}。`, `It got worse. On the same 50 seeds, agreement fell from ${f(was)} to ${f(mono)}. The odd table seems to be right, and this network does look at a very small area at the start. What did help is the time alignment above, which raises agreement to ${f(fixed)}.`)
    ], b => { line(b, { x: ci.shipped.map((_, i) => i + 1), series: [{ name: L('重新标定', 'Calibrated again'), color: SERIES[1], y: flip(ci.recalibrated) }, { name: L('只缩不增', 'Only shrinking'), color: SERIES[0], y: flip(ci.monotone) }], yDomain: [0, 12], yTicks: [0, 3, 6, 9, 12], digits: 0, xEvery: 3, xTitle: L('去噪步', 'Denoising step'), yTitle: L('窗口边长', 'Window size') }); strip(b, 'data/web/circ.png', 10, 3, []); b.append(el('p', { className: 'hint', textContent: L('10 份噪声的成品。自上而下：网络、重新标定、只缩不增。', 'Results for 10 seeds. From top to bottom: the network, the recalibrated windows, windows that only shrink.') })); });
  }
}
