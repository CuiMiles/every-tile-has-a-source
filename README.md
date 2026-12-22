# Every tile has a source

An **unofficial** project page for [An analytic theory of creativity in convolutional diffusion models](https://arxiv.org/abs/2412.20292) by Mason Kamb and Surya Ganguli (ICML 2025). Made as coursework, not affiliated with the authors.

**Live page: <https://cuimiles.github.io/every-tile-has-a-source/>**

![A boot set by the paper's formula, one tile per pixel](site/media/boot.jpg)

## What is on the page

- **The workshop** runs the paper's three score machines (IS, LS, ELS) live in the browser. Draw your own training images, then trace every pixel of the result to its source.
- **Look up the sources** steps through 20-step sampling runs on the full Fashion-MNIST and CIFAR-10, with the formula next to a trained network.
- **An independent reproduction** covers eight released models with 100 noise seeds each.
- **Extra experiments** that are not in the paper are in the section "Beyond the paper".

## Run it locally

There is no build step and no third-party dependency:

```bash
python3 -m http.server 8000 -d site
```

Then open <http://localhost:8000>.

## Layout

| Path | Contents |
|---|---|
| `site/js/els-core.js` | The analytic score machines, in the browser |
| `site/js/hero.js` | The WebGL2 opening scene |
| `site/js/lab.js`, `site/js/trace.js`, `site/js/duel.js` | Workshop, source lookup, comparison plot |
| `site/js/findings.js`, `site/js/findings-text.js` | Charts and text of the extra experiments |
| `site/data/samples` | Step-by-step sampling runs and atlases of training images |
| `site/data/web/stats.json` | Every statistic the page uses |
| `experiments/` | Reproduction code: GPU engine, checks against the official code, all experiments |

## Rerun the experiments

You need an NVIDIA GPU with PyTorch, CuPy and Pillow. Put the [official code](https://github.com/Kambm/convolutional_diffusion) in `$ELS_HOME/repo` and the datasets in `$ELS_HOME/data`, then:

```bash
cd experiments && mkdir -p $ELS_HOME/out
python check_engine.py fashion cifar10      # compare with the official modules
python run_main.py 100 fashion_resnet       # main experiment, 100 seeds
python run_extra.py locality:fashion_resnet # extra experiments
python export_stats.py && python export_sweeps.py
```

## Licences and credits

The paper and the [official code](https://github.com/Kambm/convolutional_diffusion) (MIT) belong to their authors; the reproduction uses the weights and scale files released there. Datasets: MNIST, Fashion-MNIST, CIFAR-10. Fonts: Marcellus and Alegreya Sans, both under the SIL OFL.
