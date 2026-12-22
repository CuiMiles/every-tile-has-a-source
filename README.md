# 每块砖都有出处

[An analytic theory of creativity in convolutional diffusion models](https://arxiv.org/abs/2412.20292)（Mason Kamb、Surya Ganguli，ICML 2025）的**非官方**项目页。这是课程作业，与论文作者无关。

**在线访问：<https://cuimiles.github.io/every-tile-has-a-source/>**

![公式拼出的靴子](site/media/boot.jpg)

An unofficial, interactive companion page made as coursework. Not affiliated with the authors.

## 页面里有什么

- **作坊**：在浏览器里实时运行论文的 IS、LS、ELS 三种得分机。训练图可以自己画，成品的每个像素都能查出处。
- **出处查询**：完整 Fashion-MNIST、CIFAR-10 上的 20 步采样轨迹，公式与训练好的网络逐步对照。
- **独立复现**：8 个官方发布的模型，每个 100 份噪声。
- **论文之外的实验**：见页面“论文之外”一节。

## 本地运行

没有构建步骤，也没有第三方依赖：

```bash
python3 -m http.server 8000 -d site
```

然后打开 <http://localhost:8000>。

## 目录

| 路径 | 内容 |
|---|---|
| `site/js/els-core.js` | 浏览器里的解析得分机 |
| `site/js/hero.js` | 开场的 WebGL2 场景 |
| `site/js/lab.js`、`site/js/trace.js`、`site/js/duel.js` | 作坊、出处查询、对比图 |
| `site/js/findings.js`、`site/js/findings-text.js` | 补充实验的图表与说明 |
| `site/data/samples` | 逐步采样轨迹与训练图图集 |
| `site/data/web/stats.json` | 页面用到的全部统计数字 |
| `experiments/` | 复现代码：GPU 引擎、与官方代码的比对、全部实验 |

## 重跑实验

需要一张 NVIDIA 显卡，以及 PyTorch、CuPy、Pillow。把[官方代码](https://github.com/Kambm/convolutional_diffusion)放到 `$ELS_HOME/repo`，数据集放到 `$ELS_HOME/data`，然后：

```bash
cd experiments && mkdir -p $ELS_HOME/out
python check_engine.py                      # 与官方模块逐项比对
python run_main.py 100 fashion_resnet       # 主实验，100 份噪声
python run_extra.py locality:fashion_resnet # 补充实验
python export_stats.py && python export_sweeps.py
```

## 许可与致谢

论文与[官方代码](https://github.com/Kambm/convolutional_diffusion)（MIT）归原作者所有，复现使用了其中发布的权重和尺度文件。数据集为 MNIST、Fashion-MNIST、CIFAR-10。字体为站酷小薇、Marcellus、Alegreya Sans、思源黑体（均为 SIL OFL）。
