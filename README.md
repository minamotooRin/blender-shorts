# blender-shorts

用代码制作的写实短片合集。每部短片一个文件夹，公用工具放在 `shortkit/`。

| 短片 | 内容 | 状态 |
| --- | --- | --- |
| [对视](films/duishi/) | 从普朗克尺度一路拉远到整个可观测宇宙，6 分 50 秒，1080p，30 帧 | 分镜与样张已定稿，正在搭建各镜头 |

## 目录

```
shortkit/           公用工具
  blender.py        Blender 场景、材质、体积和渲染设置，自动选用显卡
  lumen.py          体积渲染器，同一份代码可在处理器和显卡上运行
  noise.py          带限噪声
  raster.py         正交俯视光栅化
  tix.py            Taichi 着色函数：噪声、细胞噪声、贴图、跨数量级的噪声
  relief.py         正交浮雕渲染：深度、阴影、透光、景深
  silver.py         银盐质感的体积渲染
  lens.py           变焦模糊、点光源、星芒、远方星系、嵌套合成
  stage.py          时间轴与镜头接口
  grade.py          统一成像：曝光、光晕、颗粒、胶片曲线
films/<片名>/
  film.json         唯一时间表：每段的起止帧和画面宽度
  render.py         统一入口
  shots/            每段一个脚本
  sims/             引力、气体等模拟
  docs/             分镜表、技术说明、样张
```

## 开始使用

需要 Python 3.13 和 ffmpeg。Blender 以 Python 模块形式安装，不必另装；版本限在 5.2 以下，因为 5.2 起要求 NVIDIA 驱动 580 以上。

```
python -m pip install -r requirements.txt
python films/duishi/render.py --list                              # 全部镜头、起止时间和帧号
python films/duishi/render.py --prepare                           # 下载数据、跑模拟，只需一次
python films/duishi/render.py --peek jupiter@3.5 --res 960x540    # 看某段第 3.5 秒的一张图
```

渲染全片时，每块显卡开一个进程。它们自动分帧，不会重复；中断后重跑同一条命令就接着渲：

```
for g in 0 1 2 3; do python films/duishi/render.py --frames all --gpu $g & done; wait
python films/duishi/render.py --assemble                          # 交接、统一成像、编码
```

`--res 3840x2160 --fps 120` 改成 4K 120 帧；`--frames` 后面也可以只写几段，如 `moon,sun`。配乐和音效放成 `films/duishi/out/score.wav` 与 `sfx.wav`，合成时自动混入。

指定了显卡却用不上时，脚本会直接报错，不会悄悄退回处理器。只用处理器时写 `--gpu cpu`。

## 约定

- 渲染帧、模拟缓存和 `.blend` 不进版本库，都能由脚本重新生成。缓存默认在各短片的 `cache/`，可用环境变量 `SHORTS_CACHE` 改到别的磁盘。
- 新短片：在 `films/` 下新建文件夹，照 `films/duishi/` 的结构放 `film.json`、`render.py`、`shots/` 和 `docs/`。
- 用到外部数据时，在该短片的 `docs/` 里写明来源和许可。

## 许可

代码以 [MIT](LICENSE) 许可发布。外部数据按各自的许可使用，见各短片的说明。
