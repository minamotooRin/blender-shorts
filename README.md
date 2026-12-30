# blender-shorts

用代码制作的写实短片合集。每部短片一个文件夹，公用工具放在 `shortkit/`。

| 短片 | 内容 | 状态 |
| --- | --- | --- |
| [对视](films/duishi/) | 从普朗克尺度一路拉远到整个可观测宇宙，再极速放大回第一帧，5 分 20 秒，1080p，30 帧 | 1080p 30 帧已定稿 |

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
  film.json         唯一时间表：变焦曲线，每段的画面宽度和起止帧
  render.py         统一入口
  shots/            镜头脚本，按尺度从小到大分子目录
  sims/             引力、气体、水流等模拟，结果进缓存
  tools/            取外部数据、刷新时间表和分镜表、逐块查突变
  credits/          片尾与参考文献
  cover/            视频网站用的封面
  assets/  data/    随仓库的素材；要手动下载的数据放这里
  docs/             分镜表、技术说明、数据来源、样张
  archive/          没用上的方案：代码、一张样子、为什么不用
```

## 开始使用

需要 Python 3.13；系统没有 ffmpeg 时，会用 requirements.txt 里 imageio-ffmpeg 自带的那一份。Blender 以 Python 模块形式安装，不必另装；版本限在 5.2 以下，因为 5.2 起要求 NVIDIA 驱动 580 以上。

```
python -m pip install -r requirements.txt
python films/duishi/render.py --list                              # 全部镜头、起止时间和帧号
python films/duishi/render.py --prepare                           # 下载数据、跑模拟，只需一次
python films/duishi/render.py --peek whales@2.5 --res 960x540    # 看某段第 2.5 秒的一张图
```

`--gpu auto` 会看这台机器有几块显卡、空着多少显存和内存、几个核，自己决定开几个进程（显存够就每块卡开几个），哪一段剩得多就去帮哪一段。也可以写明用哪几块，如 `--gpu 1,2,3`；同一块写两遍就开两个进程；`--jobs` 限制最多开几个。中断后重跑同一条命令就接着渲：

```
python films/duishi/render.py --checks --gpu auto                                   # 每段三张检查图，另拼成小样，在 out/peek/
python films/duishi/render.py --frames all --gpu auto --res 960x540 --fps 15        # 低清动态预览
python films/duishi/render.py --assemble --res 960x540 --fps 15                     # 编码，并列出突变的帧
python films/duishi/render.py --frames all --gpu auto                               # 全片 1080p 30 帧
python films/duishi/render.py --assemble                                            # 交接、统一成像、编码
```

合成时每 5 秒切一小段，按核数同时合成、同时编码，最后原样接起来。压好的小段留在 `out/pieces/`，断了重跑只补没压完的；画面或代码改过，相关的小段自动重压。换新版本而想保留旧成片时，用 `--out` 指到另一个目录。

模拟脚本或参数改过之后，`--prepare` 只重算受影响的那几份缓存。每段在单独的进程里渲染，某一段出错会自动重试，不影响后面。

`--res 3840x2160 --fps 120` 改成 4K 120 帧；`--frames` 后面也可以只写几段，如 `moon,sun`。配乐和音效放成 `films/duishi/out/score.wav` 与 `sfx.wav`，合成时自动混入。

指定了显卡却用不上时，脚本会直接报错，不会悄悄退回处理器。只用处理器时写 `--gpu cpu`。

## 约定

- 渲染帧、模拟缓存和 `.blend` 不进版本库，都能由脚本重新生成。缓存默认在各短片的 `cache/`，可用环境变量 `SHORTS_CACHE` 改到别的磁盘。
- 新短片：在 `films/` 下新建文件夹，照 `films/duishi/` 的结构放 `film.json`、`render.py`、`shots/` 和 `docs/`；放弃的方案移进 `archive/`，不留在 `shots/` 里。
- 用到外部数据时，在该短片的 `docs/` 里写明来源和许可。

## 许可

代码以 [MIT](LICENSE) 许可发布。外部数据按各自的许可使用，见各短片的说明。
