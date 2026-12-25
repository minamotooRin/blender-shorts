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
  grade.py          统一成像：曝光、光晕、颗粒、胶片曲线
films/<片名>/
  film.json         规格、分镜和每张样张的参数
  render.py         统一入口
  shots/            每段一个脚本
  sims/             引力、气体等模拟
  docs/             分镜表、技术说明、样张
```

## 开始使用

需要 Python 3.13，Blender 以 Python 模块形式安装，不必另装。

```
python -m pip install -r requirements.txt
python films/duishi/render.py --list
python films/duishi/render.py --still 14
```

换到有显卡的机器时，命令不变，只改参数：

```
python films/duishi/render.py --still 14 --res 3840x2160 --samples 256 --device gpu
```

## 约定

- 渲染帧、模拟缓存和 `.blend` 不进版本库，都能由脚本重新生成。缓存默认在各短片的 `cache/`，可用环境变量 `SHORTS_CACHE` 改到别的磁盘。
- 新短片：在 `films/` 下新建文件夹，照 `films/duishi/` 的结构放 `film.json`、`render.py`、`shots/` 和 `docs/`。
- 用到外部数据时，在该短片的 `docs/` 里写明来源和许可。

## 许可

代码以 [MIT](LICENSE) 许可发布。外部数据按各自的许可使用，见各短片的说明。
