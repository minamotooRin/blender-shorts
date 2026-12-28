# 外部数据

除一张注明作者的照片外，全部来自官方公开来源。除夜景图要手动下载一次外，其余由脚本自动取得，`python films/duishi/render.py --prepare` 会按需调用。

| 数据 | 用在 | 来源与许可 | 取得方式 |
| --- | --- | --- | --- |
| Black Marble 2016 夜景 | 雷暴、气辉、地球 | NASA Earth Observatory / GSFC，公有领域 | 手动下载，见 [data/README.md](../data/README.md) |
| Blue Marble Next Generation、晕渲地形图 | 地球的陆地与海洋 | NASA；Tom Patterson。公有领域 | 随 `basemap-data`（LGPL-3.0）安装 |
| 水星影像、彩色影像、高程 | 水星 | NASA MESSENGER / USGS 天体地质中心，公有领域 | `tools/fetch_maps.py` |
| 月球 LROC 广角影像、LOLA 高程 | 月球 | NASA LRO / USGS，公有领域 | 同上 |
| 火星海盗号彩色影像、MOLA 高程 | 火星 | NASA / USGS，公有领域 | 同上 |
| 冥王星、冥卫一影像与高程 | 柯伊伯带 | NASA New Horizons / USGS，公有领域 | 同上 |
| 灶神星、谷神星 | 小行星带 | NASA Dawn、DLR / USGS，公有领域 | 同上 |
| 木卫一至木卫四、土卫二、海卫一 | 木星、土星、海王星 | NASA Voyager、Galileo、Cassini / USGS，公有领域 | 同上 |
| 父岛、兄岛、南岛的 1 米与 10 米高程，空中写真，道路、水面与建筑 | 父岛 | [出典：国土地理院](https://maps.gsi.go.jp/development/ichiran.html)（地理院タイル：標高タイル、全国最新写真、ベクトルタイル），按[国土地理院コンテンツ利用規約](https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html)加工して作成。其[手续说明](https://www.gsi.go.jp/common/000223838.pdf)写明用于电视节目和视频发布不用申请，须注明出处 | `tools/fetch_island.py` |
| 父岛周围的浅水与礁石 | 父岛 | Sentinel-2 L2A，contains modified Copernicus Sentinel data | 同上 |
| 小笠原群岛其余各岛与海底地形 | 父岛、海的纹理 | AWS 开放数据 Terrain Tiles（陆地主要为 SRTM，海底为 ETOPO1），[署名说明](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) | `tools/fetch_terrain.py` |
| 木星全球图 PIA07782（可选） | 木星 | NASA / JPL / Space Science Institute | 手动放到 `data/jupiter_PIA07782.jpg`；没有就用流场模拟 |
| 灰鲸眼周的斑驳与皮纹 | 鲸眼、水中的侧脸、母与子 | 由 Charlie Stinchcomb 的照片 [Extremely Close Wild Gray Whale Head (Magdalena Bay, MX)](https://www.flickr.com/photos/47000103@N05/6531091491/) 改制，[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)，须署名 | 随仓库，见 [assets/README.md](../assets/README.md) |
| 星系团的位置与红移 | 银河系以外各段 | HIFLUGCS 星系团表（Reiprich 与 Böhringer 2002）等公开论文，数值抄在 `sims/nearby.py` 里，文献见片尾 | 随仓库 |
| 行星位置 | 太阳系各段 | `astropy` 内置星历 | 随软件包安装 |

行星影像原文件共约 30 GB，脚本按行读取、逐块求平均，落盘约 4 GB，都在缓存目录，不进版本库。
