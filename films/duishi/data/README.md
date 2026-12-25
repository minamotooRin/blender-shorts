# 夜景数据

地球的城市灯光来自 NASA Black Marble 2016：Suomi NPP 卫星的 VIIRS 昼夜波段，等距圆柱投影，灰度版。

文件从 NASA 的官方页面下载：<https://science.nasa.gov/earth/earth-observatory/earth-at-night/maps>。选 2016 年的 Grayscale 一栏，保持原文件名，放进本目录。

| 文件名 | 尺寸 | 用途 |
| --- | --- | --- |
| `BlackMarble_2016_3km_gray.jpg` | 13500 × 6750，全球 | 雷暴、气辉、地球，必需 |
| `BlackMarble_2016_D1_gray.jpg` | 21600 × 21600，东亚与西北太平洋分块 | 可选，目前未使用 |

同名的 GeoTIFF 版 `BlackMarble_2016_3km_gray_geo.tif` 也能直接用，精度更高，两者都在时优先用它。

数据放在别处时，用环境变量 `SHORTS_DATA` 指向那个目录。

署名：NASA Earth Observatory / NASA's Goddard Space Flight Center。

本目录里的数据文件不进版本库。
