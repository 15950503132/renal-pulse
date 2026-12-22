# 私有仓库复现说明

仓库提供推理权重、数值实验输入与结果。研究用途限定于离线算法评估。保存数值轨迹不代表已经获得可靠的临床位置标注。

## 不需要视频的复核

使用 Python 3.8 或更高版本，在仓库根目录执行。仅查看归档报告可以直接打开 [v9_results/index.html](v9_results/index.html)。重建图表只需要 Python 标准库。

```powershell
python -m pip install -r requirements-research.txt
python check_models.py
python replay_motion.py
python v9_eval.py
python v9_report.py
python -m unittest test_v9
```

1. check_models.py 校验两份权重和 SegFormer 网络定义的 SHA-256，从本仓库加载，用固定随机输入各运行一次推理。器械模型输出 144 × 256，血管模型输出 180 × 320。GPU 可用时默认使用 CUDA。随机输入只验证可加载与可运行。
2. replay_motion.py 校验 [清单](reproduction/manifest.json)，从 5 份数值包恢复 55 组组织轨迹，重跑 V9 频谱、周期相干检测和走向追踪。逐项检查盲检和同频引导的候选数量、位置、频率、折线及命中判定。允许坐标数值偏差 0.02 个网格像素。成功输出 PASS 55 cases, blind and guided。不同运算库的浮点差异可能影响临界判据。
3. v9_eval.py 从归档预测和模拟目标重新评分，v9_report.py 生成无影像报告。历史 V6.1 和 V8 分数使用已保存的原始预测。覆盖 50 组模拟注入和 5 组零注入。注入位置仅用于评分。
4. test_v9 验证周期、参考心率、配准与计数。某些旧版测试依赖原视频、缓存或桌面环境，缺少输入时应按相应版本说明准备。

## 随仓库提供

| 文件 | 用途 |
|---|---|
| instrument_model/best.pt、instrument.py | 器械排除 U-Net 推理 |
| VIP20K_seg_V2/best.pt、VIP20K_seg_V2/model.py、vip_frames.py | VIP20K SegFormer 可见血管分割 |
| reproduction/motion_A.npz 至 motion_F.npz（A、B、C、D、F） | 通过跟踪质量检查的坐标、残余位移、网格索引、采样频率、压缩的粗网格有效性及器械排除位标记 |
| v9_results/curve_*.json | 已知模拟曲线与注入条件 |
| v8_results/scores.json、v9_results/*.json | 原实验评分和复核数据 |

数值包用 NumPy 只读非对象数组加载。首组保存对应背景轨迹，其余组以同一位置的背景轨迹为基础作无损按位差分。未保存画面、缩略图、逐像素原始分割分数、心电、病例清单或人工训练标注。没有包含 last.pt、早期训练初始化权重、优化器状态、视频和训练集。原始模型权重仅为推理参数。官方 Git 仓库直接保存文件，无需单独安装 Git LFS。

## 运行环境与边界

本次复核在 Windows、Python 3.8.20、PyTorch 1.13.1+cu116、NumPy 1.23.5、OpenCV 4.8.0、SciPy 1.9.1、Pillow 9.5.0、imageio-ffmpeg 0.5.1 上执行。此环境用于记录历史实验。requirements-research.txt 是新环境安装范围，包含较新的 PyTorch 版本，本次未逐个测试所有依赖组合。

以上流程从运动提取之后开始。若要从原始视频重新估计运动、复跑真实录像、重新训练网络，需要自行获得授权的源数据、FFmpeg 和 ffprobe。不要把源视频、训练图像或患者资料提交到仓库。仅在完整本地环境中使用 replay_motion.py --export 重建数值包。早期公开录像的旧代码哈希保存在 public_eval/protocol.json，仓库内模型路径版使用独立的 public_eval/protocol_bundled.json，仅 vip_frames.py 的代码指纹发生变化。
## V10、V11 及公开肾门录像

从仓库根目录运行 `python v10_eval.py`、`python v10_eval.py --renal` 和 `python v11_eval.py dev`，可复核已打包的运动轨迹或已保存预测。V11 的新增模拟结果见 [逐组评分](v11_results/new.csv)，重跑这些模拟需按 [V11 说明](V11_RESEARCH.md) 准备本机原片及缓存。

[公开录像逐窗结果](public_hilum/windows.csv)及三个时段的 JSON 不含影像。演示页使用本机视频与截图。若要重建高清运动缓存，请在有权使用同一版本 1080p 原片的本机环境中，将源文件放到 `public_hilum/index.bin`，并让 `public_hilum/v11_extended.bin` 指向同一完整文件。以下命令在独立副本中执行，会重新生成逐窗结果。原片视频流索引为 1，帧率为 30000/1001。

```powershell
ffprobe -v error -show_entries packet=stream_index,pts_time -of json -o public_hilum/packets.json public_hilum/index.bin
python public_hilum/analyze.py 516 44
python public_hilum/analyze.py 554 21
python public_hilum/analyze.py 628 12
python public_hilum/audit.py
python public_hilum/render.py
python v11_fox.py
python v11_demo.py
```
