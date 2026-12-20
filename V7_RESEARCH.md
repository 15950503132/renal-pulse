# V7 真实视频搏动定位复核

本地打开 [研究报告](v7_results/index.html) 或 [原帧率对照](v7_results/kidney_review.mp4)。当前用于离线研究，缺少同步心率、隐藏血管位置真值和可靠的暴露前后映射，不能据此判断组织下是否有动脉。

## 复现

沿用项目 super 环境、已下载的手术录像、ATLAS 原片与逐帧标注、器械模型权重。在 renal_pulse 目录依次执行以下命令。建议在同一 PowerShell 会话执行，视频渲染使用 Windows 微软雅黑。

```powershell
$py = "$HOME\miniconda3\envs\super\python.exe"
& $py v7_collect.py
& $py v7_screen.py
& $py v7_atlas.py
& $py v7_motion.py
& $py v7_cadence.py
& $py v7_trace.py
& $py v7_media.py
& $py v7_report.py
& $py -m unittest test_v7 -v
```

- 首次分析先保存运动场，再对窗口评分。v7_motion.py 不读动脉标签。延迟组的参考帧只用于核查。筛选时使用了标注，属于选定片段回顾分析。
- 采集和运动评分默认沿用 v7_cache 和 v7_results 内现有中间文件。如果更换权重、视频或参数，请先在 v7_collect.py 里将 CACHE 和 OUT 分别改为两处新目录，避免复用旧结果。复测、视频与报告脚本针对当前选出的时间段，换数据后需要重新选片和更新报告模板中的数值断言与文字。
- windows.csv 中 status 是 V6.1 的状态。quiet 表示跟踪通过且 V6.1 无候选，此时 opposed 仍可有输出。spots 是 V6.1 的输出，可能来自融合分支。opposed 是新增的双侧反相位移检测。rank 从 1 开始，每窗每方法最多保存三个候选。
- nominal_s 是模型输入窗中心在原片中的名义时间，所有检测使用前后帧。整片初筛与 ATLAS 坐标为 640 × 360。robot_fat_24_848 的 CSV 坐标为 848 × 480。坐标原点在左上，x 向右，y 向下。频率单位为视频时间内每分钟周期数。原始轨迹在每段 blind.json 的 xy 中。
- lk.json 和 lk.npz 保存独立 LK 算法复测的频谱、坐标和原始轨迹。两种算法使用相同视频和器械掩膜。复测的兴趣区、频带与双算法复核条件均在观察候选后确定，不用于无偏估计临床性能。研究报告里同频点由完整 8 秒的主频选出，未使用生理信号。
- 软件测试验证受控轨迹、整体平移、器械掩膜、重叠时间对齐、存档时间和视频解码。测试通过仅说明这些实现检查通过。
