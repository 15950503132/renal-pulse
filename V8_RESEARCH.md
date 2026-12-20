# V8 真实录像与运动源定位

本地打开 [报告](v8_results/index.html) 或 [回放](v8_results/review.mp4)。所有数据用于离线研究。真实肾手术视频没有隐藏血管位置真值。使用的模型只预测可见血管，运动拟合返回二维表面运动中心。

## 复现实验

使用本机 super Python、原有 V6 和 V7 缓存、FFmpeg、VIP20K_seg_V2/best.pt 和器械模型。先保留已有结果。以下命令会重建 V8 部分中间文件和报告，锁定的实验输出存在时会沿用。模型、路径或参数改变时应另建实验目录，避免混用。

```powershell
$py = "$HOME\miniconda3\envs\super\python.exe"
& $py v8_inputs.py
& $py v8_run.py
& $py v8_bridge.py
& $py v8_reproduce.py
& $py v8_radial.py
& $py v8_eval.py
& $py v8_check.py
& $py v8_media.py
& $py v8_report.py
& $py -m unittest test_v7 test_v8
```

- v8_inputs.py 使用 V7 同一中心帧的 JPEG 缓存、原帧率重取的中心帧和重新生成的高清注入中心帧。运动检测本身不读取注入信息或动脉标注。inputs.json 记录前 214 个中心帧的来源尺寸与散列值。
- v8_source.py 先按复数小波局部相位选择候选邻域，拟合复数周期位移。v8_radial.py 是查看初轮结果后加入的双侧扩张实验，不参加保守融合。
- v8_refine.center_window(data, center_bgr, vip) 对完整 6 秒缓存和 BGR 中心帧输出中心帧坐标。data 采用 v6_cache.get_case 格式，vip 使用 vip_frames.VIP 实例。结果 paired 为真时表示两种方法满足距离与频率条件，假时保留 V6.1 原候选。坐标以原图左上角为原点。该函数不输出临床风险或血管类别。
- 旧组 A、B、C 采用 V6 半合成试验缓存，频率与幅值定义见 v6_challenge.trials。D 与 F 分别来自 ATLAS 的 V01、V02 时间段。F 与 B 共享源录像。E 的参考跟踪在第 22 帧支持不足，未进入评分。v8_reproduce.py 负责记录这项排除并运行替补组，不修改原实验锁定脚本。
- scores.csv 使用 1080p 原像素坐标。base 为原算法，motion 为局部位移拟合，fused 是 VIP20K 排序实验，paired 为原冻结融合，aligned 为修正像素中心的保守融合，opposed 是 V7 双侧反向运动，radial 为事后拟合。视频使用原生 848 × 480 和中心帧两种首选点的间距。半合成中的 20 像素配对条件在 640 × 360 分析网格上计算，与 1080p 的 60 像素命中判据分开处理。
- 40 组高清输出另经 v8_check.py 从运动场和原中心帧重跑，运行器械排除后的先验排序和位置检查。原始 214 个窗口与新增 10 个窗口的器械重合审计见 gate.json。原生 192 帧回放的预测与器械重合像素数见 tool_overlap.json。
- 报告为当前数据集编写。替换实验或视频时，应更新报告文字、输入配置、窗口和固定统计断言。所有算法共享视频信号，重复窗口不独立。不要把已选片段当成前瞻验证。
