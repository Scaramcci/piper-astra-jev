# Piper-X 本地环境与离线检查

2026-12-14，Ubuntu 26.04.1 x86_64。起点为 `Scaramcci/piper-astra-jev` 的 `main` 分支，提交 `10d671e01d467475084033e7af9f6595886ab7b3`。本轮范围是 Notebook 01 的软件环境。没有使用 API 密钥、上传图片或启动机械臂。

## 本机实测

- 驱动 595.99.02，RTX 4090 Laptop 16376 MiB，驱动显示 CUDA 13.2，PyTorch 2.11.0+cu130 使用 CUDA 13.0。Python 3.12.14，torchvision 0.26.0，Transformers 5.5.4，MuJoCo 4.1.0，OpenCV 5.1.0.95，pyrealsense2 2.59.2.11152，piper_sdk 0.6.2，piper_control 1.5.0，JupyterLab 4.6.7。
- `pip check`、依赖导入、CUDA 矩阵乘和 torchvision NMS 通过。项目内核 `RUA (Python 3.12)` 实际启动，确认使用本目录解释器且 CUDA 可用，随后关闭。可通过 `unset PYTHONPATH && .venv/bin/python -m jupyterlab` 启动工作区。
- MuJoCo 加载 PiPER MJCF 的 82 个网格，模拟工具点平移 5 mm 后反解再正算，位置误差 0.065 mm。这是模型内部的一次一致性检查。
- 用合成图像和替换 HTTP 请求的本地响应验证 Astra 图片编码、技能名解析，以及目标缺失时拒绝接近。未运行完整决策闭环，未验证线上模型名或服务权限。
- 原代码强制 FP16，首次 DINO 推理在文本注意力层出现 Float/Half 类型冲突。改为 FP32 后，两次独立进程均能从本地权重离线加载。下表均用 `green tray` 作为托盘提示，检测阈值 0.25。耗时含预处理、推理和框解析，不含模型加载、颜色分类和绘图。

| 饮料盒提示 | 与记录的颜色顺序一致 | 每张恰有一个托盘框 | 首张 | 后五张中位数 | PyTorch 峰值分配 |
| --- | --- | --- | --- | --- | --- |
| milk carton | 6/6 | 6/6 | 599.2 ms | 264.8 ms | 1760.6 MiB |
| drink box | 6/6 | 6/6 | 603.1 ms | 259.4 ms | 1759.4 MiB |

默认 `milk carton` 的 18 个盒子分数为 0.499–0.687，托盘为 0.820–0.835。DINO 定位物体，检查脚本用 HSV 判断三色。六张静态样例未覆盖遮挡、深度误差和抓放结果。颜色辅助只用于离线检查。

## 复查现有环境

在仓库根目录运行。两个 Python 入口都不构造机械臂或相机对象。`-I` 隔离本机 ROS 的 Python 3.14 搜索路径。

```bash
.venv/bin/python -I -m pip check
.venv/bin/python -I scripts/check_env.py
.venv/bin/python -I scripts/check_dino.py out/vision/frame-*.png
.venv/bin/python -I scripts/check_dino.py out/vision/frame-*.png --carton 'drink box' --out out/dino-drink-box
```

后两条使用本机抽取的固定相机图片。也可以传入自己的 RGB 图片路径。带框图和报告分别写到 `out/dino/` 和 `out/dino-drink-box/`。图中分数来自目标检测，盒子颜色来自框内像素。运行产物、凭据、环境和权重均由 Git 忽略。

## 在新目录重建

使用 Python 3.12、Git、curl 和能运行这套 PyTorch 的 NVIDIA 驱动。当前机器的 Python 来自 `~/miniconda3/envs/lerobot/bin/python`，虚拟环境不继承该环境的第三方包。重建时可以替换成其他 Python 3.12 路径。

```bash
unset PYTHONPATH
~/miniconda3/envs/lerobot/bin/python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-linux-py312.lock -e .
python -I -m ipykernel install --sys-prefix --name rua --display-name 'RUA (Python 3.12)' --env PYTHONPATH "" --env HF_HUB_OFFLINE 1
bash scripts/download_dino.sh
python -m pip check
python -I scripts/check_env.py
```

首次安装使用 `python -m pip install -r requirements.txt torch==2.11.0 torchvision==0.26.0 transformers==5.5.4 -e .`。锁文件保留解析后的具体版本和 piper_control 的 Git 提交，项目本身单独以可编辑模式安装。

`scripts/download_dino.sh` 固定公开模型 `IDEA-Research/grounding-dino-tiny` 的版本 `a2bb814dd30d776dcf7e30523b00659f4f141c71`，逐文件校验 SHA-256。检测器优先从项目下的 `.models/grounding-dino-tiny/` 读取。检查脚本强制 Hugging Face 离线模式。

## 六张样例的来源

从 `milk_pi05_v1/audit/episodes.csv` 选红色采集批次每种布局的第一个回合，零基编号为 39、49、59、69、79、89。按该批次回合长度累计得到视频内首帧号。以下命令依赖本机 FFmpeg 和同级数据集。

```bash
mkdir -p out/vision
D=../piperx-data-to-policy/data/collection/milk_pi05_v1
ffmpeg -v error -nostdin -n -i "$D/videos/observation.images.fixed/chunk-000/file-002.mp4" \
  -vf 'select=eq(n\,0)+eq(n\,3056)+eq(n\,6110)+eq(n\,8624)+eq(n\,11324)+eq(n\,14077)' \
  -fps_mode passthrough -frames:v 6 out/vision/frame-%d.png
```

## 现场设备和模型边界

- 初查枚举到两台 D455 和两只 gs_usb。按主项目 `bash scripts/record_boxes.sh ports` 的序列号映射，当时主臂适配器为 can1，从臂为 can0，均为 UP。随后两路 CAN 和两台 D455 从系统列表消失。没有打开视频流或发送 CAN 帧。重连后按序列号和接线重新核对角色。
- 采集配置中固定相机为 `254922306285`，腕部相机为 `260722303168`。采集项目历史固件记录为 Piper_X_MC S-V1.8-9260615（主）和 S-V1.8-9260616（从）。本轮未向设备查询固件。
- 当前仓库使用 PiPER MJCF 和 70 mm 夹爪配置。同级 `Teleop_Data_Collection/third_party/agilex-arm-gravity-compensation/piper_x_description/urdf/piper_x_description.urdf` 的 10 个网格文件齐全。该模型的腕部关节变换和范围不同，两指各有 50 mm 模型行程。实机限位、符号、工具中心点及夹持阈值须独立核验。
- **不要直接运行原始 Notebook、grasp_check.py 或 zero_joint3.py。** `Arm()` 初始化会配置 CAN、复位机械臂和夹爪，还可能写入第三轴零点。`calibration.json` 属于原实验台。后续需绑定固定相机、验证深度对齐、重新标定并核验控制和停止路径，才能安排有人监护的实机测试。

## 2026-12-15　出发前验收

本节更新 12 月 14 日的环境记录。经用户授权，真实模型测试使用 SharesAI、六张初始桌面图片、另一个放置后帧及必要的文字状态。未发送视频、深度图、整套示教数据或 CAN 日志。真实请求会产生用量，费用以用户的服务端监控为准。未连接机械臂、发送 CAN 帧、开启相机或修改兄弟项目。

### 本机复验

```bash
bash scripts/prelab.sh
env -u PYTHONPATH ../.venv-piperx/bin/python -B -I scripts/export_feedback.py
.venv/bin/python -I scripts/check_feedback.py out/red_feedback.npy
.venv/bin/python -I -m piper_llm.lab ports
.venv/bin/python -I -m piper_llm.trials summary out/field.csv
```

- 主脚本实测通过，见 `out/prelab.log`。17 项测试含模拟断网、SSE、错工具、缺失或重复目标、反馈异常、错误相机、模拟视频回读、标定独立点、可达性和模拟续跑。合成标定故意引入 20 mm 检查点偏差时拒绝保存。当前没有匹配的 CAN 接口。实机表 0/18 已执行。
- 本机 GPU 重新检测六张初始图。六种排列与采集清单一致。真实 DINO 框接入模拟相机和深度后，18/18 个规则决策回合到达 done。每回合九次决策，包含八个技能和一次完成判定。产物 `out/mock-1797327202220832225/`。模拟使用 120 mm 假设 TCP、42 mm 假设持物开度，未使用原作者的标定。
- Piper-X URDF 从相邻采集仓库读取，按 SHA-256 检查版本。MuJoCo 内存编译保留运动学，去掉 DAE 碰撞和显示网格。各轴采用 URDF、历史实测和 piper_control 的 PIPER_X 限位交集再内收 0.03 rad。V2 行程按 100 mm 验证。 SDK 关节和夹爪换算通过测试替身验证。没有开启真实输出。原 PiPER 初始化、校准、改零入口已默认阻断。
- `out/feedback.json` 对比红盒原始 60 条示教的 21,577 对反馈。输入为从臂 J1–J6 弧度及夹爪米，法兰测量取 observation.eef_pose。位置差中位数、95 分位和最大值为 1.182、1.745、4.608 mm。角度差相应为 0.333°、0.334°、1.468°。两路可能存在取样时间差，控制器位姿也依赖模型，不能推断外部绝对精度。夹爪反馈 0.2–93.6 mm。926 帧 J3 高于历史上限 0°，最高 +0.915°。脚本按原限位报告并停止。现场须复核固件、模式和方向，见[厂商固件说明](https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/piper/firmware_reference.md)。

### 真实 API 复测

配置读取项目 .env 的 ASTRA_API_KEY、ASTRA_BASE_URL、ASTRA_MODEL。支持单名或 JSON 数组，ASTRA_MODEL_INDEX 默认 0，按索引选一个，不自动换模型。默认 ASTRA_TIMEOUT 为 150 秒，数值用于 HTTPX 网络超时，非整个回合的时限。ASTRA_EFFORT 默认 low。请求使用 store=false。参照 [Responses 图片输入](https://developers.openai.com/api/docs/guides/images-vision)、[函数调用](https://developers.openai.com/api/docs/guides/function-calling) 和 [SharesAI 接入](https://docs.sharesai.xyz/#api-example)。服务商的存储和流量政策独立于客户端设置。

以下命令会发送图片和产生用量，按需选用。单独的已入盘测试读取第 39 回合本地零基第 290 帧，可用前文 D 目录的同一视频按帧号提取为 out/placed/red.png。

```bash
.venv/bin/python -I -m piper_llm.probe --send-images
.venv/bin/python -I -m piper_llm.probe --send-images --advanced
.venv/bin/python -I -m piper_llm.probe --send-images --placed
.venv/bin/python -I -m piper_llm.rua --frame 1 --colour yellow --astra --send-images
```

| gpt-6.3-astra 测试 | 验证结果 | 本机日志（out/ 下） |
| --- | --- | --- |
| 黄色目标，独立判断画面顺序 | 六种排列复测后均正确；第四张曾超时 | probe-1797325436205020870.jsonl、probe-1797325704395619938.jsonl |
| 最左、红色右邻、排除红蓝、紫色缺失 | 蓝、蓝、黄、stop，与预期一致 | probe-1797326324699656498.jsonl |
| 红盒已入托盘 | 返回 done，未强行给出遮挡时的排列 | probe-1797326733658871676.jsonl |
| 黄盒连续技能 | 分段完成九个真实决策，后八步由模拟状态驱动 | astra-1797326510238442562/1-yellow.json |

首次接口测试中，流式输出同时含说明和函数调用，已改为接受说明并严格要求恰好一个合法工具，拒绝截断、拒答及重复工具。首个多步回合第四步解析失败，第二个第六步超时。原始失败日志在 astra-1797325858303436207 和 astra-1797326084844195191。核对原视频第 0 帧字节后补录图片哈希至独立 verified.json，保留失败原件。续跑在本地重算前五步，后四步由 Astra 重新决策。九个成功响应相加约 149 秒，不含失败等待和重试，不能作为连续实机耗时。已另行从事件记录复核前八步与最终 done。

模拟续跑可在同一条命令末尾增加 `--resume 上次停止的回合文件.json`，程序按模型、输入图像哈希、检测结果、URDF、状态和动作反馈核对。它不能恢复实机状态。现场工具和待测项见[现场操作卡](REAL_ROBOT_GUIDE.md)。
