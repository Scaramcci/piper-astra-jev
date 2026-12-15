# Piper-X 现场操作卡

本版可做只读检查、标定、现场静态决策和模拟。没有向 Piper-X 写入动作的命令。原 PiPER 的初始化、标定和改零入口已默认拦截。不要用原 Notebook 的全部运行、原始 calibration.json 或主从采集脚本来启动自主操作。

## 出发前

带好三色饮料盒、绿色托盘、固定相机支架、USB 线、卷尺或钢尺、直角尺、纸胶带、细头笔和至少八个编号标记点。准备底座安装图或可定位基座原点及轴向的量具。要录制全景可带手机和三脚架。确认设备独占时段、现场监护、急停、网络和相机权限。

在项目根目录执行。已有环境无需重装。

```bash
cd ~/Project/实习项目/piper-astra-jev
unset PYTHONPATH
source .venv/bin/activate
python -I -m piper_llm.rua
```

最后一条默认读取本机已有检测报告，跑 18 次模拟。完整 GPU 复验用 `bash scripts/prelab.sh`。这两个入口都不会发 API 请求。

## 1　先看身份和状态

确认采集、跟随程序已退出，设备空闲。主从 CAN 编号曾经互换，按适配器序列号和实际接线双重确认。固定相机为 254922306285，腕部为 260722303168。当前主流程只需要固定相机 RGB-D。

```bash
python -I -m piper_llm.lab ports
ip -details link show type can
python -I -m piper_llm.lab feedback
```

`ports` 打印已匹配的 CAN 和预期相机编号，相机实际身份在采集时校验。两路 CAN 须由现场人员确认已按实验台配置启用，历史值为 1 Mbit/s。工具只接收从臂反馈。无帧、状态错误、角色不符、读数越界时暂停，保留报错交给现场人员核对。尤其留意 J3 的正读数，不自动改零。历史固件不代表当前固件。

## 2　固定相机，建立相机到基座的变换

请把标记分散在三盒和托盘覆盖的区域，避开反光和深度边界。先选至少六点拟合，另留两点独立检查。推荐增加有已知高度的点。每点需有相对**机器人基座坐标系**独立测得的 X、Y、Z，单位毫米。桌角和桌面高度不能直接当作基座原点。无法确认基座原点和轴向时先保存画面，不猜坐标。

```bash
python -I -m piper_llm.lab capture --preview
# 将输出目录填入 CAL，以下路径变量都是本机本次采集的输出
read -r -p "标定图目录 " CAL
python -I -m piper_llm.lab mark "$CAL"
```

预览时按空格保存，Esc 取消。采集目录含 rgb.png、对齐的 depth_m.npy、camera.json 和时间记录。在标记窗口按编号点选，最后两点自动留作 check，U 撤销，回车保存。按 markers.png 在 points.csv 最后三列填实测基座毫米坐标。重新选点时采新图，避免覆盖。

```bash
python -I -m piper_llm.lab calibrate "$CAL"
read -r -p "标定 JSON 路径 " EXTRINSICS
```

任一点残差超过 5 mm 时不写标定。这个阈值用于筛查，不能保证抓取精度。核对两枚独立点及轴向，记录支架位置。相机、底座或桌面移动后重新核验。若采集平台已换相机，先核准序列号再改配置。

## 3　摆好三盒和空盘，验证三维定位

```bash
python -I -m piper_llm.lab capture --preview
read -r -p "桌面图目录 " SCENE
python -I -m piper_llm.lab locate "$SCENE" "$EXTRINSICS"
```

检查 locations.json 的颜色顺序、检测框与表面坐标，换一次排列后重新拍照验证。盒面中心的深度可能对应侧壁，盘中心可能有物品。请与尺量结果对照。测量夹持面、物体宽高、托盘底和边沿高度、法兰至夹持中心距离。确认夹爪朝向及安装偏移。

把 docs/piperx.example.json 复制为 piperx.local.json，填入测量值。TCP 当前假设沿 link6 正 Z，存在侧向偏移须先改模型。三个高度均为基座系下 TCP 的绝对高度，单位米。yaw_rad 为工具相对竖直参考姿态的偏航角。seed_rad 为核验过的六轴参考姿态，顺序 J1–J6，单位弧度。不要抄模拟参数。当前竖直抓取若不可达，保留失败结果，重新评估摆位或姿态。

```bash
python -I -m piper_llm.lab reach "$SCENE" piperx.local.json
# 以下一条会发送该目录的 RGB 图片并计费，机械臂保持静止
python -I -m piper_llm.lab assess "$SCENE" --colour yellow --send-images
```

reach 对三个目标分别检查六个端点。它没有检查整段轨迹或碰撞。assess 对比 Astra 与本地检测，先确认画面允许外发。新画面重新执行 locate，不能使用旧场景的结果。

## 4　实机联调前的决定

现场先核验驱动、状态、六轴方向、夹爪行程、TCP、工具与桌面间隙、障碍物及停止路径。没有这些证据时不接通动作输出。本轮已验证的 SDK 转换使用测试替身。接下来需由用户明确授权，在现场完成 Piper-X 写入端的接入与验收、单技能实测和新观测反馈。切勿把模拟输出发给设备。真实 API 曾超时，禁止在持物时依赖长时间的远端等待来维持控制。先确定本地中断处置，再安排自主任务。

## 5　录像与记录

```bash
python -I -m piper_llm.lab capture --seconds 15
python -I -m piper_llm.trials summary out/field.csv
```

录像命令独占固定相机，保存 fixed.mp4、实际取帧时间和最后一帧 RGB-D。请勿同时开第二个相机读取器。需要同步全景时另用手机。out/field.csv 已建立，下一轮可用 `python -I -m piper_llm.trials new out/field-02.csv` 新建。按实际顺序 R/Y/B 复原布局。selected、grasped、placed 分别填选对、抓起正确目标、直立松爪入盘的 1 或 0。未试留空，视频、日志路径和失败原因分别填入最后三列。
