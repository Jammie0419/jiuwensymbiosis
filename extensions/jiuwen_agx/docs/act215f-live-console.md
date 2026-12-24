# 215F 大脑 × ACT 单页实时控制台

一个浏览器页面同时展示：

1. 自然语言任务输入与运行控制（开始/停止）；
2. 大脑规划流程：意图解析 → 场景理解智能体 → 空间决策智能体（逐轮
   thought/tool/verify 反馈）→ 计划编译 → 反馈/重规划；
3. 小脑 ACT 原子执行：8 个相位的分段进度条（含 `retreat`）、当前
   beat、关节/斗角/payload/斗唇距离/`vision_used`，以及整周期结果反馈；
4. 仿真同步视图：provider 场景第三视角渲染帧 + `front_camera` /
   `lidar_bev` 增强画面，ACT 与 IK 执行期间三路同时实时刷新；
5. 执行引擎切换：`ACT 学习小脑` / `IK 几何小脑` 单开关切换，同一页面可对比
   两种小脑的完整闭环；第三视角支持 `全景 / 近景 / 俯视` 视角切换与全屏。

## 一键启动（推荐）

在仓库根目录双击运行：

```bat
start_agx_demo.bat
```

脚本会自动完成：

1. 检查 9700 端口是否已有仿真桥；没有则用 AGX 自带 Python 启动
   `start_provider_vision_bridge.bat`（最小化独立窗口），并等到 9700 就绪；
2. 用仓库 `.venv` 启动单页控制台（浏览器自动打开
   <http://127.0.0.1:8771>）；
3. 在页面输入自然语言任务，点击“开始任务”。

每次执行 `start_agx_demo.bat`（或等价的 `restart_agx_demo.bat`）都会先调用
`stop_live_stack.py` 结束旧的 console / provider bridge 进程并等待
9700/9701/8771 端口释放，再重新拉起桥和新场景、启动控制台；因此每次都是
单实例、干净初始环境，不会出现端口占用或重复桥接。

## 手动分步启动（调试用）

先启动 AGX 侧 provider_v2_vision 桥（AGX 自带 Python，监听 9700）：

```bat
extensions\jiuwen_agx\scripts\start_provider_vision_bridge.bat
```

再启动控制台（仓库 Python venv，需要 `pip install -e ".[dev,gui]"`）：

```bat
extensions\jiuwen_agx\scripts\start_agx_live_console.bat
```

默认打开 <http://127.0.0.1:8771>。可通过参数指定配置与端口：

```bat
.venv\Scripts\python.exe extensions\jiuwen_agx\scripts\gui\agx_live_console.py ^
  --config extensions\jiuwen_agx\configs\agx_excavator\agx_excavator.215f.brain-e2e.local.yaml ^
  --port 8771
```

`--no-browser` 可只启动服务不打开浏览器。默认配置优先使用本地带密钥的
`.local.yaml`（不提交 git），否则使用仓库模板 YAML。

## 行为约定

- 大脑只规划挖点/卸点；一次 `act_exec` 是完整 8 相位原子周期
  （训练中位数拍数 `46,7,66,3,35,32,129,19`，共 337 拍 @10Hz），周期内
  不会因载料、姿态或相位门被 hold/提前结束/伪造 `mark_scoop(False)`。
- 周期结束后只有实测“装载 → 在卸点卸载”才返回 `ok=true`；否则返回
  `not_unloaded` / `no_load` / `spilled_before_dump` / `dump_missed` 等
  反馈，由大脑重选卸点或重规划。
- 控制台与大脑进程共用同一个 9700 命令连接（不额外开第二个客户端）。
  三路画面走 9701 独立推流端口：`[4字节长度][1字节通道][JPEG]`，通道
  0/1/2 = 第三视角 / `front_camera` / `lidar_bev`；第三视角在 ACT 与 IK
  的控制步中按 ~30 fps 渲染，两个相机在 ACT 由 policy 观测帧同步转发、
  在 IK 由控制步按 ~10 Hz 采样，全部来自同一仿真时刻。旧桥没有 9701 时
  页面自动回退读取 `view_frame` / `policy_images`。
- 第三视角与两个相机在显示侧做增强：第三视角 640×360 提高对比度与清晰度；
  前视相机 2.5× 放大提亮；BEV 做 gamma 提亮与暗色背景，便于看清机身与料堆。
  视角切换通过 9701 连接上的小型 JSON 控制行实时生效。
- ACT 配置每段只规划 1 个挖点（`max_points_per_segment: 1`），保证
  “给点 → 原子执行 → 反馈 → 下一段重新感知”。
- 界面新增“重置环境”按钮（空闲可用，执行中禁用）：通过 9700 发送 `reset`
  让旧 provider 桥优雅退出，随后重新拉起 AGX 桥进程重建初始场景，控制台
  自动清空状态、日志并重连三视角流；用于消除多次作业后的地形/画面残留。
- provider_v2_vision 场景已支持运动学底盘：`base_link` 从世界约束释放并
  以整机刚体方式平滑移动（转向 + 前进/后退），地形保持世界固定；动作层
  `rotate_base` / `navigate_relative` / `drive_arc` 可正常执行，`terrain`、
  `snapshot`、`surface`、工具尖端位姿均按当前底盘位姿做基座系换算。
- 新增任务预设 **「挖土 → 移动 → 卸土（IK）」**（查询“把土堆挖一斗倒到
  左边8米处”）：`dig_soil` 挖满并保持收斗姿态 → `rotate_base` 分条转向 →
  `navigate_relative` 分条带载行驶到卸料站点 → `dump_soil` → `home`。
  带载行驶期间保持铲斗闭合角不变、整机/铲斗代理按刚体速度前进，避免举斗
  或高速传送把土洒掉。ACT 的 `act_exec` 是一次挖-运-卸原子周期，不支持在
  挖后插入移动；该预设会自动切到 IK 引擎。
