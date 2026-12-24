# 215F ACT 小脑接入（base_2_model.pt）

## 选型

`E:\AGX-2.42.2.1\AGX_policy_server_bundle_v1\AGX_policy_server_bundle_v1\checkpoints\base_2_model.pt`

- `goal-act-v3-vision`，96 条 AGX 215F `visact_20261119` 双相机 episode 微调；
- 35 维状态（关节在 6..9，单位度，其余通道训练时为零）、13 维目标（挖点/卸点世界 XYZ）、
  16×4 弧度增量、10 Hz、8 相位；
- val 0.0735，是目录里唯一同时具备“真实 215F 数据 + 视觉训练标记 + 验证指标”的 checkpoint。

模型文件复制在 `extensions/jiuwen_agx/data/ckpt/act215f_base2/`（`data/` gitignore）。

## 运行环境（ACT 侧 provider_v2_vision 场景）

`extensions/jiuwen_agx/scripts/agx_provider_vision_bridge.py`（AGX Python 启动，端口 9700）：

- 在他们的 `provider_v2.create_session` 场景上运行（`v2_000_lll`，bucket_new URDF，
  地形土台顶 z≈1.39 m，土台高 0.85 m）；
- 挂 `VisionSidecar` 双相机：`front_camera` 72×128×3 + `lidar_bev` 128×128×3；
- 每次 `servo_joints` 调 `session.execute_target(target, 0.1)`（6×1/60 s 闭环），
  关节 10 Hz 能跟踪到位，因此当前配置 `state_source: measured`（同步闭环）；
- 供大脑的协议与 viewer 桥一致（joints/move_joints/servo_joints/snapshot/surface/
  terrain/scoop/mark_scoop/base_pose/policy_images/...）。

启动：

```bat
extensions\jiuwen_agx\scripts\start_provider_vision_bridge.bat
```

## 接入结构

- `agx_excavator/policy_act215f.py`：`@register_policy("act215f")`，进程内调用
  `ACT215FBridge`。每次 `predict` 返回一个绝对关节目标（实测 + chunk[0]），
  `act_exec` 的拍循环因此等价于模型自己的每周期重规划。
- `ACT_EXECUTE` 增加可选 `dig_z_m` / `dump_z_m`；`act_exec` 缺省时按与 `dig` 相同
  的规则读该点地表（卸点再加 `dump_clearance_m`），拿不到就留给策略报错。
- **10 Hz 伺服执行**：`driver.servo_joints` 只下发目标、不等到位；`act_exec` 在
  10 Hz 周期里“观测 → 预测 → 下发”。没有 servo 的机身自动回落阻塞路径。
- **状态回馈 `state_source`**：provider_v2 场景每拍真实推进 0.1 s，实测能跟上目标，
  用 `measured`（训练契约）；旧 viewer 泵跟不动时可用 `target` 回退。
- **相位调度**：8 相位按训练 episode 中位拍数
  `[46, 7, 66, 3, 35, 32, 129, 19]` 推进（approach/lower/cut/lift/loaded_swing/
  approach_dump/dump_shake/retreat）。**不能**把相位固定在 2 或 6（第一次试跑固定
  相位 2 达 300 拍，模型始终不装料）。`dump_check_phase=5`（参考轨迹相位 4 结束
  距卸点 ~1 m，相位 5 才到卸点）；`dump_hold_max_beats: 0`（额外保持相位会把模型
  拉出训练分布，导致卸点漂移）。
- **挖点深度**：大脑给的是地表点；`profile.dig_depth_below_surface_m` 声明地表下
  切土深度（provider_v2 土台场景 = 0.85 m），执行器和 `verify_*` 读同一份 profile。
- **卸点高度带**：`profile.dump_box_m.z` = [1.45, 1.74]（模型在仿真里 z 越高越容易
  走成高抬轨迹）；大脑/编译器给的 3–4 m air-dump 高度会被夹进该带，并**同步写回
  给策略的 goal**（否则模型仍收到 3.5 m，整段轨迹走坏）。
- **卸点位置门**：`dump_gate_tolerance_m: 1.5`。模型在仿真里对目标点的跟随残差约
  0.5–1.2 m；大脑卸点是左侧卸料区代表点，1.5 m 内的落点仍在左侧卸料区。
- **载料收斗钳制**：`carry_bucket_max_rad` 代码仍保留，但 provider_v2 场景不需要
  （模型自身载料段把斗闭到 0.4–0.7 rad；强制钳制会挡住相位 5/6 的开斗动作，配置
  已移除）。
- **结构化失败码**：`ActFailure.reason` = `no_load` / `spilled_before_dump` /
  `never_dumped` / `dump_missed` / `dig_ood` / `dump_ood` / `dig_above_surface` /
  `precondition` / `policy_unavailable` / `policy_error` / `policy_output_rejected`。
- **执行器可行域**：`policy.profile` 声明挖点半径/深度与卸点框；`verify_dig_point` /
  `verify_dump_point` / `candidate_dig_points` 都按它过滤，空间决策工作单里以
  `policy_profile` 下发。
- **大脑完成判定**：`run_rolling_task` 对显式斗数任务（如“挖两斗”）按成功
  `act_exec` 计数达到请求斗数即 `goal_done`（`done_reason="完成 2/2 斗（成功挖掘计数）"`）；
  其他任务仍由空间决策 done/进度判定。
- `RobotAgentConfig.policy_only`：只保留 `act_exec` + 移动/收尾动作，移除
  `dig`/`dig_soil`/`dump_soil` 和 `excavate`/`dig_trench` 技能，用于 IK vs ACT 对照。
- 配置模板：`configs/agx_excavator/agx_excavator.215f.brain-e2e-act.yaml`（`policy_only: true`）。
  普通 brain e2e 模板保持 IK 默认，不受影响。

## 桥接层载料判定（与训练侧 load rule 对齐）

`VISACT` 训练侧的 `ReferencePhaseProvider` 判定 `load_complete`：
phase ∈ {3,4}、`bucket_payload_kg`（斗内自由颗粒）≥ 阈值、`payload_grid_kg`
（斗 OBB 内尚未扰动的地形网格）≤ 阈值、且 0.5 s 窗口内相对变化 ≤2%。

provider 桥的 `scoop_state()` 按同一物理规则维护闩锁：

1. 先看到网格清空（离开地表接触）→ 再看到网格升高（切入土体）→ 再清空；
2. 清空时颗粒载荷 ≥ 10 kg 且 0.5 s 内稳定（≤2%）→ `loaded=True`；
3. 载荷跌破 10 kg 或跌到载料峰值一半以下（实际卸空）→ `loaded=False`；
4. 执行器在通过姿态卸料校验后调用 `mark_scoop(False)` 清除闩锁，下一斗重新
   走“接触→清空→稳定”流程。

注意：**不能**用“t=0 接触载荷 59 kg 当本底逐拍相减”——t=0 接触颗粒会随抬斗
自然掉落（探针会降到 ~15–20 kg），而真实装载约 60–100 kg；减去 59 kg 会把
真实载荷误判成 8 kg，表现为 `no_load`。

## 卸料完成判定（与训练侧 `dump_complete` 语义对齐）

- 训练 episode 的 `dump_complete` 事件 = phase≥6 且斗唇（lip）在卸点 0.20 m 内
  （pick/load 已发生），**不是**负载完全清空；
- 本仿真中 bucket OBB 探针对自由颗粒的残留在演示数据里也存在：base_2 的 96 条
  `visact` 演示自身在 dump 后仍剩 ~38 kg（`bucket_new` 几何下需要斗外翻到
  >~2.3 rad 才基本倒空，而演示轨迹最大只有 ~2.26 rad）；
- （历史说明，2026-12-24 已改为原子完整周期 + 真实卸载判定）原 `act215f` 声明 `dump_completion="pose"`：载料后，
  - `dump_ready`：相位 ≥5 且 lip 进入卸点 `dump_gate_tolerance_m` 内；
  - `dump_open_seen`：相位 ≥6 时斗实测角 ≥ `dump_open_bucket_min_rad`（1.6 rad）；
  - 走完整个相位 6（dump/shake）到相位 7 时判成功，`mark_scoop(False)`。
- 若探针先检测到真实卸空（掉到阈值/峰值一半以下），仍按原 loaded→unloaded
  路径提前成功；若未载料，仍在相位 5 中止为 `no_load`。
- **遗留物理限制（模型/仿真侧）**：base_2 的 dump 轨迹在此场景只把斗打开到
  ~2.1 rad，无法让 bucket_new 里的自由颗粒完全倒空；这是演示数据/模型覆盖问题，
  适配层以训练侧 `dump_complete` 语义判成功，并如实报告“探针残留”。

## 训练分布（决定什么任务能用）

- 挖点：半径 4.65–6.37 m、方位 ±35°、z -0.04–0.55 m（世界切土点 z；
  provider_v2 场景土台顶 1.39 m、减去 0.85 m 切深）；
- 卸点：机身左前方，x -0.35–4.05、y 2.99–5.88、z 1.43–2.21 m。
- 右侧/后方卸点超出训练分布，直接 `dump_ood`；需改用 `dig` 或重新训练。
- base_2 对 (pick, dump) 目标对的条件跟随有残差且在仿真里存在个别组合退化
  （目标 z 接近上沿时易出现高位轨迹）；配置用 `dig_depth`/`dump_box` 把点收进
  稳健带，滚动循环在失败后可换点重试。

## 闭环怎么走

1. 大脑（`run_task.py`，`policy_only: true`）解析自然语言 → 空间决策从
   `policy_profile` 选挖点/卸点 → 编译器产出 `act_exec` 序列（头插 `home`）；
2. `act_exec` 以 10 Hz 观测（关节 + 双相机）→ 预测 → `servo_joints`；相位按 8 段推进；
3. 载料判定走桥接 load latch；卸料完成走相位 5 到位 + 相位 6 开斗 + 相位 7；
4. 成功一斗计 1 次 `digs_done`；达到任务请求斗数即 `goal_done`；段内失败
   （如挖点被前序挖掘改变导致 `dig_above_surface`）由滚动循环下一段重扫重选；
5. `no_load`：可换点/调整 z 重试；`dump_ood`/`dig_ood`：换 `profile` 内点或改用 `dig`。

## 真机/仿真实测（2026-12-19）

- **端到端闭环通过**：`把面前的土堆挖两斗，倒到左边`
  → 段 1：`act_exec` ✅（`vision_used=true`，359 拍 / 35.9 s）+ 第二个预排点因土台被
  挖低被 `dig_above_surface` 安全拒绝 → 段 2 重扫重选挖点 → `act_exec` ✅
  → `goal_done=true`、`done_reason="完成 2/2 斗（成功挖掘计数）"`；
- 单斗 `act_exec`（视觉双相机、实测状态、359 拍 ≈36 s）：
  - `dump_ready` 在相位 5/6 触发（残差约 0.7–1.5 m）；
  - 相位 6 斗开度实测 ~1.7–2.4 rad → `dump_open_seen`；
  - 相位 7 返回 `{"ok": true, "beats": 359, "vision_used": true}`；
- 桥接 `load latch` 记录载荷 ~17–195 kg（不同挖点/土层），均通过 load rule；
- 直跑（无大脑）在 pick≈(4.5~5.0, -1.4~-2.5)、dump 近左侧卸料区时均通过；
- 卸载后探针残留 ~40–60 kg（见上节遗留限制）。

## 复现

```bash
# 1) 启动 ACT 侧 provider_v2_vision 场景桥（AGX Python）
extensions\jiuwen_agx\scripts\start_provider_vision_bridge.bat

# 2) 大脑规划 → ACT 执行完整闭环（本地 .local.yaml 填好模型 key）
python extensions/jiuwen_agx/scripts/run/run_task.py \
  --config extensions/jiuwen_agx/configs/agx_excavator/agx_excavator.215f.brain-e2e.local.yaml \
  --query "把面前的土堆挖两斗，倒到左边"
```

单测：

```bash
python -m pytest extensions/jiuwen_agx/tests/test_act215f_connection.py \
  extensions/jiuwen_agx/tests/test_policy_seam.py \
  tests/unit_tests/fast/test_run_glue_generalization.py -q
```
