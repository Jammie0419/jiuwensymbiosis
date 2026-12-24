# 215F ACT 接入反馈单（2026-12-13）

## 1. 背景与边界

**目标**：大脑用自然语言规划出挖点/卸点，交给 ACT 小脑执行；大脑只负责“给点 + 调度 + 收结果”，ACT 负责“按学到的轨迹把动作走完”。

**我们这边负责**：

- 大脑：意图解析、场景理解、空间决策、滚动循环、编译 `act_exec`；
- ACT 适配：把大脑点位翻译成 ACT 的 goal，按模型节奏下发关节目标，返回结构化成功/失败。

**不由我们这边负责**：

- 模型训练分布、checkpoint 选择；
- 仿真铲斗/土壤物理、关节跟踪、相机；
- 模型在仿真里的物理成功率。

本文记录四组对比、适配层已做的事、以及需要模型/仿真侧确认的问题。

---

## 2. 我们这边做了什么（简要）

### 2.1 大脑规划

```text
自然语言任务
  → 意图解析（斗数、卸料方向）
  → 场景理解 scan_workface（高度网格/统计）
  → 空间决策（候选挖点 + verify + 卸点）
  → 编译器选 excavate_act，产出 act_exec 序列
  → 滚动循环：执行 → 重扫 → 再决策，直到 done/blocked
```

- 挖点/卸点来自空间决策的候选菜单和 `verify_*`，不是写死坐标；
- ACT 配置带 `policy.profile`，候选菜单/verify 只允许模型训练分布内的点；
- 滚动循环把每一次成功的 `act_exec` 计为一斗，失败按 `reason` 重试/停止。

### 2.2 ACT 适配（`policy_act215f.py` + `act_exec`）

| 适配点 | 做法 |
|---|---|
| 点位 | 大脑基座系 `(x,y,z)` → 模型 goal；挖点 z 是地表，按 `dig_depth_below_surface_m` 下探到切土点 |
| 关节顺序 | 本体 SBAK ↔ 模型 BAKS |
| 相位 | 按训练数据中位拍数走 0→7，不在 2/6 固定；可相位保持等机械臂追上 |
| 控制 | 10 Hz `servo_joints`（只下发不阻塞）；无 servo 的驱动回落阻塞 |
| 状态回馈 | 仿真跟不动时用 `state_source: target`（上一拍目标当状态），否则模型输入历史几乎静止、增量趋零 |
| 成功判据 | `scoop` loaded→unloaded + 卸点参考点到位；不再只看相位 |
| 参考点 | ACT 训练是斗唇中心（`ee_world_m`），不是铲尖；桥接新增 `act_lip_*` 字段 |
| 失败码 | `no_load` / `spilled_before_dump` / `never_dumped` / `dump_missed` / `dig_ood` / `dump_ood` / `policy_*` |

**适配层验收标准**：大脑给点 → 适配器构造 state/goal/phase → 模型返回有限目标 → 执行器下发 → 结构化结果。  
**不把“物理挖到/卸到”作为适配层的通过条件**，那是模型+仿真侧的结果。

---

## 3. 实验设置

- AGX：`E:\AGX-2.42.2.1`，环境根目录 `deploy\215f\215F_AGX_MINIMAL`；
- 模型：`AGX_policy_server_bundle_v1\...\checkpoints\base_2_model.pt`（96 条 215F 真实 visact，val 0.0735）；
- 任务：**“把面前的土堆挖两斗，倒到左边/右边”**；
- 每组前重启 viewer 重置场景；
- 四组：ACT 左、IK 左、ACT 右、IK 右；
- 我们这边没有相机，`vision_used=false`（盲跑）；他们的在线验证是 `front_camera + lidar_bev`。

---

## 4. 四组结果（低料堆，堆面约 0.75 m）

| 组 | 执行器/卸向 | 大脑挖点 | 大脑卸点 | 结果 |
|---|---|---|---|---|
| 1 | ACT / 左 | `(5.0,1.0,0.75)`、`(5.0,2.0,0.75)` | `(2.0,4.5,3.5)` | ❌ 0/2，`dump_missed` |
| 2 | IK / 左 | `(5.0,1.0,0.75)`、`(4.5,2.0,0.75)` | `(0.0,4.0,3.5)` | ✅ 2/2，`goal_done` |
| 3 | ACT / 右 | `(5.0,1.0,0.75)` | `(2.0,-4.5,3.5)` | ❌ 0/2，`dump_ood` |
| 4 | IK / 右 | `(5.0,1.0,0.75)`、`(4.5,2.0,0.75)` | `(3.0,-3.0,3.5)`、`(2.0,-4.0,3.5)` | ✅ 2/2，`goal_done` |

补充观测：

- ACT 左：模型目标斗唇在相位 4 到卸点 0.10 m；实测斗唇在相位 5 漏料时仍在 2.3 m 外；
- ACT 右：训练分布没有右卸，`dump_ood` 直接拒绝，机械臂不动；
- IK 左右都稳定完成 2 斗，单斗约 59 s；
- 以上结果在默认 15 s 颗粒寿命下取得，颗粒寿命可能影响载料保持。

---

## 5. 观察到的问题（按优先级）

### P0：右卸没有训练数据

- 训练 dump 框：`x -0.35~4.05`、`y 2.99~5.88`、`z 1.43~2.21`（左前方）；
- 右卸 `y<0` 直接 `dump_ood`；
- 需要确认：**是否有右卸数据/是否支持右卸**，还是明确“右卸只能用 IK”。

### P0：载料保持不住

- 仿真里 `bucket=0.80`（几乎全闭）仍会 `scoop` 变 false；
- 环境默认 `SoilParticleLifeTime=15 s`，你们批量/视觉测试用 `--particle-lifetime 600`；
- 我们已加 `JIUWEN_215F_PARTICLE_LIFETIME` 支持，但四组结果仍是在默认 15 s 下跑的；
- 需要确认：**物理测试的标准颗粒寿命/生长率**，以及闭斗仍漏是颗粒删除还是接触参数。

### P1：仿真关节跟踪 vs 模型 10 Hz 节奏

- 模型是按 10 Hz、每个周期 6×1/60 s 物理步训练的；
- 我们的 viewer 泵下，实测关节明显落后于模型目标；
- 已加 `servo_joints` + `state_source: target` + 相位保持，但跟踪仍慢；
- 需要确认：你们 AGX 侧的标准控制器/子步设置（P 增益、限速、6 子步）能否提供给我们对齐。

### P1：场景/模型组合

- 你们验证 PASS 的组合：`base_2 + 215F_AGX_MINIMAL + v2_000_lll`，PASS 口径是**接口/时延**（344/344，p95 8.30 ms，`material=None`，不评价成功率）；
- 我们试了他们的平顶 pad060/pad090，`base_2` 反而 `no_load`；
- 我们自己的堆形能装到料，但保持不住；
- 需要确认：**base_2 的物理评估场景到底是 pad 还是堆？训练数据对应的地形是什么？**

### P2：卸点参考点/相位语义

- ACT 训练 `ee_world_m` 是**斗唇中心**；我们一开始用铲尖做卸点校验，误报 `dump_missed`；
- 模型目标在相位 4 到卸点，相位 6 开斗后斗唇会离开卸点；
- 需要确认：**卸点校验应该用斗唇还是铲尖？应该在相位 4/5 还是卸料完成时？**

### P2：无相机

- 我们桥接 `grab_frame()` 仍是 TODO；当前 `vision_used=false`；
- 你们的 PASS 是双相机 `visual=true`；
- 需要确认：**是否提供 front/BEV 接口，或接受 state-only 评估**。

---

## 6. 需要你们确认/提供

| # | 问题 | 期望 |
|---|---|---|
| 1 | 右卸是否支持？有无右卸数据/权重？ | 明确支持范围 |
| 2 | 物理测试标准场景：pad 高度、x/y/ramp、颗粒寿命/生长、铲斗 URDF | 给一份配置 |
| 3 | 10 Hz 控制器：P 增益、限速、6 子步、是否用 `tracking_velocity` | 给控制参数/示例 |
| 4 | base_2 的训练地形是堆还是 pad？物理评估推荐哪个 checkpoint？ | 明确对应关系 |
| 5 | 卸点参考点（斗唇/铲尖）与校验相位 | 统一口径 |
| 6 | 相机 front/BEV 接口 | 提供采集方式或明确暂不支持 |

---

## 7. 复现方式（我们这边）

```bash
# 大脑 + ACT（左前卸，训练分布内）
python extensions/jiuwen_agx/scripts/run/run_task.py \
  --config extensions/jiuwen_agx/configs/agx_excavator/agx_excavator.215f.brain-e2e.local.yaml \
  --query "把面前的土堆挖两斗，倒到左边"

# 大脑 + IK（左右都可）
python extensions/jiuwen_agx/scripts/run/run_task.py \
  --config extensions/jiuwen_agx/configs/agx_excavator/agx_excavator.215f.brain-e2e-ik.local.yaml \
  --query "把面前的土堆挖两斗，倒到右边"
```

- ACT 配置：`agx_excavator.215f.brain-e2e-act.yaml`（`policy_only: true`）；
- 适配器：`extensions/jiuwen_agx/src/jiuwen_agx/policy_act215f.py`；
- 动作/判据：`extensions/jiuwen_agx/src/jiuwen_agx/agx_excavator/api.py`；
- 测试：`extensions/jiuwen_agx/tests/test_act215f_connection.py`、`tests/test_policy_seam.py`。

---

## 8. 结论

- **大脑规划 + ACT 适配已经通了**：点位、关节顺序、相位、10 Hz 下发、结构化结果都能跑；
- **物理任务不通过**：左卸 `dump_missed`/`spilled_before_dump`，右卸 `dump_ood`；
- 直接原因在仿真侧：关节跟踪慢、铲斗/颗粒保持不住；模型侧：右卸无数据、无相机盲跑；
- 大脑点位和适配层不是根因，不需要继续靠改大脑来修物理成功率。

---

## 9. 2026-12-19 更新：接入 provider_v2_vision 场景，闭环已跑通

已按建议切到他们的 `provider_v2` + `VisionSidecar` 场景（`v2_000_lll`、`bucket_new`
URDF、双相机、颗粒寿命 600 s），并新增 `agx_provider_vision_bridge.py`（9700 端口）。
闭环已真实跑通：`把面前的土堆挖两斗，倒到左边`
→ `goal_done=true`，`done_reason="完成 2/2 斗（成功挖掘计数）"`，两斗
`act_exec` 均 `ok=true, vision_used=true, beats=359, cycle_s≈36 s`（双相机 + 实测状态）。

### 9.1 我们这边定位并修掉的问题（均不是模型权重问题）

1. **载料判定错误（之前 `no_load` 的直接原因之一）**：把 t=0 接触颗粒 59 kg 当
   固定本底逐拍相减，真实装料 ~60–100 kg 被减成 ~8 kg。改为训练侧同类 load rule：
   自由颗粒 ≥10 kg、地形网格 `payload_grid_kg` ≤1 kg、0.5 s 内相对变化 ≤2%，
   且要求“接触→清空→再接触→再清空”的序列；`scoop` 现能正确报
   `loaded=true`（实测 17–195 kg）。
2. **卸点 z 夹取未同步到模型 goal（之前 `never_dumped` 的直接原因）**：`act_exec`
   把大脑的 air-dump z=3.5 夹到 profile box（1.74）后只改了局部变量，模型仍收到
   z=3.5（ideal z≈1.69，远超训练带），轨迹走高到 lip z≈3.5。已同步写回
   `goal["dump_z_m"]`；并把 `profile.dump_box_m.z` 定为 [1.45, 1.74]
   （z≈2.2/1.95 时模型容易走成高抬轨迹）。
3. **相位语义**：`dump_check_phase=5`（参考轨迹相位 4 结束仍距卸点 ~1 m，相位 5
   才到）；关闭 `dump_hold_max_beats`（重复保持相位会把模型拉出分布，反而漂移）；
   移除 `carry_bucket_max_rad` 强制夹斗（模型自身载料段斗角 0.4–0.7 rad；
   夹斗会挡住相位 5/6 的开斗，导致探针永不卸载）。
4. **卸料完成语义对齐训练侧 `dump_complete`**：按“load_complete → phase≥6 且
   lip 在卸点门内 → dump/shake 相位执行（斗开 ≥1.6 rad）→ 相位 7”判成功，不再
   等探针清空（见 9.2）。
5. **大脑闭环**：显式斗数任务（“挖两斗”）按成功 `act_exec` 计数达到请求斗数
   即 `goal_done`；预排第二点因前序挖掘后地表降低被 `dig_above_surface` 安全拒绝，
   滚动循环下一段重扫重选后完成第二斗（恢复了“执行 → 重扫 → 再决策”的正常闭环）。

### 9.2 需要模型/仿真侧确认的剩余项

1. **bucket_new 倒空阈值 > 模型/数据覆盖**：手工探测显示斗要外翻到原生角
   >≈2.3 rad 才基本倒空（2.14 rad 仍载 67 kg，2.36 rad→52 kg，2.57 rad→0.7 kg）；
   而演示数据里 dump 相位最大只有 ~2.26 rad、结束仍剩 ~38 kg，base_2 在仿真里
   只到 ~2.1 rad。**当前闭环成功按 `dump_complete` 位置/相位语义判**（与训练侧
   评估一致），探针残留如实存在。是否接受该口径？若要“物理倒空”，需在训练数据/
   模型 dump 相位覆盖更大的斗开度，或调整 bucket_new 卸料物理。
2. **目标跟随残差与组合退化**：base_2 在仿真里对 (pick,dump) 目标对的条件跟随
   残差约 0.5–1.2 m；个别组合（尤其 dump z 接近带上沿）会出现高抬轨迹。
   我们已把 dump 位置门设为 1.5 m（左侧卸料区代表点附近仍属左区）、收窄 dump z；
   请确认推荐的卸点分布/验收半径，或是否有更稳的 checkpoint。
3. **右卸仍无训练数据**：超出 dump 框（y<0）直接 `dump_ood`；仍需明确右卸是否
   支持/是否有数据，当前右卸继续用 `dig` 兜底。
4. **相机已用上**：provider_v2_vision 双相机帧与你们 preflight 的均值/分布一致
   （front mean≈146–162、BEV mean≈3.7）；`vision_used=true`。此前“盲跑”结论作废。


请模型/仿真侧先确认第 6 节的 1~6 项，我们再按统一场景/模型/判据复测。
