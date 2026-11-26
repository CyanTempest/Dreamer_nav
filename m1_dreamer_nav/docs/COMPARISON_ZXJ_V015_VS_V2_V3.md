# ZXJ (`zxj_v015`) vs. MATRiX+3DGS DreamerV3 (`v2`) 深度对比与 `v3` + M1 实机融合方案

> 对比基线：
> - **ZXJ 方案**：`https://github.com/CyanTempest/Dreamer_nav` 分支 `ZXJ` (`zxj_v015`, commit `e5b5def`, tag `zxj-v015`)
> - **我方 `v2` 方案**：真实 `MATRiX v1.1.2 M1 [Stair]` + 原版 `42.6M` 3DGS + Dual-Airy LiDAR 端到端两阶段 DreamerV3（全程 `720.63/721.83 m`、`99.83%`、物理翻车 `16 → 1`）

---

## 1. 核心架构逐维对比

| 维度 | ZXJ (`zxj_v015`) | 我方 `v2` (MATRiX+42.6M 3DGS) | 对比结论与吸收策略 |
|---|---|---|---|
| **仿真与赛道范围** | 自建 100m MuJoCo (`competition_100m/v009`) + 独立 `MATRiX_Robot_MC v0.6.6`（500 Hz 物理，5 Hz 控制） | 官方 `MATRiX v1.1.2`（UE5+MuJoCo `[Stair]` 登阶）+ **全长 721.83 m** + 原版 `42.6M` 3DGS + 双 Airy LiDAR | 我方覆盖完整 **7.2× 赛道** 且传感器与实机同构（双 Airy + 前视 RGB），保留为 `v3` 主训练环境 |
| **定位/路线特权（关键差异）** | **依赖全局定位与路线航点**：`goal_source: "sim_waypoint"`，3D 目标观测 `[dist, sin(θ), cos(θ)]`，并含分段手工调参的 `waypoint_reference`（如 `38–47m` 横移 `0.2m`）和 `spatial_waypoint_reference`（`35–51.5m` 高斯平滑） | **严格零定位/零路线特权 (`state[5:7]=0`)**：仅靠机载双 Airy LiDAR BEV + `64×64` 前视 RGB + 13D IMU/里程计本体状态 | **实机 M1 关键优势**：Orin 实测 `DIRECT_SPEED.md` 明确指出 NX 运控里程计存在 yaw 漂移、`y` 不变问题，强依赖全局坐标的方案实机脆弱；必须坚持**零路线特权** |
| **感知输入与噪声建模** | `64×64×3` 多尺度深度（近 `0.2–2m` / 远 `0.2–10m` / 有效掩码）+ 系统化 `DepthNoise`（基底噪声+距离平方噪声+像素丢弃+`8×8` 块状丢弃+尺度抖动+`1` 帧延迟）；无 RGB、无 BEV | `64×64` 双 Airy LiDAR BEV (`bev_geo + bev_aux`，1m 平面拟合 `support_mask`) + `64×64` 原版 3DGS 前视 RGB + 13D 本体状态 | **保留我方 BEV+RGB**，**完整吸收 ZXJ 的传感器噪声/块状遮挡/延迟域随机化** 思路，扩展到 BEV + RGB + IMU |
| **防卡死与脱困机制（ZXJ 最大亮点）** | 1. **`stagnation_age` 显式停滞观测** (`clip(now - last_progress_time, 0, 20s)/10s`，重构与增强权重 **`100×`**)<br>2. **动作允许倒车 (`vx ∈ [-0.5, +0.5]`)** + **物理斜率限幅 `slew_command` (`[0.5 m/s², 1.0 rad/s²]`)**<br>3. **脱困起始帧重加权** (`recovery_weight=12`, `recovery_onset_weight=8`) + **每 4 步穿插 10 个难段纠偏窗口**<br>4. **重置上下文修正** (`known_context = cumsum(is_first)>0`)：不丢弃每集起步前几秒监督 | `v2` 无停滞观测、无倒车脱困动作 (`vx ≥ 0`)、无斜率限幅、无难段定向纠偏窗口，直接导致 `v2` 剩余 **11 次 assist 中有 6 次 `stuck`（其中 3 次卡在 `0–10m` 起步广场/首段扶手）** | **全部改造为无定位版本并吸收进 `v3` + M1 实机运行时**：机载滑窗里程计/点云位移 `stagnation_age` + 慢速倒车脱困 + `slew_command` + 难段定向恢复采样 |
| **速度/姿态稳定性控制** | `CalibratedMatrixController` (`high_speed_blend_v2`)：低速 (`≤0.45 m/s`) 保持原映射保稳，高速段平滑非线性增益加速至 `0.50 m/s` | 纯机载 IMU/BEV 陡阶稳态包络（`|pitch|>0.14`/`|roll|>0.16` 限速 `0.30`，`>0.24` 限速 `0.22`，转向联动减速 `max(0.38, 1-0.45|a_wz|)`）→ 翻车 **`16 → 1` (`-93.8%`)** | **强强联合**：保留我方已验证的 **IMU/BEV 陡阶限速包络**，叠加 ZXJ 的 **命令斜率限幅 `slew_command`**，彻底消除登阶加减速冲击 |
| **训练范式** | `DreamerV3 size1m (fp32)`，**纯离线教师模仿 + Dreamer 损失**（`95,640` 次更新，v015 微调 `0` 在线步，`lr=4e-5`，`policy_minstd=0.03`，`burnin=16`，`--representation-grad`） | Stage 1 离线热启 (`27.9k` 步) + Stage 2 **3 并行真实 MATRiX+3DGS 在线闭环 RL** (`13.9k` 步，50/50 双回放，`u=9,157`) | 在线真实物理 RL 解决离线分布偏移（covariate shift）；**在 `v3` 中融合 ZXJ 的“每 4 步穿插失败段恢复 batch + recovery onset 加权”**，两全其美 |
| **已验证指标** | 10 阶段 200 次评测 **194/200 (`97%`)**；100m 带噪均值动作 **10/10 (`99.87m`, 0 assist)**（*含路线航点输入*） | 721.83m 全程 **`720.63m` (`99.83%`)**、仅 `1` 次翻车（前 `695m` `0` 翻车）、`8` 次干净窗口交接、`4` 段连续 `>140m` 无翻车（*严格零路线输入*） | 融合后目标：**零路线特权下全赛道 `721.83m` `finished=true`、`0` 翻车、`0–2` 次以下卡停** |

---

## 2. `v2` 剩余 11 次失败路段精准归因

来自 `route_studio/data/rollout/dreamer3dgs_v2_summary.json`（全赛道 `721.83 m`）：

1. **卡停 `stuck`（6 次 — 头号瓶颈）**：
   - **起步广场与首段楼梯入口 (`0.68m → 9.75m`)**：`leg-0000` (`+3.23m`), `leg-0001` (`+0.29m`), `leg-0002` (`+0.49m`) 连续 3 次卡在绿色扶手/首阶边缘。
   - **中后段窄道/转角**：`leg-0008` (`247.7m`), `leg-0018` (`693.3m`), `leg-0020` (`715.3m`)。
   - **根因**：`v2` 无 `stagnation_age` 感知、无倒车脱困动作，且遇到扶手/台阶夹角时过度保守减速陷入零前进死锁；同时训练序列 burn-in 削弱了起步前几秒的监督。
2. **掉头 `reverse`（2 次）**：`leg-0007` (`179.1m`)、`leg-0011` (`397.6m`) — 平台/岔口处视觉对称导致 180° 调头。
3. **偏航 `off_route`（2 次）**：`leg-0014` (`539.6m`)、`leg-0023` (`720.63m`，仅差 `1.2m` 过终点！)。
4. **物理翻车 `overturned_or_low`（1 次）**：`leg-0019` (`708.0m`) — 末段陡阶处唯一翻车。

---

## 3. `v3` 完美防卡死与高鲁棒性训练方案（Colab L4/A100）

吸收 `zxj_v015` 全部高价值设计并保持**严格零路线特权 + 原版 42.6M 3DGS + 双 Airy LiDAR**：

1. **无定位版机载停滞特征 (`stagnation_age_onboard`)**：
   - 在 `state` 向量中引入基于机载里程计/局部 BEV 位移滑窗的停滞计时器：`progress_clock` 每当局部净位移 `> 0.12 m` 重置，输出 `clip(now - last_move_t, 0, 15s) / 10s`，配合 ZXJ 风格高权重特征重构，让策略**真正感知自己被卡住**。
2. **受控倒车 + 斜率限幅动作空间**：
   - 放开慢速倒车脱困区间：`vx ∈ [-0.20, +0.45] m/s`，`vy = 0`，`wz ∈ [-0.60, +0.60] rad/s`。
   - 接入 ZXJ 的 `slew_command`（`dvx/dt ≤ 0.50 m/s²`，`dwz/dt ≤ 1.0 rad/s²`）叠加我方 `v2` 陡阶 IMU/BEV 限速包络。
3. **难段恢复课程 + 偏航扰动起步**：
   - 对 `v2` 的 6 大失效区间做 `55%` 定向重采样：`0–25m`（起步广场+首阶）、`170–188m`、`240–256m`、`390–406m`、`530–550m`、`685–722m`（终点前陡阶与冲线）。
   - 起步注入 `±40°` 偏航角扰动与 `±0.45 m` 横向偏移，强制学会回正与贴栏杆脱困。
   - 采用 ZXJ 的 `recorded_reset` 上下文掩码（保留起步前 `burnin` 帧的完整学习）与 `recovery_onset_weight = 6.0`（倒车/脱困触发瞬间加权）。
4. **Sim2Real 传感器与动力学域随机化（吸收 ZXJ `DepthNoise`）**：
   - **RGB**：亮度/对比度/色温抖动、运动模糊、随机 `8×8` cutout 遮挡。
   - **LiDAR BEV**：高程高斯噪声 (`σ=0.02m`)、点云随机丢弃 (`3–8%`)、随机 `6×6` 盲区遮挡、`1` 帧观测延迟。
   - **IMU & 动力学**：`pitch/roll` 零偏 (`±0.025 rad`)、动作尺度抖动 (`[0.85, 1.15]`)。
5. **防卡死/防掉头奖励塑形**：
   - 渐进式无进展惩罚（停滞超过 `3.0 s` 按线性递增扣分，鼓励及时小倒车+转向脱离死角）；
   - 倒车仅在前方阻塞/停滞时免罚，空旷平地无故掉头重罚 (`-4.0`)；
   - 冲过终点 `721.83 m` 给予明确终局奖励 (`+25.0`)。

---

## 4. M1 实机（Jetson Orin AGX）部署架构

代码位于 `m1_dreamer_nav/`，已完成在 `orin` (`100.68.24.27`) 的编译与真实 M1 录制数据离线闭环验证：

- **C++17 M1 SDK 桥接 (`cpp/m1_dreamer_sdk_bridge.cpp`)**：直连 `librobot_sdk.so` (`192.168.168.168:8082` UDP)，同时允许 **`WALK (2)` 与 `STAIR (9)`**，支持 `stair/walk/claim/move_vel/move/zero/release`，开启 **50 Hz IMU + MC 里程计回调**，内置 `400 ms` 失联零速看门狗与 `|roll|>35°/|pitch|>38°` 紧急停机。
- **零 JAX 机载感知 (`m1_dreamer_nav/bev_builder.py`)**：严格按 `nav4` 数学定义（`64×64`, `0.125m`, `1m` 圆盘平面拟合 + 双格阶跃检测 `support_mask`）与实机 `calibration_results.yaml` 外参构建双 Airy BEV，并实时计算无定位 `stagnation_age`。
- **三层安全与防卡死控制 (`m1_dreamer_nav/safety_controller.py`)**：DreamerV3 ONNX/TensorRT 策略输出 → `v2` IMU/BEV 陡阶包络 → ZXJ 斜率限幅 `slew_command` → 纯机载 LiDAR 净空校验的**防卡死微倒车+寻空转向脱困状态机**。
