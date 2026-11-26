# `m1_dreamer_nav`: M1 实机 DreamerV3 登阶导航部署与 `v3` 防卡死训练包

本目录包含面向 **Jetson Orin AGX + M1 实机 (`[Stair]` 登阶模式 + `[Walk]` 行走模式)** 的端到端导航部署运行时、与队友 `ZXJ (zxj_v015)` 的深度对比报告，以及面向 **Colab L4/A100 `v3` 防卡死高鲁棒性训练** 的升级配置与导出工具。

## 核心设计红线
- **严格零路线/零定位特权**：`state[5:7] = 0.0`、`bev_aux[..., 1] = 0`，不依赖易漂移的全局里程计坐标。
- **保留 RGB + 双 Airy LiDAR BEV**：`64×64` 前视 RGB + 精确对齐 `nav4` 的 `64×64` 双 Airy LiDAR BEV（`0.125 m/cell`，`1.0 m` 圆盘平面拟合 `support_mask`）。
- **四重防翻车 + 防卡死安全链**：
  1. C++17 SDK 桥接硬限幅 + `450 ms` 失联零速看门狗 + 倾角熔断（`|roll|>35°` / `|pitch|>38°`）。
  2. `v2` 纯机载 IMU/BEV 陡阶限速包络（MATRiX 实测翻车 `16 → 1`）。
  3. 吸收 `zxj_v015` 的物理命令斜率限幅 (`slew_command`: `0.5 m/s²`, `1.0 rad/s²`)。
  4. 纯机载无定位 `stagnation_age` 监测 + LiDAR 净空校验的**微倒车+寻空转向脱困状态机**。

## Jetson Orin 快速部署与验证

### 1. 编译 M1 SDK C++17 桥接并自检
```bash
bash scripts/build_bridge.sh
```

### 2. 真实 M1 录制帧 + 压力测试离线验证（无需开机）
```bash
PYTHONPATH=. /usr/bin/python3 -m m1_dreamer_nav.replay_verify \
  --config config/m1_dreamer_stair.yaml \
  --evidence-dir ~/codex4nav/track_nav_ws/evidence/red_lidar_20260917
```

### 3. 实机观察模式（只感知与策略预览，不下发控制权）
```bash
bash scripts/run_m1_dreamer.sh --rtsp-fallback
```

### 4. 实机登阶运动模式（需现场触发 start）
```bash
# 终端 1：启动运动节点（自动连接 192.168.168.168:8082，仍等待 start 指令）
bash scripts/run_m1_dreamer.sh --enable-motion --mode stair --rtsp-fallback

# 终端 2：现场启停控制
source ~/codex4nav/track_nav_ws/scripts/env.sh
ros2 service call /m1_dreamer/start std_srvs/srv/Trigger '{}'
ros2 service call /m1_dreamer/pause std_srvs/srv/Trigger '{}'
ros2 service call /m1_dreamer/stop  std_srvs/srv/Trigger '{}'
```

## 文档与 `v3` 训练升级
- 深度对比与 `v3` 架构设计：[docs/COMPARISON_ZXJ_V015_VS_V2_V3.md](docs/COMPARISON_ZXJ_V015_VS_V2_V3.md)
- `v3` 防卡死信号、域随机化与 Colab 课程配置：`training_v3/`
