# DINO-JEPA 真机部署交付包（福耀支架抓取与 180° 翻面）

<p>
  <a href="../../README_ZH.md">← 返回 DINO-JEPA 主文档</a> ·
  <a href="../README.md">PiPER 模块说明</a>
</p>

本交付包包含已完成正式训练与在线 RL/HG-DAgger 微调的 **`DINO-JEPA`（44.95M 纯 Transformer JEPA 世界-动作模型）** 最优权重与**完全离线的独立推理框架**（本仓库内位于 `piper/deploy/`）。

- **零仿真引擎依赖**：无需安装 Isaac Sim、PyBullet 或 ROS。
- **100% 纯离线运行**：已内置最小化 `dinov2_local` 网络定义（`vendor/dinov2_local`）与 `piper_description.urdf`（纯 NumPy 正运动学），工控机断网即可加载权重与推理。
- **仿真基线表现（Isaac Sim 4.5 RTX PBR + 240 Hz PhysX TGS，80 回合未见种子）**：
  - 全域随机化（`DR=1.0`，JEPA-MPC `K=20`）：综合 **80.0%**（`+Z` 直接搬运 **90.0%**、`-Z` 180° 翻面 **70.0%**、抬升率 **90.0%**、正反面初始识别 **100.0%**、零碰桌率 **85.0%**、平均落点误差 **3.88 cm**）。
  - 越界 1.5× 压测（`DR=1.5`）：综合 **60.0%**（正反面识别 **100.0%**）。
  - 单次重规划耗时：约 **195 ms**（每 `0.8 s` 动作块重规划一次，实时裕度 4 倍）。

---

## 一、目录结构

```text
piper_jepa_v5_deploy_pkg/
├── README_真机部署指南.md          # 本部署说明
├── requirements.txt                # 精简依赖清单
├── inference.py                    # 核心推理类 PiperJEPAInference（10 Hz 闭环控制 + 限幅安全保护）
├── verify_package.py               # 100% 离线自检与 GPU 延迟压测（接真机前必跑）
├── check_camera_alignment.py       # 真机双目视角对齐 & 实时正反面/B4-R 感知验证工具（不动机械臂）
├── run_real_piper.py               # AgileX PiPER + 末端 D435 + 顶视相机 10 Hz 真机运行脚本
├── weights/
│   └── piper_jepa_v5_stage2_best.pt  # 最终最优 fp32 EMA 推理权重（180 MB）
├── models/
│   ├── jepa_lewam.py               # DINO-JEPA 模型定义（离线加载 vendor/dinov2_local）
│   ├── transformer_blocks.py       # RoPE / QK-Norm / AdaLN-Zero / Cross-Attn DiT 模块
│   ├── mpc_controller.py           # 安全门控潜空间 JEPA-MPC 控制器（K=20, stride=8）
│   └── piper_fk.py                 # 纯 NumPy 精确正运动学（读取 assets/piper_description.urdf）
├── vendor/
│   └── dinov2_local/               # 离线 DINOv2-S/14 源码（无需联网下载）
└── assets/
    ├── piper_description.urdf      # 松灵 PiPER 运动学 URDF
    ├── ref_overhead_wrist_minusZ.png  # 顶视+腕视标定参考图（-Z 朝上，需翻面）
    ├── ref_overhead_wrist_plusZ.png   # 顶视+腕视标定参考图（+Z 涂层朝上，直接搬运）
    ├── sample_val_episodes.npz     # 离线自检样本（-Z 与 +Z 真实验证帧）
    ├── robustness_benchmark_v5.png # 4 套件鲁棒性评测柱状图
    └── robustness_report_v5.json   # 4 套件完整评测原始数据
```

---

## 二、真机硬件与桌面布局要求

以 **PiPER 机械臂底座中心为世界原点**（`+X` 朝正前方、`+Y` 朝左、`+Z` 朝上，桌面为 `Z = 0`）：

| 部件 | 标称参数 / 安装位置 | 关键注意事项 |
| :--- | :--- | :--- |
| **机械臂** | 松灵 AgileX PiPER（6-DOF + 原厂平行夹爪） | **夹爪指尖内侧务必粘贴硅胶/橡胶防滑垫**（仿真静摩擦 `1.15–1.80`，180° 翻转靠摩擦力防滑脱） |
| **腕部相机（必需）** | 末端 `link6` 上安装 D435（仅取 RGB），相对 `link6` 偏移 `(-5.5, 0, +3.5) cm`，朝向 `(0, 0, +24) cm`，`FOV ≈ 60°` | 夹爪张开时两根指尖应位于画面底部左右两侧，视野无严重遮挡 |
| **顶视相机（必需，仅需 1 个）** | 桌面正上方 `(X=42 cm, Y=0 cm, Z=82 cm)` 垂直俯拍 `(41, 0, 0)`，`FOV ≈ 55°` | 普通 USB 彩色相机或 D435（仅取 RGB）均可；**画面中底座在正下方、绿板在左、工件在右** |
| **绿色目标放置板（建议保留）** | 中心 `(X=42 cm, Y=+18 cm)`，尺寸 `32 cm (X向) × 24 cm (Y向)` | 打印哑光带细白边绿卡纸或绿色防静电垫贴于桌面，避免镜面强反光 |
| **工件摆放区** | 右侧 `X ∈ [34, 50] cm, Y ∈ [-24, -10] cm` | `B4-R` 卡扣一侧大致面向机械臂（`-Z` 朝上偏航约 `32°~112°`，`+Z` 朝上约 `-148°~-68°`） |
| **初始姿态 `q_home`** | `[0.0, 0.55, -0.95, 0.0, 0.85, 0.0]` rad | 每次回合开始前回到此姿态，避免机械臂遮挡顶视相机中的工件 |

> **说明**：仿真演示视频左侧的 3D 斜拍全景相机仅用于录屏展示，**不输入模型**，真机无需架设第二个场外相机。

---

## 三、标准上机测试四步流程（安全优先）

### 第 1 步：安装依赖并运行 100% 离线自检
建议环境：Python 3.10+、NVIDIA GPU（显存 ≥ 4 GB，推荐 RTX 3060 及以上；CPU 亦可运行但延迟较高）。
```bash
pip install -r requirements.txt
python verify_package.py
```
正常输出应显示：`[OK] ALL OFFLINE CHECKS PASSED!`，且 FK 误差 `< 0.1 mm`、`-Z` 识别 `P(Coated UP) ≈ 0.00`、`+Z` 识别 `P(Coated UP) ≈ 1.00`。

### 第 2 步：真机相机对齐与感知验证（不动机械臂）
```bash
python check_camera_alignment.py --top-cam 0 --wrist-serial ""
```
窗口左侧为实时裁剪的 `192×192` 顶视/腕视画面，右侧为仿真参考图：
- 按 **`t`** / **`w`** 旋转顶视/腕视画面 90°，直至与参考图方向一致（底座在下、绿板在左、工件在右），记下最终 `--top-rot` 与 `--wrist-rot` 角度。
- 把工件分别以 **`-Z` 朝上** 和 **`+Z`（8 个灰色涂层垫片面）朝上** 放在右侧抓取区，确认实时 HUD：
  - `-Z` 朝上时 `P(Coated UP) < 0.15`；`+Z` 朝上时 `P(Coated UP) > 0.85`；
  - `Pred B4-R World (cm)` 与实际 `B4-R` 卡扣相对底座的 `(X, Y)` 位置误差大致在 `2~3 cm` 内。

### 第 3 步：空跑干运行（`--dry-run`，不下发 CAN 控制指令）
```bash
python run_real_piper.py --dry-run --top-cam 0 --top-rot 0 --wrist-rot 0
```
确认 10 Hz 循环稳定、关节目标指令平滑无跳变、HUD 正常刷新。

### 第 4 步：限速上电真机实测
首次上电务必保持较低步幅限幅（`--max-dq 0.12`、`--speed-pct 25`），手随时准备急停开关；空载验证动作方向完全正确后再放入工件，验证平顺后可逐步提高至 `--max-dq 0.20 --speed-pct 45`：
```bash
# 推荐：JEPA 世界模型 MPC 模式（K=20，抗干扰最强，仿真全 DR 80%）
python run_real_piper.py --can can0 --top-cam 0 --top-rot 0 --wrist-rot 0 --mode mpc --max-dq 0.12 --speed-pct 30

# 可选：纯策略极速模式（K=1，不进行世界模型多轨迹择优）
python run_real_piper.py --can can0 --top-cam 0 --top-rot 0 --wrist-rot 0 --mode policy --max-dq 0.12 --speed-pct 30
```

---

## 四、直接集成到自有控制框架的 Python API 示例

如果贵方已有独立的 ROS2 / C++ / Python 机械臂控制主循环，可直接调用 `PiperJEPAInference`（保持 **10 Hz** 节拍调用 `step_control`，内部自动处理 `observe()` 连续帧缓存、`exec_stride=8` 块重规划、URDF 限位与单步限幅）：

```python
import numpy as np
from inference import DeployConfig, PiperJEPAInference

engine = PiperJEPAInference(DeployConfig(
    device="cuda",
    policy_only=False,            # False = JEPA-MPC (K=20, 推荐); True = Policy-Only (K=1)
    exec_stride=8,                # 重要：必须保持 stride=8（0.8s 块执行），切勿设为 1~2 避免预抓取停滞
    max_dq_per_step_rad=0.18,     # 单步 0.1s 最大关节增量安全限幅（弧度）
    input_is_bgr=True,            # 若传入 OpenCV BGR 图像设为 True，RGB 设为 False
    top_rot_cw_deg=0,             # 按第 2 步标定结果填写
    wrist_rot_cw_deg=0,
))

engine.reset()  # 每回合在 q_home 处调用一次

# 10 Hz 控制循环（每 100 ms 调用一次）：
# top_img, wrist_img: 任意分辨率 HxWx3 uint8 图像
# q_rad (6,), qd_rad_s (6,): 关节角（弧度）与角速度（弧度/秒）
# grip_width_m: 当前双指总开距（米，0.0 = 闭合，0.050 = 张开 50 mm）
q_cmd_rad, grip_width_cmd_m, diag = engine.step_control(
    top_img, wrist_img, q_rad, qd_rad_s, grip_width_m
)
```

---

## 五、常见问题排查（FAQ）

1. **为什么 `exec_stride` 必须设为 `8`（不要改成 `1` 或 `2`）？**
   模型输出 `16` 步（`1.6 s`）动作块；在预抓取减速点附近前 `2` 步增量极小，若每 `1–2` 步重规划会反复截断后半段的下探夹紧动作导致在工件前悬停。`stride = 8` 既保证 10 Hz 视觉上下文连续刷新（内部每步都调用 `observe()`），又确保完整执行下探夹紧与翻转动作。
2. **如果真机出现系统性位置偏移（例如总是偏左 1.5 cm）怎么办？**
   首先用 `check_camera_alignment.py` 检查顶视相机安装位置与画面中心是否对准 `(X=42 cm, Y=0 cm)` 以及桌面高度是否为 `Z=82 cm`。若硬件安装有轻微偏差且真机镜头畸变明显，建议遥操作采集 **20–40 条真机成功轨迹** 混入原仿真数据做 300–500 步微调即可彻底消除 Sim2Real 残差。
3. **夹爪开合单位注意**：
   本模型将 `grip_norm = 1.0` 映射为平行双指**总开距 `50 mm`（`0.050 m`，即单指 `25 mm`）**、`0.0` 映射为完全闭合。`PiperSDKAdapter` 中已按 `piper_sdk` 的微米单位（`0 ~ 50000`）换算；若现场固件版本夹爪标度不同，请先在 `--dry-run` 下核对 `GetArmGripperMsgs()` 读数。
