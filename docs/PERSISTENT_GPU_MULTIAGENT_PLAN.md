# Persistent GPU 多模态通信数字孪生研究方案

## 目标

本方案面向服务器上的长程 persistent 运行。目标是把当前已经完成的天气、RIS、UAV、Sionna 信道、CIR/CFR、MATLAB/RFGPT 波形、信号分离恢复、网关和任务分配统一成一个可持续运行的物理层数字孪生系统。

每一轮实验都应形成一个不可变状态快照

```text
scene / material / weather / RIS / UAV trajectory
        + path-level channel / pathloss / CIR / CFR
        + transmitter IQ / receiver IQ / CSI / EVM / NMSE / SINR
        + gateway queue / station capability / load / energy
        ↓
multi-agent proposals
        ↓ contract admission and resource allocation
        ↓ GPU or CPU worker execution
        ↓ verification / rollback / report
        ↓ next experiment state
```

这是一项研究型 persistent 任务。它不应直接控制真实基站，也不应把未校准仿真结果当作现场事实。网关必须保留请求哈希、场景哈希、波形哈希、求解器版本、资源预算和结果回执。

## GPU 是否必须

GPU 不是当前最小正确性测试的必要条件。它是长程批量实验的推荐基础设施，也是以下工作达到可接受吞吐量的实际要求。

| 工作 | CPU | GPU |
|---|---:|---:|
| 配置解析、哈希、准入、回执核验 | 足够 | 不需要 |
| MATLAB/RFGPT 波形生成 | 通常由 MATLAB CPU 进程完成 | 不依赖 |
| 小规模单场景 Sionna RT 回归 | 可以 | 可选 |
| 多基站、多接收点、多帧路径追踪 | 很慢 | 推荐 |
| RIS 孔径积分、RIS 策略批量搜索 | 小规模可用 | 推荐 |
| 天气、轨迹、频率和 RIS 参数扫描 | 可以做少量 | 推荐 |
| Sionna PHY/PyTorch 训练或策略学习 | 不适合 | 必须 |
| 多智能体调度本身 | CPU 足够 | 不需要 |

结论是，**GPU 是 persistent 扩展的运行要求，不是单次 smoke test 的正确性要求**。服务器上应让 GPU worker 负责 Sionna/RIS/批量信号任务，让 CPU controller 负责队列、策略、日志和核验。第一轮建议使用一张 24 GB 以上 NVIDIA GPU。16 GB 可以做小规模任务，48 GB 或更大显存适合高分辨率 RIS、较深路径和多场景并发。

## 需要准备的仓库和资产

### 必要 Git 仓库

```bash
mkdir -p "$PERSISTENT_ROOT/repos"

git clone https://github.com/kygoyuan2004/DeepTelecom_Partial.git \
  "$PERSISTENT_ROOT/repos/DeepTelecom_Partial"

git clone https://github.com/kygoyuan2004/SionnaEM.git \
  "$PERSISTENT_ROOT/repos/SionnaEM"

git clone https://github.com/peagothedreamer/Blender-Sionna-Bridge.git \
  "$PERSISTENT_ROOT/repos/Blender-Sionna-Bridge"
```

| 仓库 | 用途 | 当前状态 |
|---|---|---|
| [DeepTelecom_Partial](https://github.com/kygoyuan2004/DeepTelecom_Partial) | 主流程、天气、RIS、UAV、联合仿真、网关和证据回执 | 必须固定到 `main` 的实际 commit |
| [SionnaEM](https://github.com/kygoyuan2004/SionnaEM) | Pathloss、CSI、CIR、CFR 和电磁场参考管线 | 建议作为独立 worker 和参考实现接入 |
| [Blender-Sionna-Bridge](https://github.com/peagothedreamer/Blender-Sionna-Bridge) | Blender 场景导出为 Sionna RT 可用资产 | 只有需要真实网格场景时才必须 |

### 官方运行时

当前主仓库声明的 RT 依赖是 `sionna-rt==2.2.1`、`drjit==1.5.0` 和 `mitsuba==3.9.1`。建议在服务器上直接安装这些固定版本，不要让多个 worker 自动升级版本。

- [NVIDIA Sionna](https://github.com/NVlabs/sionna)
- [NVIDIA Sionna RT](https://github.com/NVlabs/sionna-rt)
- [Sionna 2.2.1 installation guide](https://nvlabs.github.io/sionna/installation.html)

当前 DeepTelecom 信号和路径实验只需要 `sionna-rt`。如果后续要训练神经接收机、CSI 编码器或多智能体策略，再额外安装完整 Sionna/PyTorch，并按照服务器 CUDA 版本选择对应的 PyTorch wheel。

### RFGPT 和 MATLAB

当前工作区里的 `/Users/bohao/0_科研/202602_RFGPT` 没有可用的公开 Git remote 信息。服务器上不要假设它可以通过 `git clone` 得到。建议把该目录上传到受控的私有位置。

```bash
mkdir -p "$PERSISTENT_ROOT/private"
rsync -a --delete /path/to/202602_RFGPT/ \
  "$PERSISTENT_ROOT/private/202602_RFGPT/"
export DEEPTELECOM_RFGPT_ROOT="$PERSISTENT_ROOT/private/202602_RFGPT"
export DEEPTELECOM_MATLAB=/path/to/MATLAB/bin/matlab
```

MATLAB worker 需要 LTE Toolbox。波形生成可以在 CPU 节点完成，然后将 MAT 文件以哈希绑定的输入交给 GPU 信道 worker。MAT 文件和 RF-GPT 生成器不要提交到公开代码仓库。

## 推荐服务器环境

- Ubuntu 22.04 或 24.04
- Python 3.11 或 3.12
- NVIDIA 驱动可正常执行 `nvidia-smi`
- 16 个以上 CPU 线程
- 64 GB 以上内存
- 500 GB 以上 NVMe，单独存放 RT 缓存、实验结果和日志
- 24 GB 以上 NVIDIA GPU，设置独立的 `CUDA_VISIBLE_DEVICES`

服务器准备完成后执行

```bash
export PERSISTENT_ROOT=/data/persistent_rf_digital_twin
export REPO="$PERSISTENT_ROOT/repos/DeepTelecom_Partial"
export CUDA_VISIBLE_DEVICES=0
export DEEPTELECOM_GPU=1

nvidia-smi
python3.12 -m venv "$PERSISTENT_ROOT/.venv"
source "$PERSISTENT_ROOT/.venv/bin/activate"
python -m pip install -U pip wheel
cd "$REPO"
python -m pip install -e '.[rt,dev]'
python -m pip install 'sionna-rt==2.2.1' 'drjit==1.5.0' 'mitsuba==3.9.1'
```

如果要启用完整 Sionna PHY/SYS，再按官方 PyTorch 安装页选择与驱动匹配的 CUDA wheel。不要把 `pip install torch` 的默认版本直接用于生产 worker。

## GPU 验收

先确认 GPU 变体可以被 Mitsuba 和 Sionna RT 使用

```bash
source "$PERSISTENT_ROOT/.venv/bin/activate"
python - <<'PY'
import mitsuba as mi
mi.set_variant("cuda_ad_mono_polarized")
import sionna.rt
print("mitsuba variant:", mi.variant())
print("cuda backend: PASS")
PY
```

随后运行当前统一配置

```bash
cd "$REPO"
python -m deeptelecom joint validate \
  configs/persistent_multimodal_joint.yaml --device gpu

RUN="$PERSISTENT_ROOT/runs/baseline-$(date -u +%Y%m%dT%H%M%SZ)"
python -m deeptelecom joint generate \
  configs/persistent_multimodal_joint.yaml \
  --device gpu --out "$RUN"
python -m deeptelecom joint verify "$RUN"
```

若 GPU 验收失败，先保留错误日志并用 CPU 运行同一请求。CPU 结果用于判断配置或物理模型问题，GPU 结果用于判断驱动、显存或并发问题。

## 多智能体任务分工

第一版不要让所有 agent 直接调用求解器。建议固定以下角色。

1. **Planner agent** 读取目标和历史结果，生成下一批参数组合。
2. **Channel agent** 负责场景、天气、Pathloss、CSI、CIR、CFR 和 Sionna RT。
3. **RIS agent** 负责 RIS 状态、码本、聚焦策略和覆盖对照。
4. **UAV agent** 负责轨迹、旋翼散射、STFT 和多静态回波。
5. **Signal agent** 负责 RFGPT 波形、IQ 绑定、信号分离、EVM 和 NMSE。
6. **Gateway agent** 负责站点能力、队列、负载、优先级和回滚。
7. **Verifier agent** 负责哈希、回执、重放、资源预算和失败分类。
8. **Analyst agent** 只读取经过核验的结果，输出比较、图表和下一轮建议。

每个 agent 只能提交结构化任务合同。任务合同至少包含 `task_id`、输入哈希、场景、天气、RIS 状态、轨迹、频率、GPU 预算、输出目录和父任务 pin。物理 worker 不应接受未经过 admission 的自由格式命令。

## Persistent 队列和恢复策略

现有仓库已经有 `managed queue/start/retry/status/verify/replay` 和基于 manifest 的网关 allocator。服务器版应继续使用这些不可变目录，而不是只依赖内存队列。

```text
runs/
  queue/<task-id>/plan.json
  queue/<task-id>/task.json
  queue/<task-id>/logs/
  queue/<task-id>/result/
  reports/
  cache/sionna/
```

控制器循环应执行

```text
load queued tasks
→ check parent pin and resource budget
→ reserve GPU worker
→ run one task
→ verify manifest and tensors
→ publish succeeded or failed state
→ release worker
→ enqueue the next proposal
```

进程重启后只读取 `task.json` 和 `plan.json`。已经有 `result` 的任务必须先核验，不得重新覆盖。失败任务保留第一次错误和 GPU 日志，重试只能复用同一计划，不能偷偷改变输入。

## 第一阶段实验矩阵

先不要同时搜索所有参数。建议按下面顺序开启 persistent。

| 阶段 | 变化 | 主要输出 |
|---|---|---|
| P0 | GPU、依赖、版本和场景验收 | runtime manifest |
| P1 | 晴天与 25/50 mm/h 降雨 | pathloss、CIR、CFR、天气差异 |
| P2 | RIS 关闭、随机、聚焦和全带功率 | RIS gain、coverage、condition number |
| P3 | UAV 轨迹、旋翼参数和多静态站点 | echo、STFT、Doppler、bistatic metrics |
| P4 | 两条或多条独立波形，多点分离恢复 | pilot residual、rank、NMSE、EVM |
| P5 | 多智能体联合分配记录、估计、定位和 RIS 控制任务 | assignment、rollback、queue latency |
| P6 | 经过筛选的参数组合批量运行 | 可复现实验表和报告 |

建议的初始门限沿用当前已跑通的基线

- live Sionna RT 必须为 `true`
- 两条 MAT 必须是不同文件并保存 sample hash
- payload rank 至少为 2
- pilot residual 小于 `1e-3`
- 结果必须通过 `joint verify` 或 `signal verify`
- allocator rollback 必须为 `true`

这些是仿真回归门限，不是现场通信质量承诺。所有结果继续标记为 `physical_validation=unvalidated`，直到有独立测量或校准场景。

## 当前已完成和仍需实现的部分

已经完成的部分包括天气、RIS、UAV、Sionna RT、Pathloss/CIR/CFR 结果保存、两条 MATLAB 波形的多点恢复、网关分配、回滚和哈希回执。

仍需在服务器 persistent 任务中实现的部分包括 GPU worker pool、长程 controller、跨任务优先级学习、SionnaEM 的正式 Pathloss/CSI/CIR→CFR 适配、RIS 网格优化与真实场景校准，以及多 agent 的策略训练。当前 allocator 是确定性的规则策略，不应宣传为已经完成的学习型多智能体系统。

## 启动方式

先用 `tmux` 保持 controller 会话

```bash
tmux new -s persistent-rf
cd "$REPO"
source "$PERSISTENT_ROOT/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES=0
export DEEPTELECOM_GPU=1
export PYTHONUNBUFFERED=1

python -m deeptelecom capabilities | tee "$PERSISTENT_ROOT/logs/capabilities.json"
python -m pytest -q | tee "$PERSISTENT_ROOT/logs/regression.log"
```

通过 P0 后再启动 controller。第一版 controller 可以只调度一个 GPU worker，先确保断点恢复、证据核验和任务回滚正确，再增加并发 GPU。不要一开始就让多个 agent 同时修改同一个场景或结果目录。

## 重要边界

当前主仓库的 managed GPU budget 上限是 8192 MiB。若服务器 worker 需要使用 24 GB 以上显存，建议先直接用 `joint --device gpu` 验证，再单独修改并审查 managed policy 的显存上限。不要通过伪造预算字段绕过准入。

当前 SionnaEM 还不是主仓库的正式运行时依赖。服务器应把它作为独立参考 worker，先输出带版本和哈希的 Pathloss/CSI/CIR/CFR artifact，再通过 manifest bridge 接入统一状态。这样可以并行研究 Sionna RT 和 SionnaEM，而不会把两个求解器的结果误写成同一物理真值。

## 服务器交接指令

把本文件、当前仓库和 RFGPT 私有目录上传服务器后，可以把下面的指令交给服务器上的 persistent agent

```text
你是 persistent GPU 多模态通信数字孪生 controller。
先读取 docs/PERSISTENT_GPU_MULTIAGENT_PLAN.md，完成 P0，不要直接跳到大规模扫描。
固定 DeepTelecom_Partial、SionnaEM、Blender-Sionna-Bridge 的 commit，检查 nvidia-smi、Python、Sionna RT CUDA variant 和 GPU 显存。
创建 runs/queue、runs/results、logs、cache 目录。
先用 configs/persistent_multimodal_joint.yaml 做 GPU validate、generate、verify。
每个任务保存 plan、request hash、parent pin、runtime、manifest 和失败日志。
通过 P0 后按 P1 到 P6 顺序推进，每次只增加一个变量维度。
多智能体只能提交结构化 task contract，不能绕过 gateway admission，也不能覆盖已有结果。
遇到错误先保留日志，分类为配置、依赖、GPU、显存、场景、求解器或恢复问题，再决定是否 retry。
每个阶段完成后输出一份短报告，列出成功门限、失败任务、GPU 用时、显存峰值和下一阶段建议。
```

上传文档本身不会自动启动一个服务器进程。真正的 persistent 运行需要服务器上的 controller、worker 会话和持久化目录。建议先在 `tmux` 或作业调度系统中启动一个 controller，再逐步增加 GPU worker。
