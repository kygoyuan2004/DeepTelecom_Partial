# 真实 MATLAB 波形与 Sionna 信道实验报告

## 实验目标

本实验验证 DeepTelecom 中的通信物理层链路

```text
RFGPT MATLAB 波形
        ↓
真实 Sionna RT 场景与 PathSolver
        ↓
路径级 pathloss、CIR 和 CFR
        ↓
signal_channel 多基站传播
        ↓
多个接收点的导频估计与源分离
        ↓
每个基站波形的恢复 IQ
```

实验使用两个独立的 RFGPT LTE 上行波形，两个基站和两个接收点。每个接收
点同时接收两个基站的信号，恢复阶段使用正交导频估计每条链路，再对数据
部分进行多径均衡和源分离。

## 可复现配置

| 项目 | 配置 |
| --- | --- |
| MATLAB | R2025b Update 7 |
| RFGPT 波形 | UL_RMC，3 MHz 配置 |
| 波形文件 | `LTE_UL_000001.mat` 和 `LTE_UL_000002.mat` |
| 采样率 | 3.84 MHz |
| 每个波形长度 | 38,400 个复采样点 |
| 载频 | 3.5 GHz |
| Sionna 场景 | 本地 Zijingang bridge XML 场景 |
| PathSolver | `llvm_ad_mono_polarized` |
| 最大反射深度 | 2 |
| 导频长度 | 256 个采样点 |
| 接收噪声标准差 | `1e-7` |
| 恢复 payload | 每个波形前 2,048 个采样点 |
| 随机种子 | RFGPT 42，场景 41，导频 91，传播 20261227 |

RFGPT 入口显式关闭并行池，保证同一 MATLAB 版本和配置下的 MAT 文件字节
级波形数据可复现。MAT 文件容器本身可能包含生成时间元数据，因此 manifest
同时记录文件哈希和去除容器元数据后的 `sha256_samples`。

MATLAB 波形由
`scripts/run_rfgpt_lte_two_waveforms.m` 生成。真实信道和恢复实验由
`examples/signal_channel_demo/run_real_sionna_rfgpt_e2e.py` 完成。

## 一键复现步骤

在 `DeepTelecom_Partial` 目录执行

```bash
cd $DEEPTELECOM_REPO

HOME="$HOME" USER="$USER" LOGNAME="$LOGNAME" \
  $DEEPTELECOM_MATLAB -batch \
  "run('scripts/run_rfgpt_lte_two_waveforms.m')"

$DEEPTELECOM_GATEWAY_ROOT/.venv_gateway312/bin/python \
  examples/signal_channel_demo/run_real_sionna_rfgpt_e2e.py \
  --waveform-a scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000001.mat \
  --waveform-b scripts/artifacts/rfgpt_lte_matlab_two/train/LTE_UL_000002.mat \
  --output $DEEPTELECOM_TMP/deeptelecom_main_signal_flow_final_stable3 \
  --scene-profile bridge --max-depth 2 --pilot-length 256
```

脚本会自动加载工作区内的 LLVM 和 zstd 运行库。运行结束后，
`manifest.json` 保存波形哈希、场景来源、路径形状、每条链路的 pathloss、
CFR 和恢复指标。

## 实际结果

### 接收点指标

| 接收点 | 导频拟合残差 | 平均数据块拟合残差 | BS-001 EVM | BS-002 EVM |
| --- | ---: | ---: | ---: | ---: |
| point-001 | 0.0850% | 4.392% | 0.369% | 2.551% |
| point-002 | 0.0938% | 4.259% | 0.402% | 1.890% |

BS-001 的 NMSE 分别为 `1.3644e-5` 和 `1.6145e-5`。BS-002 的 NMSE 分别为
`6.5089e-4` 和 `3.5736e-4`。两个 MAT 文件的归一化互相关为 `0.0928`，
说明本轮实验使用了两个内容独立的波形。

### Sionna 路径结果

Sionna 返回的路径系数张量形状为 `[2, 1, 2, 1, 10, 1]`，时延张量形状为
`[2, 2, 10]`。四条基站到接收点链路分别保留 7、4、9 和 6 条有效路径。
每条链路均保存了路径级增益、连续时延、pathloss 和 512 点 CFR。

## 网关闭环接口

实验结果可以作为网关状态的一部分写入
`agentic_gateway/allocator.py` 的任务分配上下文。建议网关周期携带以下
字段

```text
experiment_manifest
waveform_sha256[base_station]
scene_source
pathloss_db[receiver, base_station, path]
channel_estimation_residual[receiver]
evm_rms[receiver, base_station]
recovered_iq_artifact[receiver, base_station]
```

网关智能体可以据此选择记录 IQ、估计信道或重复采样等任务。物理链路结果
应先通过 manifest 哈希绑定，再交给任务分配器，避免智能体使用过期信道或
波形状态。

## 当前实现边界

本轮实验已经使用真实 Sionna RT 路径和真实 MATLAB 复波形。当前恢复模型仍
采用已知正交导频和线性分数时延滤波。以下物理因素尚未纳入本轮指标

- 载波频偏和采样时钟偏差
- MIMO 阵列校准与极化耦合
- 真实射频功率标定和接收机量化
- 天气引起的时变传播损耗。当前稳定基线未启用天气，live runner 已支持
  `--weather-config generator/config/weather-rain25.json` 的 ITU-R 气体、降雨和雾衰减
- 导频未知时的盲分离
- 多时刻移动场景中的路径更新

因此当前结果证明的是软件主链路和数据契约。天气模块已经接入 live runner，
但本报告中的稳定基线没有启用天气。下一阶段应在同一 manifest 契约下运行
晴天、降雨和雾工况，加入时间变化信道、时钟偏差和多智能体任务闭环，再评估
鲁棒恢复和任务完成率。

## 产物索引

- 实验清单
  `$DEEPTELECOM_TMP/deeptelecom_main_signal_flow_final_stable3/manifest.json`
- MATLAB 波形目录
  `$DEEPTELECOM_REPO/scripts/artifacts/rfgpt_lte_matlab_two/train/`
- Sionna 链路产物目录
  `$DEEPTELECOM_TMP/deeptelecom_main_signal_flow_final_stable3/artifacts/`
- 网关任务分配预览
  `$DEEPTELECOM_TMP/deeptelecom_main_signal_flow_final_stable3/allocator_preview.json`
- MATLAB 许可证与缓存说明
  [`MATLAB_LICENSE_SETUP.md`](MATLAB_LICENSE_SETUP.md)
