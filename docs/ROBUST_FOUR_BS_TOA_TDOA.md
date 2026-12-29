# 四基站鲁棒 TOA/TDOA 实验

本实验在四基站 live Sionna manifest 上保留最早路径作为 clean 参考。对两个接收点的部分链路，将 Sionna artifact 中的第二条路径作为 NLOS 到达，再加入可控的额外正延迟、接收机时钟偏差和高斯测量噪声。随后比较普通最小二乘和鲁棒非线性最小二乘。

## 主流程命令

在四基站信号主流程上直接加入鲁棒实验。

```bash
python scripts/run_multibase_signal_flow.py \
  --template src/deeptelecom/presets/signal_multibase.yaml \
  --scene-source /path/to/four_bs_scene_open/scene.xml \
  --waveform bs-001=/path/to/LTE_UL_000001.mat \
  --waveform bs-002=/path/to/LTE_UL_000002.mat \
  --waveform bs-003=/path/to/LTE_UL_000003.mat \
  --waveform bs-004=/path/to/LTE_UL_000004.mat \
  --out /path/to/signal-run \
  --localization-out /path/to/clean-localization \
  --robust-localization-out /path/to/robust-localization \
  --timing-noise-std-s 1e-9 \
  --clock-bias-ns 35 \
  --nlos-fraction 0.25 \
  --nlos-extra-ns 120 \
  --robust-loss cauchy \
  --robust-f-scale-m 0.2 \
  --device cpu --max-depth 2
```

也可以直接运行 `scripts/run_robust_toa_tdoa_experiment.py`，输入已有的 live Sionna `manifest.json`。

## 本轮结果

本轮完整输出保存在 [联合结果](../../../.tmp/real_four_bs_robust_integrated_20261229T1522Z/integrated_result.json) 和 [鲁棒实验目录](../../../.tmp/real_four_bs_localization_robust_20261229T1522Z) 中。

| 方法 | Clean 平均误差 | 受损普通最小二乘 | 受损鲁棒估计 |
| --- | ---: | ---: | ---: |
| TOA | `1.54e-6 m` | `236.97 m` | `18.41 m` |
| TDOA | `1.76e-6 m` | `264.47 m` | `24.66 m` |

普通最小二乘会让少数严重 NLOS 观测牵引整个几何解。Cauchy 损失会降低大残差的权重，因此在本轮中 TOA 平均误差下降约 `92.2%`，TDOA 平均误差下降约 `90.7%`。

这仍然是受控仿真鲁棒性实验。误差使用 manifest 中的 `rx_m` 作为诊断标签，真实部署还需要加入时钟漂移、基站同步误差、更多 NLOS 比例和不同场景几何，并进行多随机种子统计。

用相同参数额外测试了 5 个随机种子。TOA 平均误差从普通估计的 `175.91 m` 降到鲁棒估计的 `28.41 m`，TDOA 从 `188.85 m` 降到 `27.97 m`。五个种子中有三个种子的鲁棒估计优于普通估计，说明四个锚点下仍存在几何和异常链路组合敏感性，后续需要加入更多基站或 RANSAC/锚点剔除策略。
