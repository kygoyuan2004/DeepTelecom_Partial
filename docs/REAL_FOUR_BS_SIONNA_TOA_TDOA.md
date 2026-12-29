# 四基站真实波形 Sionna TOA/TDOA 实验

这份实验把四个相互独立的 RFGPT MATLAB LTE 波形绑定到四个基站，经过真实 Sionna RT 路径计算，在两个接收点恢复四路信号，然后把 Sionna 输出的最早路径时延交给统一的 physical-task 调度器。

## 可复现实验

先在 MATLAB 中生成四个独立波形。

```matlab
setenv('DEEPTELECOM_RFGPT_ROOT','/tmp/rfgpt');
addpath('/tmp/deeptelecom/scripts');
run_rfgpt_lte_four_waveforms('/tmp/rfgpt_lte_four');
```

运行主流程时，需要把 `DRJIT_LIBLLVM_PATH` 指向本机 LLVM 动态库。当前 CPU 环境的依赖路径来自 `deeptelecom_zijingang_rf_gateway/tools/llvm18`。

```bash
export DRJIT_LIBLLVM_PATH="$GATEWAY/tools/llvm18/llvm@18/18.1.8/lib/libLLVM.dylib"
export DYLD_LIBRARY_PATH="$GATEWAY/tools/llvm18/llvm@18/18.1.8/lib:$GATEWAY/tools/llvm18/zstd/1.6.0/lib"
export DRJIT_CACHE_DIR=/tmp/drjit-cache
export MPLCONFIGDIR=/tmp/mplcache
export PYTHONPATH=src

python scripts/run_multibase_signal_flow.py \
  --template src/deeptelecom/presets/signal_multibase.yaml \
  --scene-source /path/to/four_bs_scene_open/scene.xml \
  --waveform bs-001=/path/to/LTE_UL_000001.mat \
  --waveform bs-002=/path/to/LTE_UL_000002.mat \
  --waveform bs-003=/path/to/LTE_UL_000003.mat \
  --waveform bs-004=/path/to/LTE_UL_000004.mat \
  --out /path/to/signal-run \
  --localization-out /path/to/localization-run \
  --device cpu --max-depth 2
```

`--localization-out` 是新增的主流程接口。它读取 signal run 的 `manifest.json` 和 `data.npz`，检查 `live_sionna_rt=true`、四个独立 MAT 文件以及 `toa_s`、`tdoa_s`、`toa_valid`，随后提交每个接收点一个 TOA 任务和一个 TDOA 任务。

## 当前验证结果

本轮实际输出保存在项目上层的 `.tmp` 目录。

- 信号运行目录是 `.tmp/real_four_bs_sionna_open_integrated_20261229T1330Z`
- 定位运行目录是 `.tmp/real_four_bs_localization_integrated_20261229T1330Z`
- 信号运行目录中的 `integrated_result.json` 保存了信号和定位的联合结果
- 四个恢复源在两个接收点都为 `status=ok`
- 四个定位任务都成功，网关回滚校验通过
- TOA 平均位置误差为约 `1.54e-6 m`
- TDOA 平均位置误差为约 `1.76e-6 m`

这里的定位误差使用仿真中的 `rx_m` 作为诊断标签。当前场景是开阔平面、没有人为时钟噪声的基线，因此不能直接当作真实部署精度。真实部署还需要加入采样时钟偏差、NLOS、多径选择偏差和测量噪声，再进行误差曲线和鲁棒估计比较。
