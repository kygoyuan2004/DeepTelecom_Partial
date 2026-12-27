# 双基站波形与信号恢复

[首页](../README.md) · [双站配置](../configs/signal.yaml) · [城市配置](../configs/signal_munich.yaml)

## 先验证接收流程

```powershell
deeptelecom signal demo qpsk --out outputs/qpsk
```

该命令使用已知信号做基础检查。实际场景传播需要[射线追踪依赖](acceptance.md)。

```powershell
deeptelecom signal run --template configs/signal.yaml --out outputs/iq
deeptelecom verify outputs/iq
```

结果保留未扩频叠加和扩频接收数据。恢复使用已知码本、帧结构和定时。EVM 描述这些条件下的载荷恢复误差。接收机不能据此从任意原始混合 IQ 中盲分离发射源。

## 接入 MATLAB LTE

已有两路 MAT 文件时可直接运行下一段。需要自行生成时，将 `DEEPTELECOM_RFGPT_ROOT` 指向已安装的本地 RF-GPT，准备 MATLAB 和 LTE Toolbox，运行以下命令。

```powershell
matlab -batch "addpath('scripts'); run_rfgpt_lte_two_waveforms('outputs/lte')"
```

示例文件使用复波形 `y` 与采样率 `Fs`。两路信号应具备相同采样率和不同的有效载荷。下面从每路取 2,048 点，使用加窗 sinc 分数时延。

```powershell
deeptelecom signal flow --scene-profile munich --kernel sinc --num-samples 2048 --waveform-a outputs/lte/train/LTE_UL_000001.mat --waveform-b outputs/lte/train/LTE_UL_000002.mat --out outputs/recovery
deeptelecom verify outputs/recovery
```

保存运行返回的 `signal_sha256`。使用 `deeptelecom signal diagnose outputs/recovery --expect-sha256 <摘要>` 查看波形的频带占用。接收误差与发射频谱是不同指标。默认矩形扩频可能带来明显带外能量。原始 IQ、绑定的配置、调度和结果目录均应在本地妥善保管。
