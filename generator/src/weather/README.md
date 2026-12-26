# Weather attenuation for Sionna RT

The optional `--weather-config` flag applies ITU-R gas, rain and fog losses to individual rays before the monostatic echo is formed. Omitting the flag preserves the original generator.

## 使用生成器

在仓库根目录执行。原生成器可沿用现有环境。下列 CPU 示例使用 Python 3.11 和 [Sionna RT 2.0.1](../../requirements-weather.txt)，独立环境只需安装一次。Linux 使用 `.venv/bin/python` 和系统 LLVM。Windows 按本机的 LLVM 安装路径设置 `DRJIT_LIBLLVM_PATH`。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r generator/requirements-weather.txt
$env:DRJIT_LIBLLVM_PATH = (Resolve-Path 'C:/Program Files/LLVM/bin/LLVM-C.dll').Path
```

生成一个带 25 mm/h 降雨的 Étoile 样本并核验运动学。短例的 64 个快照全部独立求解。去掉 `--snapshot-override` 可使用原场景配置的帧数。部分 Windows LLVM 组合运行长序列时可能遇到 [JIT 符号解析问题](https://github.com/NVlabs/sionna/issues/1174)。

```powershell
$out = Join-Path 'generator/run' ('weather-' + [guid]::NewGuid())
.venv/Scripts/python.exe generator/src/build_rt_uav_stft_dataset.py --cpu --weather-config generator/config/weather-rain25.json --classes pitch30_v10 --samples-per-class 1 --snapshot-override 64 --rt-samples-per-src 8192 --rt-max-num-paths-per-src 262144 --root $out
.venv/Scripts/python.exe generator/src/verify_uav_kinematics.py --root $out --verify-only
```

- [示例配置](../../config/weather-rain25.json)独立于场景 YAML，使用 V/V 极化。倾角相对水平面，H 为 0°，V 为 90°。自动仰角取各段几何方向。启用天气须确认 `outdoor=true` 并关闭折射。不同工况使用不同输出目录。
- 不传配置，或只设 `weather.enabled=false`，均沿用原生成流程。晴雨对照时可以关闭传播衰减并保留接收机设置，例如 `{"weather":{"enabled":false},"noise_power":0,"stft_reference_db":-175}`。此时无需声明室外场景，程序仍记录 `weather_json`。
- `noise_power` 是复样本的期望噪声功率，单位为回波幅值的平方。省略时保留原始固定 SNR，设为 0 可关闭噪声。固定功率时，`noise_snr_db` 用指定方差计算，无噪声时为 `null`。`stft_reference_db` 只影响 PNG。绝对幅度对照使用 `S_complex` 和共用色标。`S_dB` 仍按样本峰值归一化。
- 生成器先对各条单程复系数乘以 $10^{-L/20}$，其中 $L$ 为该径损耗（dB）。同一散射点的多径相干求和得到 $h_i$。单基地回波为 $\sum_i w_i h_i^2$，其中已包含回程。采用大于 1 的快照步长时，未求解帧仍按原生成器插值。

## 断点续跑

使用 `--resume` 时，天气和接收机对照实验会先核对 `database/weather.json`。相同参数的 `25` 和 `25.0` 等价。自定义场景 XML 和材料 JSON 以文件名和 SHA-256 识别，可随目录移动。摘要只覆盖这两个文件。若替换外部网格，或旧版记录仅含自定义文件的绝对路径，请使用新的输出目录。

程序在写回前核对 CSV、JSONL 与各 NPZ 的 `metadata_json`，不加载信号数组。缺失的 JSONL 行和旧版字符串字段可由已登记的 NPZ 恢复。记录冲突、已登记的张量缺失或有张量却没有 CSV 记录时，程序停止并保留原文件。

## Python API

从 `generator/src` 导入。物理计算只依赖 NumPy。[标准、参数和适用范围](docs/standards.md)包含公式及数据来源。

```python
from weather import WeatherConfig, specific_attenuation, path_attenuation_db, extract_cir

cfg = WeatherConfig(enabled=True, rain_rate_mm_h=25, liquid_water_density_g_m3=0.05)
print(specific_attenuation(28e9, cfg).total)           # 4.74742 dB/km
print(path_attenuation_db(28e9, 200, cfg).total)     # 0.94948 dB

# paths = solver(scene, ...) at the current carrier
rays = extract_cir(paths, scene)
channel = rays.apply(cfg, outdoor=True)
a, absolute_tau_s = channel.a, channel.tau
cfr = channel.cfr([-120e3, 0, 120e3])  # subcarrier offsets in Hz
```

`WeatherConfig` 缺省关闭天气，示例按水平极化计算。气压为总压（hPa），温度用 K，水汽密度和液态水密度用 g/m³。气体与雨支持 1–1,000 GHz。雾限 1–200 GHz，高于此范围请关闭 `fog_enabled`。结果按 `gas`、`rain`、`fog`、`total` 分项返回。

可对同一 `rays` 多次应用不同工况。室内外混合路径需传入三个逐段暴露比例 `exposure=(gas, rain, fog)`。每条路径按发射端到接收端的顺序排列有效段，末尾补零。关闭天气时保留原始 CIR 系数和时延，计算 CFR 时仍排除无效路径。仅有绝对几何时延时可用 `apply_weather_to_cir`，有雨时须指定固定仰角。相对时延无法恢复总距离。NumPy 后处理不支持反向传播，也不模拟湿材料、偏振旋转或新散射径。

## 测试与标准验证

在仓库根目录执行。测试包含真实 Étoile 生成器、直射与镜面反射、合成及显式阵列、断点续跑和原有 NPZ 格式。

```powershell
.venv/Scripts/python.exe -m pytest -q generator/src/weather/tests --basetemp (Join-Path $env:TEMP ("weather-tests-" + [guid]::NewGuid()))
```

如需逐项误差表，在 `generator/src` 下运行验证模块并指定新目录。

```powershell
Push-Location generator/src
try {
    ../../.venv/Scripts/python.exe -m weather.validation --out ("../run/itu-" + [guid]::NewGuid())
} finally {
    Pop-Location
}
```

离线验证分别检查 3,214 项公式计算和 464 项表 5 印刷值。4、37、66 GHz 的垂直极化指数略超末位半单位，详见[标准依据](docs/standards.md)。验证程序将超差项写入 `validation_failures.csv`。三处已知偏差保留 `table5_status=FAIL`。若超差位置改变或有符号偏差相对基准变化超过 `1e-12`，验证命令以非零状态退出。pytest 另核对工作簿三个大气层的 9 个气体衰减值。只有从 ITU 原件重新提取样本才需要 openpyxl 和 PyMuPDF，见[提取脚本](references/validation/extract.py)与[来源及校验值](references/validation/sources.json)。
