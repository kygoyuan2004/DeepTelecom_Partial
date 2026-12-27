# RIS 配置、优化与校准

[首页](../README.md) · [面板模板](../configs/ris_blocked.yaml) · [阵列模板](../configs/ris_mimo.yaml)

## 优化受遮挡链路

```powershell
deeptelecom ris optimize configs/ris_blocked.yaml --out outputs/focus
deeptelecom ris verify-program outputs/focus
deeptelecom verify outputs/focus/result
```

检查 `commands.csv` 中的单元指令和 `optimized.json` 中的配置。示例面板为 16 × 16，共 256 个单元。只有提供电压响应表时才会输出对应电压。载波上的最优码可能无法最大化全带宽功率。

|配置项|设置方法|
|---|---|
|`position_m`、`normal`|给出面板中心和正面朝向，先确认收发端位于可照射侧|
|`rows`、`columns`、`spacing_m`|决定单元数和物理间距。改变网格密度时注意孔径是否也发生变化|
|`bits`、`amplitude`|相位位数和反射幅度。2 bit 对应四种离散相位|
|`mode`、目标站与端口|聚焦模式基于指定链路，多个终端共享一套面板指令|
|`motion.update_every`、`latency_frames`|在联合配置的运动段设置更新间隔和控制延迟，单位为帧|

## 检查面板对附近接收点的影响

```powershell
deeptelecom ris map outputs/focus/optimized.json --x-m 5.5 11.5 --y-m -4 2 --z-m 1.5 --threshold-dbm -65 --out outputs/plane
deeptelecom ris verify-map outputs/plane
```

在同一高度和门限下分别查看新增覆盖与失去覆盖的点。反射场和原有场相干相加，个别点功率可能降低。近掠射、复杂多径、互耦或天线极化失配时，应通过独立观测评估模型误差。

## 用固定链路的二值 CSI 进行校准

以下示例生成合成输入，演示训练、留出评估与候选指令预测。使用自有数据时，按[示例](../examples/ris_csi.py)保持复数维度、单元接线顺序、相位参考和子载波顺序一致。

```powershell
python examples/ris_csi.py --out outputs/csi
deeptelecom ris fit-csi outputs/csi/train.npz --holdout outputs/csi/holdout.npz --out outputs/fit
deeptelecom ris predict-csi outputs/fit/profile.npz --commands outputs/csi/candidates.npz --out outputs/selection
```

训练与留出应按指令划分。同一指令的重复采样放在同一组。换位置、设备、频段或参考增益时重新标定。逐单元响应、固定链路 CSI 和接收功率偏置三种校准对应不同观测量，不能互换。功率读数接口见 `deeptelecom calibration --help`。
