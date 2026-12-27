# 配置场景与调用 SDK

[首页](../README.md) · [参数表](parameters.md) · [配置示例](../configs/) · [校验规则](../schemas/)

所有 `*.schema.json` 文件使用 JSON Schema Draft 2020-12，并提供稳定的 `$id`。跨文件引用（例如 `deeptelecom-sample-v1` 对 `config-v1` 的引用）应将 `schemas/` 目录注册到校验器的 URI resolver。平台 bundle 元数据使用 [`deeptelecom-sample-v1.schema.json`](../schemas/deeptelecom-sample-v1.schema.json)，上游 UAV 数据集 sidecar 保留在 [`sample-v1.schema.json`](../schemas/sample-v1.schema.json)。`schemas/generate.json` 是给网页导出的包装文件，其真正 schema 位于 `schema` 字段。

从最接近的模板开始。改动配置前复制到新文件，保留原模板便于比较。

|要生成的数据|建议模板|主要设置|
|---|---|---|
|直达、遮挡、反射路径|[室内](../configs/indoor.yaml) · [遮挡](../configs/blocked.yaml) · [反射](../configs/reflector.yaml)|场景边界、表面、收发阵列、传播开关|
|多站观测同一 UAV|[双站](../configs/uav.yaml) · [多机](../configs/uav_fleet.yaml)|轨迹、转速、俯仰、采样和天气|
|面板与通信链路|[遮挡下的 RIS](../configs/ris_blocked.yaml) · [多天线](../configs/ris_mimo.yaml)|面板位置、法向、相位量化和端口|
|同步通信与感知|[基础联合](../configs/joint.yaml) · [空地联合](../configs/joint_air.yaml) · [城市 RT](../configs/joint_city.yaml)|共用时钟、频率、运动节点、机载 UE、雷达与 RIS|
|双基站时域 IQ|[双站](../configs/signal.yaml) · [城市](../configs/signal_munich.yaml)|波形、采样率、端口、时延核与接收码|

## 从单频改为双频

```powershell
deeptelecom preset joint_air --out air.yaml
deeptelecom validate air.yaml
deeptelecom generate air.yaml --out outputs/air
deeptelecom verify outputs/air
```

打开 `air.yaml`。在 `link` 中配置场景、无线参数和设备，在 `motion` 中指定多个频率和逐帧运动，在 `uav` 中设置飞行与旋翼。模板同时给出 3.5 GHz 和 28 GHz、移动 BS、地面 UE 和机载接收机。

- 坐标采用场景局部直角坐标系，`position_m` 按 x、y、z 排列，高度为 z。名称在节点、轨迹、服务站、目标端口中须一致。经纬度要先转换到场景坐标系。
- 平台模板的频率、带宽和采样率用 Hz，功率用 dBm。官网导出的城市文件按其 `frequency_ghz` 和 `bandwidth_mhz` 字段读取。保留原单位。
- 对单频联合任务，`link.radio.frequency_hz` 给出载频。使用 `motion.carriers_hz` 时，首项与该载频保持一致。载频改变后重新求解传播与材料响应。
- `antenna` 与 `rx_antenna` 分别给出发射和接收阵列。行列数、方向图、极化影响端口数量与场强。改变端口后要核对 RIS 目标端口。
- `motion.nodes` 的键引用 BS 或 UE。通过 `air_receivers` 将机载接收机绑定到 UAV。线性轨迹的端点保存在 `points_m`。在同一时间段内联合配置通信帧与雷达采样。
- `scene.surfaces` 定义室内表面。使用内置城市或自己的场景前，先检查几何坐标、材质有效频率和计算预算。缺少模型依赖、材料越界或未知参数会导致拒绝。

## Python 示例

```python
import deeptelecom as dt

config = dt.load_config("configs/ris_blocked.yaml")
config.ris.bits = 3
dt.validate(config)
result = dt.generate(config)
path = result.export("outputs/panel_3bit")
print(dt.verify(path))
print(dt.load(path).data.keys())
```

[独立 RIS](ris.md) · [天气](weather.md) · [波形恢复](signal.md) · [数据读取](data.md)
