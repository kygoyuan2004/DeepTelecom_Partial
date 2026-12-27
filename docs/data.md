# 读取结果与生成数据集

[首页](../README.md) · [配置](configuration.md) · [验收](acceptance.md)

## 结果文件

先运行 `deeptelecom verify <目录>`。单链路结果的 `metadata.json` 和 `run_manifest.json` 记录配置、设备、文件摘要与生成条件。联合结果优先读取 `joint.json` 的 `axes`、`cfr_shape` 和 `echo_shape`。

```python
import deeptelecom as dt

run = dt.load("outputs/indoor")
print(run.data.keys())
print(run.data["tau_s"] * 1e9)
```

上述示例使用[室内验收](acceptance.md)生成的目录。通信频率响应是复数。联合配置的 CFR 轴依次为载频、帧、接收端、接收端口、发射端、发射端口、频偏。回波按载频、基站、采样点排列。保留原始复数和单位。

## 分批生成与评分

下列命令导出计划、生成前四个分片、验证并续跑，最后导出特征和计算预测指标。修改计划后使用新目录。

```bash
deeptelecom corpus reference --out outputs/echo/plan.json
deeptelecom corpus validate outputs/echo/plan.json
deeptelecom corpus generate outputs/echo/plan.json --out outputs/echo/data --max-new 4
deeptelecom corpus generate outputs/echo/plan.json --out outputs/echo/data --resume
deeptelecom corpus verify outputs/echo/data
deeptelecom corpus export outputs/echo/data --out outputs/echo/features
deeptelecom corpus benchmark outputs/echo/data --out outputs/echo/results
deeptelecom corpus score outputs/echo/data outputs/echo/results
```

训练、验证和测试按飞行来源分开。来自同一轨迹的不同频率和天气样本应放在同一分区。预测器只能使用历史回波。NMSE 是误差能量与真值能量之比，越小越好。仿真数据与实测数据应分别标记。

使用自己的预测器时，参考[提交示例](../benchmarks/echo_v1/submit.py)生成预测文件，再执行 `deeptelecom corpus submit outputs/echo/data outputs/echo/external.npz`。
