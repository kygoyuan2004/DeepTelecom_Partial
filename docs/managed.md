# 受管仿真与证据复核

用明确的中文请求生成信道、无人机回波或联合仿真，再检查结果能支持哪些任务。规划器 `bounded-rules-v2` 在本地解释固定语法，调用平台的 `generate` 或 `generate_joint`。不需要模型凭据。终端、IDE 或自研智能体均可调用。

## 第一次运行

使用已安装本项目的 Python 3.11 或更新版本环境，推荐 Python 3.12。在 PowerShell 中执行下列命令。每次均选新目录。联合解析预设只需要基础依赖，室内 RT、联合 RT 和降雨对照需要 `rt` 可选依赖。

```powershell
$q = '运行联合仿真，雨强25mm/h，RIS聚焦'
python -m deeptelecom managed plan $q --out outputs/demo/plan.json
$job = python -m deeptelecom managed run $q --proposal outputs/demo/plan.json --out outputs/demo/a | ConvertFrom-Json
$pin = $job.pin
python -m deeptelecom managed verify outputs/demo/a --pin $pin
python -m deeptelecom managed explain outputs/demo/a --pin $pin
python -m deeptelecom managed use outputs/demo/a 微多普勒 --pin $pin
python -m deeptelecom managed use outputs/demo/a 实网部署 --pin $pin
python -m deeptelecom managed replay outputs/demo/a --pin $pin --out outputs/demo/replay
```

请将 `pin` 保存在结果目录外的受信记录里。它是 `receipt.json` 的 SHA-256 摘要。若只拿到一整份陌生目录，再从其中计算摘要，无法判断原始来源。`use` 正常完成检查时返回码为 0，应当读取 `allowed` 判断用途。输入、资源或完整性错误时 CLI 返回 2。

```powershell
$child = python -m deeptelecom managed run '保持几何条件，将雨强修改为50mm/h' --out outputs/demo/b --parent outputs/demo/a --parent-pin $pin | ConvertFrom-Json
python -m deeptelecom managed explain outputs/demo/b --pin $child.pin --parent outputs/demo/a
```

多轮执行按从近到远的顺序重复 `--parent`，最多 8 个祖先。计划和执行时用 `--parent-pin` 指定直接父结果。复核、解释、用途检查和重放时用 `--pin` 指定当前结果。复核会沿链核对全部父结果。不同载频需要重新求解射线。单样本同载频、同参数的天气对照可以共享原始射线，复核时对比来源与每个原始张量。联合任务的父子关系用于绑定配置，双方分别计算。

## 可执行请求

| 输入 | 行为 |
|---|---|
| `运行联合仿真，雨强25mm/h，RIS聚焦` | 3.5 GHz 室外链路和同一轨迹的无人机回波 |
| `联合RT仿真` | 复用联合求解器的 Sionna 环境反射 |
| `空地联合仿真` | 双载频、移动基站、地面 UE 和机载接收机 |
| `比较联合仿真的RIS策略` | 关闭、随机、聚焦、最优控制四组 |
| `生成3.5GHz室内信道` | 室内 Sionna RT |
| `比较28GHz下晴天25mm/h和50mm/h降雨` | 晴天及两个雨强 |
| `保持几何条件，将载频修改为60GHz` | 在已核验的单载频父配置上修改载频 |
| `生成室外四旋翼UAV轨迹、回波和STFT` | 点目标与旋翼模拟 |
| `比较 RIS 开关、随机相位和聚焦相位` | 独立 RIS 模块三组对照 |

联合任务允许在逗号后明确指定 `载频3.5GHz`、`雨强25mm/h`、`RIS关闭`、`RIS随机`、`RIS聚焦`、`RIS最优`、`种子16`、`更新间隔2帧`、`控制延迟1帧`、`无人机散射关闭` 或 `无人机散射开启`。同一字段只允许指定一次。遇到单位不完整、重复参数、含糊数字、多载频请求单值替换或未知要求时拒绝。`生成海底声学信道` 会收到未支持提示。

### 审核自定义联合配置

`python -m deeptelecom preset joint --out custom.yaml` 可导出可编辑配置。可以修改场景、天线、收发机、轨迹、天气、RIS 和传感器采样。审核方单独检查配置，运行 `python -m deeptelecom managed inspect-base custom.yaml` 记录规范化配置的 `base_sha256`。执行方从审核记录取得摘要，再调用

```powershell
python -m deeptelecom managed run '登记场景联合仿真，RIS随机' --base custom.yaml --base-sha256 $approved --out outputs/demo/custom
```

审核基础配置和本次修改请求是两项输入。修改后的完整配置也保存在计划中。基础文件类型须与请求匹配。计划生成和执行必须提供相同的基础配置、预算和父引用。运行时网关会重新编译整份计划并逐字段比对。`managed schema` 返回结构约束，单独通过结构检查不会授予执行权限。

### Python API

```python
from pathlib import Path

from deeptelecom import managed
from deeptelecom.joint import joint_preset

config = joint_preset()
config.link.ris.bits = 3
approved = managed.base_info(config)["base_sha256"]  # 示例假定已人工检查
options = dict(base=config, base_sha256=approved, budget={"max_frames": 32})
request = "登记场景联合仿真，RIS随机"
out = Path("outputs/approved")
proposal = managed.plan(request, **options)
evidence = managed.execute(request, out, proposed=proposal, **options)
review = managed.verify(out, pin=evidence["pin"])
decision = managed.check_use(out, "均衡", pin=evidence["pin"])
print(decision["allowed"], managed.explain(out, pin=evidence["pin"])["results"])
```

## 复核和使用范围

- `plan.json` 绑定原始请求、控制器、解析后的配置、场景几何和材料、资源、父摘要及整个包内 Python 源码的摘要。复核时使用生成该计划的源码和预设。
- `worker.json` 记录进程资源限制机制。每组 `results/00`、`results/01` 等存放标准平台输出。`receipt.json` 汇总任务身份、工作进程用时、载荷字节数、文件摘要、缓存关系、输出完整性和可用模态。
- `verify` 依据外部摘要检查回执与载荷，再按原意图重建计划。标准结果调用平台读取器。联合结果从保存的射线分片复算，并额外核对通信帧与雷达采样时钟、各分量复场和、相干接收功率与回波功率。这里的独立检查与求解器共用平台模型，不能证明测量精度。
- `replay` 在新目录重新求解，并逐张量对比维度、类型和字节。浮点差异另按相对容差 `2e-6`、绝对容差 `1e-14` 检查。整数必须一致。读取 `changed_tensors` 和 `within_tolerance` 可区分两种结果。
- 每个比较分支都必须满足所选用途的条件。采样点覆盖包含未检出链路。所有输出保留 `unvalidated`。`校准`、`实网部署`、`calibrated` 和 `externally_validated` 均要求平台外部证据。
- `explain` 报告实际采样数据和同一统计量相对首组的变化。不同组的最大值可能来自不同采样点，不能将峰值差解释为每个位置的增益。

### 均衡与时频分析

用途检查会核对信号、端口与处理条件。下列准入只描述仿真数据能支撑的操作。它不保证误码率或实测检测性能。

| 用途 | 准入条件 |
|---|---|
| `单链路均衡` 或 `single-link-equalization` | 分别观察每个 BS 的独立信道时，各端口矩阵均满列秩。不能据此推断同时发射时可分离所有流。 |
| `均衡` 或 `equalization` | 在每个接收节点、载频、帧和频偏，按 BS 拼接全部发射端口，联合矩阵均满列秩。原始 CFR 最小奇异值须高于 1e-12，且大于最大奇异值的 1e-10 倍。联合网格按各站发射幅度缩放后还要复核相对秩。 |
| `ZF` 与 `MMSE` | 需要受支持的原生联合接收网格和接收机的处理预算。ZF 要求联合满列秩。已知正噪声方差的 MMSE 只要求每个目标站自身满列秩，允许存在其他同频流。关闭噪声时它与 ZF 采用相同的联合判秩。这两项均按完美 CSI 判断。 |
| `STFT` 或 `时频谱` | 存在有限时频矩阵，允许检查零信号和静止回波。 |
| `微多普勒` 或 `micro-doppler` | 至少一条同站同频的单站回波同时具有非零谱、时变总回波、时变叶片散射以及相对于锁桨对照的时变差额。 |

锁桨对照保留目标的平移、姿态变化和每副旋翼在机体坐标下的初始角度。复算过滤机身权重，沿用天线、天气、网格遮挡和已下发的 RIS 状态。三个时变量均要求相对于各自首个复采样的最大变化超过该条总回波、实际叶片回波与锁桨叶片回波三者峰值的 1e-8 倍。悬停时旋翼仍能产生微多普勒。纯机身平移、无叶片点散射，以及只有被遮挡旋翼的场景不能凭非零 STFT 获得该用途。



## 资源与任务状态

默认在 CPU 上运行。用 `--max-frames`、`--max-rays`、`--memory-mib`、`--wall-s` 和 `--output-bytes` 约束计划与执行。CPU 和 GPU 预算在提交时检查。使用受管 GPU 时，需要管理方开启设备权限并指定可见 GPU，计划和执行使用相同的 `--device gpu` 和 `--gpu-memory-mib`。监测显存占用并不保证独占 GPU。

需要分开审核与执行时，使用 `managed queue` 保存任务，再按 CLI 帮助启动和查询。失败恢复用 `managed retry`，核对计划摘要并提供原父目录。保留首次失败的日志。查看 `deeptelecom managed --help` 获取可用操作。
