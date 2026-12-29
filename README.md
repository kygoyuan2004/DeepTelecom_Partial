# DeepTelecom

DeepTelecom 用一份场景配置生成无线信道、RIS 响应和无人机回波。可以从命令行或 Python SDK 直接运行，也可以让智能体提交计划，经核验后执行和重放。

## 安装与首跑

使用 Python 3.11 或更新版本，推荐 Python 3.12。解压到一个新目录，在里面打开终端。运行 `python install.py --check` 即可在当前目录创建独立环境、安装并验收。首次安装需要联网下载 Python 依赖。基础示例使用 CPU，无需 GPU、MATLAB 或射线追踪依赖。 开发者可以在项目根目录运行 `python -m pip install -e ".[dev]"` 安装源码和回归测试工具。

安装完成后，Windows PowerShell 可运行下列命令。

```powershell
.\.venv\Scripts\Activate.ps1
deeptelecom generate configs/joint.yaml --out outputs/first
deeptelecom verify outputs/first
```

打开 `outputs/first/joint.json` 查看运行摘要。重复运行时请换一个新目录。在 Linux 上用 `source .venv/bin/activate` 激活环境。

## 再次验收

```powershell
python tools/acceptance.py --out outputs/recheck
```

该命令检查独立 RIS、信道与 UAV 联合仿真、受管任务和结果重放。查看 `outputs/recheck/checks.json` 获取每项结果。需要 Sionna RT、GPU 或官网结果回读时，按[验收指南](docs/acceptance.md)选择相应步骤。

|我要做什么|从这里开始|
|---|---|
|配置场景、频率、BS、UE、天线和运动轨迹|[配置与 SDK](docs/configuration.md) · [示例配置](configs/) · [字段表](docs/parameters.md)|
|优化 RIS、导出控制量和校准|[RIS 指南](docs/ris.md) · [天气模型](docs/weather.md)|
|接入 MATLAB 波形、恢复多路信号|[信号链路](docs/signal.md)|
|通过智能体规划、执行、核验和重放|[受管运行](docs/managed.md)|
|启动长程 persistent 多模态研究任务|[Persistent task](docs/PERSISTENT_TASK.md)|
|在 GPU 服务器上启动多智能体 persistent 研究|[Persistent GPU plan](docs/PERSISTENT_GPU_MULTIAGENT_PLAN.md)|
|统一物理层任务接口和 8 小时实验|[Physical task interface](docs/PHYSICAL_TASK_INTERFACE.md)|
|自然语言场景编译和 OSM/GLB 导入|[Scene compiler and import](docs/SCENE_COMPILER_AND_IMPORT.md)|
|GPU persistent 实验|[GPU persistent run](docs/GPU_PERSISTENT_RUN.md)|
|生成数据和运行基准|[数据使用](docs/data.md) · [交互示例](notebooks/)|

仿真输出可用于模型对照。测量精度需要结合对应设备和场景的独立观测评估。

[使用许可](LICENSE) · [第三方材料](THIRD_PARTY.md)

## Upstream dataset repository

This repository retains the original DeepTelecom UAV Dataset documentation and website integration in [docs/upstream_dataset.md](docs/upstream_dataset.md). The platform code in this release records its upstream code provenance in [THIRD_PARTY.md](THIRD_PARTY.md) and extends that work with RIS, joint communication-sensing, city, radar, managed execution, weather, and calibration modules.
