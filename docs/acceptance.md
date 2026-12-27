# 功能验收

[安装与首跑](../README.md) · [配置](configuration.md) · [智能体调用](managed.md)

## 1　基础 CPU 验收

在已安装平台的 Python 3.11 或更新版本环境中（推荐 Python 3.12），从仓库根目录运行。无需网络、外部数据或模型服务。每次选择尚不存在的输出目录。Windows、Linux 和 macOS 均支持 CPU 验收。macOS 在系统拒绝降低地址空间上限时，受管 worker 会在任务结束后核对峰值 RSS，并在超出预算时拒绝结果。

```powershell
python tools/acceptance.py --out outputs/check
```

|检查项|通过条件|查看位置|
|---|---|---|
|RIS|生成并复核 256 个单元的控制量|`panel/commands.csv`|
|联合仿真|8 帧通信信道、9 个频点、2,048 个回波采样|`joint/joint.json`|
|受管执行|检查计划与回执，允许分析仿真功率，拒绝实网部署结论|`plan.json`、`job/receipt.json`|
|重放|原始回执匹配，所有张量在容差内|`calls/replay.out`|

命令成功退出且 `checks.json` 中四项都为 `PASS` 时通过。若中途失败，按 `commands.jsonl` 里的步骤名查看 `calls/<步骤名>.err`。首跑若出现找不到包，先确认当前终端的 Python 已安装本项目。

## 2　室内射线追踪

此项需要 Sionna RT 和 LLVM。在已激活的环境中安装依赖。Windows PowerShell 使用下列命令，Linux 在系统安装 LLVM 后跳过 PowerShell 脚本。

```powershell
python -m pip install -r docker/requirements.txt
.\docker\windows-llvm.ps1
deeptelecom capabilities
deeptelecom generate configs/indoor.yaml --device cpu --out outputs/indoor
deeptelecom verify outputs/indoor
deeptelecom inspect outputs/indoor
```

对 3.5 GHz、10 m 直达链路，单程传播时延约 33.3564 ns，自由空间路径增益约 −63.3291 dB。查看 `metadata.json` 和 `run_manifest.json` 中的运行信息。校验完整性与内部一致性应为 `PASS`。

在具备 NVIDIA 驱动与 OptiX 的容器中，可用 `--device gpu` 并改用新目录。先确认设备预检成功，再查看运行清单中的实际后端。需要比较不同设备时，固定场景、材料、频率、轨迹和随机种子。城市多径叠加与量化 RIS 的结果可能随设备变化，请逐项核对复数响应、指令与功率。

## 3　从官网导出并回读

从相邻的 `deeptelecom.github.io` 仓库读取现有站点。单独打开终端，在该仓库根目录执行下列命令。

```powershell
python -m http.server 8080 --bind 127.0.0.1 --directory site
```

1. 打开 [Generate](http://127.0.0.1:8080/#generate)，配置基站和接收路径后导出城市 ZIP。将文件放到平台根目录，命名为 `city.zip`。
2. 在平台环境运行 `deeptelecom generate city.zip --device cpu --out outputs/city` 和 `deeptelecom verify outputs/city`。
3. 保持页面配置不变，展开 **Load Sionna RT results**，同时选择本次运行的 `metadata.json` 与 `summary.csv`。核对站点数、采样数和增益曲线。增益的单位是 dB。
4. 在 [Platform tools](http://127.0.0.1:8080/#platform) 选择地图、飞行、联合或智能体套件。解压到独立目录，检查 `RUN.txt`，按顺序执行并在 **Results** 中选择对应文件。

|查看内容|结果文件|核对字段|
|---|---|---|
|城市与天气|`city/metadata.json`、`channel/analysis.csv`|位置、有效路径、原始和天气功率|
|RIS 和覆盖|`assisted/assist.json`、`assisted/summary.csv`、`coverage/map.json`|改善数、增益、覆盖格数|
|UAV|`echo/mapping.json`|轨迹时钟、回波与 STFT 维度|
|联合任务|`result/joint.json`|CFR 与回波维度|
|受管任务|`result/receipt.json`、`explanation.json`|任务数、指标、使用范围|

网页用于读取摘要，原始复信道和 IQ 在 SDK 中读取。飞行套件默认演示自由空间点目标。要模拟城市场景反射，单独选择匹配的 RT 配置。

## 4　批量复核回读

适用于有相邻官网工作树及 Chrome 的验收环境。先安装第 2 节依赖和 Playwright。命令只在平台的输出目录写入结果。

```powershell
python -m pip install playwright
python -B -I ../deeptelecom.github.io/verification/platform_bridge.py --out outputs/kits
python -m tools.site_check solve --kits outputs/kits --out outputs/review
python -m tools.site_check readback --site-root ../deeptelecom.github.io --out outputs/review
```

预期最后一行显示 `PASS 9`。核对 `outputs/review/browser/audit.json` 与 9 张截图。文件选择发生在断网后的浏览器上下文中。若站点版本改变，需重新核对字段。
