# DeepTelecom 与 agentic-sionna 对比及超越路线

本文件对应的对照仓库是
[`Pervasive-Intelligence-Lab/agentic-sionna`](https://github.com/Pervasive-Intelligence-Lab/agentic-sionna)，
本地复核快照为 `f0c9a61de7e5ca92bbd407bf6d9b70092427c015`。对方 README 将系统定位为
从自然语言生成 3D 无线环境并执行 Sionna 仿真，仓库中还提供网页 dashboard、场景生成器和分层 benchmark。

## 功能矩阵

| 能力 | agentic-sionna | 当前 DeepTelecom | 结论 |
|---|---|---|---|
| 自然语言构造多房间场景 | 已有，支持房间、门洞、家具和材料 | 有受管任务与 YAML 配置，缺少同等的自然语言场景生成入口 | DeepTelecom 需要补齐场景编译器 |
| 网页 3D dashboard | 已有 Flask + Three.js | 当前以 CLI、Python API 和网关为主 | DeepTelecom 需要补齐交互式可视化层 |
| XML / GLB / metadata 场景包 | 已有 apartment 生成器和导出器 | 有 Sionna 场景、城市和 UAV 配置，尚未统一输出 GLB 场景包 | DeepTelecom 需要增加统一场景导入插件 |
| OpenStreetMap 户外导入 | 仓库有 OSM 模块和 outdoor 场景入口 | 有 city/map 模块和固定 preset，尚未形成 OSM 插件闭环 | DeepTelecom 需要做可审计 OSM 适配器 |
| Sionna RT 覆盖图 | 有 `RadioMapSolver` dashboard backend | 有 live Sionna RT、coverage、Pathloss/CIR/CFR 和天气链路 | 当前 DeepTelecom 的证据链更完整 |
| PHY 任务宽度 | benchmark 覆盖 BER、OFDM、MIMO、CIR/CFR、RIS、波束赋形、ISAC、神经接收机、网络级任务等 | 已统一接入信道估计、定位、波束赋形，另有 RIS、UAV、天气、雷达和信号恢复模块 | DeepTelecom 需要把更多任务纳入 `physical_task-v1` |
| 真实波形 | README 与 benchmark 以可生成的仿真任务为主 | 已有两个独立 RFGPT MATLAB 波形、多点接收、分离恢复、EVM/NMSE | DeepTelecom 当前更适合真实 IQ 闭环 |
| 天气 | 对方核心 README 未给出可核验的 ITU 天气闭环 | 已有气体、降雨、雾衰减，并写入 manifest | DeepTelecom 领先 |
| RIS / UAV / 多静态感知 | 对方 benchmark 有 RIS、ISAC 任务 | 已有 RIS 控制与优化、UAV 回波、STFT、多静态链路 | DeepTelecom 领先于当前已跑通的联合场景 |
| 多智能体 | 对方有场景、仿真、反思、规划和 skill-learning agents | 当前有结构化网关、admission、任务分配、回滚和 persistent controller，策略仍是确定性基线 | DeepTelecom 需要把规则 allocator 演进成可学习策略 |
| 可重复性与核验 | 有三层 verifier 和 161 项任务清单 | 有 manifest/input/output hash、网关回执、回滚核验和 persistent 结果归档 | 双方路径不同，DeepTelecom 需要补齐规模化任务 benchmark |
| 速度 | 对方报告了 benchmark wall-clock 统计 | 当前没有同输入合同下的速度对照 | 本轮 persistent 实验只记录可复现耗时，不预设排名 |

## 本轮实验如何做

脚本 [`run_agentic_sionna_comparison_persistent.py`](../scripts/run_agentic_sionna_comparison_persistent.py)
每个周期执行两条独立路径。

1. 读取两个仓库的 commit、任务数量、任务分层和能力文件，生成 `inventory.json`。
2. 调用对方的 `scripts/generate_apartment.py` 生成一个固定 seed 的 studio 场景，检查 XML、metadata 和 scene state，并记录耗时。
3. 在同一份 live Sionna/RFGPT manifest 上运行 DeepTelecom 的信道估计、几何定位和宽带波束赋形三项物理任务，检查任务回执和 rollback。
4. 每个周期写入独立目录、事件日志和哈希，支持中断后的结果审计。

这是一轮能力和吞吐基线。对方场景 smoke 不调用 `RadioMapSolver`，所以不能把这轮耗时直接当成完整射线追踪速度结论。完整速度结论需要在同一 Sionna 版本、同一场景、同一采样数和同一 GPU 上复跑覆盖图与 CIR/CFR。

## 超越路线

第一阶段先把对方已经证明有价值的场景能力接进 DeepTelecom 的 manifest，而不是复制一个孤立 dashboard。

- `scene-import-v1` 接受 XML、GLB、OBJ、PLY 和 OSM 目录，统一生成几何、材料、坐标系和输入哈希。
- `scene-build-v1` 把自然语言或结构化房间列表编译成场景包，再接入 Sionna RT、天气、RIS 和 UAV。
- `physical-task-v1` 增加 BER/BLER、OFDM 链路、MIMO/CSI、RIS 优化、ISAC 定位、信道预测和神经接收机任务。
- gateway 继续保持 admission、资源预算、回滚和证据哈希，LLM 只提交结构化合同。
- 速度 benchmark 固定场景与随机种子，分别报告场景编译、PathSolver、RadioMapSolver、CIR/CFR、波形恢复和任务调度耗时。
- 每个任务同时报告物理误差、资源耗时和证据完整度，避免用单一 pass rate 代替物理质量。

当前明确的短板是自然语言 3D 场景入口、网页 dashboard、OSM/GLB 导入插件和大规模 PHY benchmark。当前明确的优势是真实 MATLAB 波形、天气衰减、RIS/UAV 联合链路、网关回滚和可重放的多点恢复。persistent 研究会把这些优点合并到同一条可审计任务流中。
