# 第三方材料

原始平台代码和独立工作流实现按项目根目录 `LICENSE` 采用 Apache-2.0。数据集、城市素材、测量档案和外部运行时不随该代码许可自动再授权，以下条目中的限制继续适用。

- [DeepTelecom_Partial af1c173](https://github.com/kygoyuan2004/DeepTelecom_Partial/commit/af1c173fb434a759eab0b4e1be703936e9784935) 的波形、信道、调度、MATLAB 接口、示例和格式草案按 Apache-2.0 移植。保留[相同许可证](licenses/Apache-2.0.txt)。[逐文件来源记录](registry/signal_sources.json)列出原始版本。[集成说明](docs/signal.md)列出平台修改、输入约束、复算和边界。分发物不含 RF-GPT 生成器、MAT 波形或原站资产。

- [DeepTelecom_Partial](https://github.com/kygoyuan2004/DeepTelecom_Partial/tree/d7561a2cc4eb5bfb8e0de136851e8eb9291eeae1) 的天气公式、RT 适配、运动与谱分析参考代码使用 Apache-2.0。保留[许可证](licenses/Apache-2.0.txt)，变更见[来源记录](registry/weather_sources.json)、[天气](docs/weather.md)和[UAV](docs/configuration.md)。上游许可不涵盖冻结样本。
- Sionna RT、Dr.Jit、Mitsuba 及各 Python 依赖由使用者自行安装。城市场景在求解时从依赖包读取，未将其重打包。NVIDIA OptiX 与 LLVM 的二进制文件不属于本仓分发范围。
- Blender-Sionna-Bridge 及 zijingang-atlas 的源码许可见上游 GPL 文件。平台使用 XML/PLY 接口。未引入插件源码、校园模型、纹理或派生的逐点数据。原 Agent 未见独立许可，仅复用实验设计、配置语义、统计对照及方法。

## Public measurements used by the optional offline evaluators

The build omits the measurement archives, raw signals, LUT values and individual trajectories. The tools check content hashes and extract numeric data only.

- D. Müller, K. Weinberger, A. Sezgin and M. Mönnigmann. [LIVE-RIS, v1.0](https://doi.org/10.5281/zenodo.23011126) and [accompanying manuscript](https://arxiv.org/abs/2609.34993). The archive README limits use to non-commercial research and education and requests a paper citation for publication. Follow those terms and resolve any differences with the landing-page license before redistribution.
- R. Fara, P. Ratajczak, D.-T. Phan-Huy and M. Di Renzo. [Voltage lookup table, V0](https://doi.org/10.5281/zenodo.7674708), CC BY 4.0. The evaluator converts dB to field amplitudes and degrees to radians. No single test frequency appears in the file.
- [Indoor 3.5 GHz observations, OSF T9EDP](https://doi.org/10.17605/OSF.IO/T9EDP). [Data descriptor](https://www.nature.com/articles/s41597-026-06650-4).
- M. Piana, G. A. Alghisi, A. V. Guglielmi, G. Perin, F. Gringoli and S. Tomasin. [BRISC, v1](https://doi.org/10.5281/zenodo.18714621), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The optional evaluator averages repeats of selected binary states and reports fixed-link prediction errors and offline selection loss.
- K. Lenarska, P. Hatka and A. Kliks. [RIS-aided path loss model evaluation in real-life scenarios, v1](https://doi.org/10.5281/zenodo.17104647), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The evaluator aligns common angular sweeps, withholds one receiver line, and scores power and selection error.
