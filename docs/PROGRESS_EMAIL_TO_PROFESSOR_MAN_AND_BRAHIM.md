Subject: DeepTelecom progress and request for feedback after January 5

Dear Professor Man and Brahim,

We have made substantial progress on top of the DeepTelecom framework and are now building a unified wireless digital-twin system.

On the weather side, the simulator can reproduce the requested propagation curves from configuration files, including gas, rain, and fog attenuation. We have also prepared a demonstration video showing the weather-enabled simulation results.

The current system includes the following components.

1. **RFGPT and real signal waveforms.** We can generate two independent MATLAB/RFGPT LTE uplink waveforms, propagate them through a Sionna channel, observe them at multiple receiver points, and recover the individual base-station signals. The pipeline reports waveform hashes, pilot residuals, EVM, and NMSE.

2. **Agentic control.** A gateway accepts structured task contracts, allocates work to different agents, checks input hashes and resource constraints, and verifies the output or rolls back the assignment. The current physical-task interface already includes channel estimation, localization, and beamforming.

3. **RACE-related workflows and UAV simulation.** The same task and gateway design can connect RACE-related workflows. UAV trajectories, rotor or point-scatterer echoes, Doppler, STFT, and multi-static sensing are already available in the current system.

4. **Timing and current advantages.** The CPU persistent baseline completes one cycle of the three physical tasks in about 0.225 seconds. Scene generation and scene-package import take only a few milliseconds in the current smoke benchmark. The main advantages are the combination of real IQ waveforms, live Sionna path-level channels, weather, RIS, UAV sensing, auditable manifests, and multi-agent task scheduling in one reproducible pipeline. We will measure the GPU speedup with a fixed scene and fixed solver settings before making a final performance claim.

5. **Radar and multi-base-station recovery.** The framework includes radar outputs, RIS-assisted sensing, UAV echoes, multiple base stations, multiple receiver points, CIR/CFR artifacts, and recovery of the individual transmitted waveforms after propagation through the channel.

We have also added an initial deterministic natural-language scene compiler, hash-verified OSM/GLB scene-package import, additional physical tasks for signal recovery, BER estimation, CIR plausibility diagnostics, OFDM quality, CSI conditioning, and a TOA/TDOA localization interface. A GPU-gated persistent runner is ready for the server environment and will refuse to report a GPU result when CUDA is unavailable.

Our next step is to move toward a world-model benchmark for wireless physical-layer tasks. We have started this with a natural-language scene compiler, OSM and GLB scene import, and additional physical-task adapters for signal recovery, BER, CIR diagnostics, OFDM quality, and CSI matrix summaries. We plan to extend the catalog to BER/BLER, full OFDM and MIMO receivers, RIS optimization, ISAC localization, channel prediction, and neural receivers, together with a GPU persistent benchmark with unified verification and reproducibility.

I would greatly appreciate your feedback on whether this is the right direction for the world-model benchmark and which tasks or evaluation criteria should be prioritized. I have several deadlines in the next few days, including model runs, revisions, and a response letter. Would it be possible to meet after the holiday, once the response letter has been submitted? For example, could we schedule a meeting after January 5? If a meeting before then is difficult, any comments or suggestions by email would also be very helpful, and I can continue the implementation based on your feedback.

Best regards,

Bohao
