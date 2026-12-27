# 多智能体网关与信号信道联动 v0

多智能体层的输入不是一张谱图，而是统一的数字孪生状态

```text
scene / material / weather
        + path-level channel H(t,tau)
        + transmitter and receiver IQ
        + SINR / EVM / channel-estimation residual
        + gateway load / queue / energy / capabilities
        ↓
agent proposals
        ↓ explicit feasibility checks and task allocator
        ↓ assignment + rationale + rollback point
```

当前实现位于 `agentic_gateway/allocator.py`，真实实验清单到控制状态的桥接位于
`agentic_gateway/manifest_bridge.py`。它是一个确定性的策略层，
按任务优先级、能力匹配、SINR、延迟、负载、队列和电量评分，为基站分配
`record_iq`、`estimate_channel`、`localize` 等任务，并输出拒绝原因与
`rollback_point`。学习型智能体可以在上层提出任务优先级或候选动作，但不
能绕过物理状态校验。

## 统一的闭环记录

每个周期应保存

```text
current_state
prediction_or_proposal
action / assignment
new_measurement
updated_state
rollback_point
```

`signal-channel-v0` 的 `manifest.json` 哈希现在会由
`gateway_state_from_manifest()` 自动写入网关状态，保证一次任务
分配可以追溯到当时使用的波形、信道和天气版本。后续可把分配结果用于
波束选择、RIS 配置、UAV 轨迹或多点采样中的一个任务，先做单任务闭环，
再扩展到协同策略。

## 当前边界

这是任务分配参考实现，不是已经完成的多智能体训练系统。它没有假设大模型
能替代信道估计，也不把不可观测的物理量写成事实。后续需要补充通信时钟、
MIMO/阵列状态、跨网关冲突处理、任务超时和真实测量回滚策略。
