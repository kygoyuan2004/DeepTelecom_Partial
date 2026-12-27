# 天气与传播

[首页](../README.md) · [UAV 模板](../configs/uav.yaml) · [城市多天气配置](../configs/city_analysis.yaml)

在单链路配置的 `weather` 或联合配置的 `link.weather` 中设置条件。下面的配置使用 25 mm/h 的雨强并根据路径确定仰角。

```yaml
weather:
  enabled: true
  rain_rate_mm_h: 25
  polarization_tilt_deg: 90
  elevation_mode: auto
```

`liquid_water_density_g_m3` 表示液态含水量。雨强为零时，已启用的气体衰减仍会作用于路径。要得到没有气象附加损耗的参照，使用 `enabled: false`。几何、频率、材料和轨迹相同时，城市分析可在已有路径上比较天气条件。

```powershell
deeptelecom official analyze outputs/city configs/city_analysis.yaml --out outputs/channel
deeptelecom official verify-channel outputs/city outputs/channel
```

先按[城市回读流程](acceptance.md)生成 `outputs/city`。比较同一站点、接收位置和功率口径，检查每条射线实际暴露的路径长度。天气参数描述给定的传播条件，不能直接推断局地实时气象或建筑物内部衰减。
