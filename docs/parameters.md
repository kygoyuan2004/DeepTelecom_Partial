# deeptelecom-config-v1

Generated from `schemas/config-v1.schema.json` in the release build. SI units appear in field names. Required fields have no default. See configuration.md for joint constraints.

## SimulationConfig

- `schema_id` · `{"const": "deeptelecom-config-v1", "default": "deeptelecom-config-v1", "type": "string"}`
- `scene` · `{"$ref": "#/$defs/SceneSpec"}`
- `radio` · `{"$ref": "#/$defs/RadioConfig"}`
- `transmitters` · `{"items": {"$ref": "#/$defs/Transmitter"}, "maxItems": 16, "minItems": 1, "type": "array"}`
- `receivers` · `{"default": [], "items": {"$ref": "#/$defs/Receiver"}, "maxItems": 256, "type": "array"}`
- `antenna` · `{"$ref": "#/$defs/AntennaArray", "default": {"rows": 1, "columns": 1, "vertical_spacing_lambda": 0.5, "horizontal_spacing_lambda": 0.5, "pattern": "iso", "polarization": "V", "synthetic_array": true}}`
- `rx_antenna` · `{"anyOf": [{"$ref": "#/$defs/AntennaArray"}, {"type": "null"}], "default": null, "description": "RX array. Defaults to the transmit array."}`
- `companions` · `{"default": [], "description": "Additional coherent point targets, same clock.", "items": {"$ref": "#/$defs/UAV"}, "maxItems": 7, "type": "array"}`
- `solver` · `{"$ref": "#/$defs/SolverConfig", "default": {"backend": "sionna", "samples": 10000, "max_depth": 1, "max_paths": 64, "device": "auto"}}`
- `propagation` · `{"$ref": "#/$defs/PropagationConfig", "default": {"schema_id": "propagation-v1", "los": true, "specular": false, "diffuse": false, "refraction": false, "diffraction": false, "vegetation": false, "dynamic_blockage": false}}`
- `uav` · `{"anyOf": [{"$ref": "#/$defs/UAV"}, {"type": "null"}], "default": null}`
- `ris` · `{"anyOf": [{"$ref": "#/$defs/RISPanel"}, {"type": "null"}], "default": null}`
- `weather` · `{"$ref": "#/$defs/WeatherConfig", "default": {"enabled": false, "model": "itu", "spatial_mode": "uniform", "gas_enabled": true, "rain_enabled": true, "fog_enabled": true, "temperature_k": 288.15, "pressure_hpa": 1013.25, "water_vapor_density_g_m3": 7.5, "rain_rate_mm_h": 0.0, "liquid_water_density_g_m3": 0.0, "liquid_water_temperature_k": 288.15, "polarization_tilt_deg": 0.0, "elevation_mode": "fixed", "elevation_deg": 0.0, "exposure_fraction": 1.0}}`
- `seed` · `{"default": 42, "maximum": 2147483647, "minimum": 0, "type": "integer"}`
- `outputs` · `{"items": {"enum": ["paths", "cir", "cfr", "pdp", "power", "coverage", "trajectory", "echo", "stft", "ris", "figures", "metadata"], "type": "string"}, "minItems": 1, "type": "array"}`

## AntennaArray

- `rows` · `{"default": 1, "maximum": 16, "minimum": 1, "type": "integer"}`
- `columns` · `{"default": 1, "maximum": 16, "minimum": 1, "type": "integer"}`
- `vertical_spacing_lambda` · `{"default": 0.5, "exclusiveMinimum": 0, "maximum": 4, "type": "number"}`
- `horizontal_spacing_lambda` · `{"default": 0.5, "exclusiveMinimum": 0, "maximum": 4, "type": "number"}`
- `pattern` · `{"default": "iso", "enum": ["iso", "dipole", "hw_dipole", "tr38901"], "type": "string"}`
- `polarization` · `{"default": "V", "enum": ["V", "H"], "type": "string"}`
- `synthetic_array` · `{"default": true, "type": "boolean"}`

## MaterialSpec

- `schema_id` · `{"const": "materials-v1", "default": "materials-v1", "type": "string"}`
- `category` · `{"default": "slab", "pattern": "^[a-zA-Z][a-zA-Z0-9_-]{0,39}$", "type": "string"}`
- `relative_permittivity` · `{"default": 4, "maximum": 100, "minimum": 1, "type": "number"}`
- `conductivity_s_m` · `{"default": 0.5, "maximum": 100, "minimum": 0, "type": "number"}`
- `thickness_m` · `{"default": 0.3, "exclusiveMinimum": 0, "maximum": 10, "type": "number"}`
- `min_hz` · `{"default": 1000000000.0, "minimum": 1000000000.0, "type": "number"}`
- `max_hz` · `{"default": 100000000000.0, "maximum": 100000000000.0, "type": "number"}`
- `source` · `{"default": "synthetic uniform slab", "maxLength": 120, "minLength": 1, "type": "string"}`
- `uncertainty` · `{"default": "unmeasured", "type": "string"}`
- `calibrated` · `{"const": false, "default": false, "type": "boolean"}`

## PropagationConfig

- `schema_id` · `{"const": "propagation-v1", "default": "propagation-v1", "type": "string"}`
- `los` · `{"default": true, "type": "boolean"}`
- `specular` · `{"default": false, "type": "boolean"}`
- `diffuse` · `{"default": false, "type": "boolean"}`
- `refraction` · `{"default": false, "type": "boolean"}`
- `diffraction` · `{"default": false, "type": "boolean"}`
- `vegetation` · `{"default": false, "type": "boolean"}`
- `dynamic_blockage` · `{"default": false, "type": "boolean"}`

## RISPanel

- `device_id` · `{"default": "panel", "pattern": "^[a-zA-Z][a-zA-Z0-9_-]{0,39}$", "type": "string"}`
- `position_m` · `{"items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}`
- `normal` · `{"items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}`
- `roll_rad` · `{"default": 0, "type": "number"}`
- `column_axis` · `{"anyOf": [{"items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}, {"type": "null"}], "default": null, "description": "Unit column direction perpendicular to normal, before roll"}`
- `row_spacing_m` · `{"anyOf": [{"exclusiveMinimum": 0, "maximum": 0.15, "type": "number"}, {"type": "null"}], "default": null, "description": "Row pitch, defaults to spacing_m"}`
- `fill_factor` · `{"default": 1, "description": "Active fraction of projected cell area", "exclusiveMinimum": 0, "maximum": 1, "type": "number"}`
- `rows` · `{"maximum": 128, "minimum": 1, "type": "integer"}`
- `columns` · `{"maximum": 128, "minimum": 1, "type": "integer"}`
- `spacing_m` · `{"exclusiveMinimum": 0, "maximum": 0.15, "type": "number"}`
- `amplitude` · `{"default": 1, "maximum": 1, "minimum": 0, "type": "number"}`
- `cut_half_span_m` · `{"default": 1, "description": "Half length of the 21-point cut through the reference RX port", "maximum": 10000.0, "minimum": 0, "type": "number"}`
- `mode` · `{"default": "focus", "enum": ["off", "focus", "steer", "random", "fixed", "gradient", "codebook", "states"], "type": "string"}`
- `direction` · `{"anyOf": [{"items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}, {"type": "null"}], "default": null, "description": "Outgoing world unit vector for steering to infinity. Incoming wave remains spherical."}`
- `bits` · `{"default": 0, "description": "0 continuous, otherwise phase quantization bits", "maximum": 8, "minimum": 0, "type": "integer"}`
- `phase_rad` · `{"anyOf": [{"items": {"items": {"maximum": 1000000.0, "minimum": -1000000.0, "type": "number"}, "type": "array"}, "type": "array"}, {"type": "null"}], "default": null}`
- `gradient_rad` · `{"anyOf": [{"items": {"maximum": 1000000.0, "minimum": -1000000.0, "type": "number"}, "maxItems": 2, "minItems": 2, "type": "array"}, {"type": "null"}], "default": null}`
- `codebook` · `{"anyOf": [{"items": {"items": {"items": {"maximum": 1000000.0, "minimum": -1000000.0, "type": "number"}, "type": "array"}, "type": "array"}, "maxItems": 64, "minItems": 1, "type": "array"}, {"type": "null"}], "default": null}`
- `code_index` · `{"anyOf": [{"minimum": 0, "type": "integer"}, {"type": "null"}], "default": null}`
- `target_tx` · `{"anyOf": [{"pattern": "^[a-zA-Z][a-zA-Z0-9_-]{0,39}$", "type": "string"}, {"type": "null"}], "default": null, "description": "Reference BS name, default first transmitter"}`
- `target_rx` · `{"anyOf": [{"pattern": "^[a-zA-Z][a-zA-Z0-9_-]{0,39}$", "type": "string"}, {"type": "null"}], "default": null, "description": "Reference UE name, default first receiver"}`
- `target_tx_port` · `{"default": 0, "description": "Zero-based reference TX port", "minimum": 0, "type": "integer"}`
- `target_rx_port` · `{"default": 0, "description": "Zero-based reference RX port", "minimum": 0, "type": "integer"}`
- `focus_position_m` · `{"anyOf": [{"items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}, {"type": "null"}], "default": null, "description": "Absolute focal point, default reference RX port"}`
- `phase_error_rad` · `{"anyOf": [{"items": {"items": {"maximum": 1000000.0, "minimum": -1000000.0, "type": "number"}, "type": "array"}, "type": "array"}, {"type": "null"}], "default": null, "description": "Static phase offset per element [row,column]"}`
- `amplitude_scale` · `{"anyOf": [{"items": {"items": {"maximum": 1, "minimum": 0, "type": "number"}, "type": "array"}, "type": "array"}, {"type": "null"}], "default": null, "description": "Passive amplitude factor per element [row,column]"}`
- `response_table` · `{"anyOf": [{"$ref": "#/$defs/ResponseTable"}, {"type": "null"}], "default": null}`
- `state_index` · `{"anyOf": [{"items": {"items": {"maximum": 255, "minimum": 0, "type": "integer"}, "type": "array"}, "type": "array"}, {"type": "null"}], "default": null, "description": "Explicit table state IDs [row,column], states mode only"}`

## RadioConfig

- `frequency_hz` · `{"maximum": 100000000000.0, "minimum": 1000000000.0, "type": "number"}`
- `bandwidth_hz` · `{"default": 20000000.0, "exclusiveMinimum": 0, "maximum": 1000000000.0, "type": "number"}`
- `sample_rate_hz` · `{"default": 20000000.0, "exclusiveMinimum": 0, "maximum": 2000000000.0, "type": "number"}`
- `power_dbm` · `{"default": 30, "maximum": 70, "minimum": -100, "type": "number"}`
- `subcarriers` · `{"default": 1, "maximum": 1024, "minimum": 1, "type": "integer"}`
- `offsets_hz` · `{"anyOf": [{"items": {"type": "number"}, "maxItems": 1024, "type": "array"}, {"type": "null"}], "default": null}`

## Receiver

- `name` · `{"pattern": "^[a-zA-Z][a-zA-Z0-9_-]{0,39}$", "type": "string"}`
- `position_m` · `{"items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}`
- `orientation_rad` · `{"default": [0, 0, 0], "items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}`
- `velocity_m_s` · `{"default": [0, 0, 0], "items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}`
- `associated_tx` · `{"anyOf": [{"pattern": "^[a-zA-Z][a-zA-Z0-9_-]{0,39}$", "type": "string"}, {"type": "null"}], "default": null}`

## ResponseTable

- `voltage_v` · `{"anyOf": [{"items": {"type": "number"}, "maxItems": 256, "minItems": 2, "type": "array"}, {"type": "null"}], "default": null, "description": "Optional hardware voltage per state"}`
- `source` · `{"maxLength": 200, "minLength": 1, "type": "string"}`
- `frequencies_hz` · `{"items": {"exclusiveMinimum": 0, "type": "number"}, "maxItems": 256, "minItems": 1, "type": "array"}`
- `phase_rad` · `{"items": {"items": {"maximum": 1000000.0, "minimum": -1000000.0, "type": "number"}, "type": "array"}, "maxItems": 256, "minItems": 1, "type": "array"}`
- `amplitude` · `{"items": {"items": {"maximum": 1, "minimum": 0, "type": "number"}, "type": "array"}, "maxItems": 256, "minItems": 1, "type": "array"}`

## SceneSpec

- `id` · `{"enum": ["room", "blocked", "reflector", "outdoor", "munich", "etoile", "florence", "local"], "type": "string"}`
- `version` · `{"const": "1", "default": "1", "type": "string"}`
- `frame` · `{"const": "xyz-z-up", "default": "xyz-z-up", "type": "string"}`
- `unit` · `{"const": "m", "default": "m", "type": "string"}`
- `material` · `{"anyOf": [{"$ref": "#/$defs/MaterialSpec"}, {"type": "null"}], "default": null}`
- `bounds_m` · `{"anyOf": [{"items": {"items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}, "maxItems": 2, "minItems": 2, "type": "array"}, {"type": "null"}], "default": null, "description": "Room bounds, lower xyz then upper xyz in m"}`
- `screen_x_m` · `{"anyOf": [{"type": "number"}, {"type": "null"}], "default": null}`
- `surfaces` · `{"default": [], "description": "Finite axis-aligned panels in procedural scenes", "items": {"$ref": "#/$defs/Surface"}, "maxItems": 64, "type": "array"}`
- `asset_sha256` · `{"anyOf": [{"pattern": "^[0-9a-f]{64}$", "type": "string"}, {"type": "null"}], "default": null}`

## SolverConfig

- `backend` · `{"default": "sionna", "enum": ["sionna", "point", "ris"], "type": "string"}`
- `samples` · `{"default": 10000, "maximum": 1000000, "minimum": 1, "type": "integer"}`
- `max_depth` · `{"default": 1, "maximum": 4, "minimum": 0, "type": "integer"}`
- `max_paths` · `{"default": 64, "description": "RT candidate paths shared by all receivers at one source. Output is independently bounded to 4096 paths per link.", "maximum": 1000000, "minimum": 1, "type": "integer"}`
- `device` · `{"default": "auto", "enum": ["auto", "cpu", "gpu"], "type": "string"}`
- `deterministic` · `{"default": false, "description": "Sionna deterministic candidate generation", "type": "boolean"}`

## Surface

- `name` · `{"pattern": "^[a-zA-Z][a-zA-Z0-9_-]{0,39}$", "type": "string"}`
- `corners_m` · `{"description": "Lower/upper corners with exactly one equal coordinate", "items": {"items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}, "maxItems": 2, "minItems": 2, "type": "array"}`
- `material` · `{"anyOf": [{"$ref": "#/$defs/MaterialSpec"}, {"type": "null"}], "default": null}`

## Trajectory

- `kind` · `{"enum": ["hover", "linear", "bezier", "waypoint"], "type": "string"}`
- `points_m` · `{"items": {"items": {"maximum": 1000000.0, "minimum": -1000000.0, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}, "maxItems": 4096, "minItems": 1, "type": "array"}`
- `times_s` · `{"anyOf": [{"items": {"type": "number"}, "maxItems": 4096, "minItems": 2, "type": "array"}, {"type": "null"}], "default": null}`
- `max_speed_m_s` · `{"default": 60, "exclusiveMinimum": 0, "maximum": 150, "type": "number"}`
- `interpolation` · `{"default": "linear", "description": "Waypoint only. Smooth uses a cubic with zero velocity at every knot.", "enum": ["linear", "smooth"], "type": "string"}`

## Transmitter

- `name` · `{"pattern": "^[a-zA-Z][a-zA-Z0-9_-]{0,39}$", "type": "string"}`
- `position_m` · `{"items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}`
- `orientation_rad` · `{"default": [0, 0, 0], "items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}`
- `velocity_m_s` · `{"default": [0, 0, 0], "items": {"maximum": 100000, "minimum": -100000, "type": "number"}, "maxItems": 3, "minItems": 3, "type": "array"}`
- `power_dbm` · `{"anyOf": [{"maximum": 70, "minimum": -100, "type": "number"}, {"type": "null"}], "default": null}`

## UAV

- `name` · `{"default": "quad", "pattern": "^[A-Za-z0-9_-]{1,64}$", "type": "string"}`
- `body_model` · `{"const": "quadrotor", "default": "quadrotor", "type": "string"}`
- `trajectory` · `{"$ref": "#/$defs/Trajectory"}`
- `samples` · `{"default": 2048, "maximum": 16384, "minimum": 48, "type": "integer"}`
- `rotor_rpm` · `{"default": 1500, "exclusiveMinimum": 0, "maximum": 30000, "type": "number"}`
- `rotor_rpm_offsets` · `{"default": [0.0, 0.0, 0.0, 0.0], "description": "Per-rotor increment to rotor_rpm", "items": {"type": "number"}, "maxItems": 4, "minItems": 4, "type": "array"}`
- `rotor_directions` · `{"default": [1, 1, 1, 1], "description": "+1 or -1 about body +Z", "items": {"maximum": 1, "minimum": -1, "type": "integer"}, "maxItems": 4, "minItems": 4, "type": "array"}`
- `rotor_phase_offsets_deg` · `{"default": [0.0, 90.0, 180.0, 270.0], "items": {"maximum": 360, "minimum": -360, "type": "number"}, "maxItems": 4, "minItems": 4, "type": "array"}`
- `body_weight` · `{"default": 1.0, "maximum": 100, "minimum": 0, "type": "number"}`
- `blade_weight` · `{"default": 0.18, "description": "Per blade, distributed uniformly over points", "maximum": 100, "minimum": 0, "type": "number"}`
- `arm_m` · `{"default": 0.08, "description": "Centre offset along each body axis", "exclusiveMinimum": 0, "maximum": 2, "type": "number"}`
- `blade_radius_m` · `{"default": 0.02, "exclusiveMinimum": 0, "maximum": 2, "type": "number"}`
- `blades` · `{"default": 2, "maximum": 6, "minimum": 1, "type": "integer"}`
- `points_per_blade` · `{"default": 3, "maximum": 16, "minimum": 1, "type": "integer"}`
- `pitch_deg` · `{"default": 0.0, "maximum": 90, "minimum": -90, "type": "number"}`
- `pitch_rate_deg_s` · `{"default": 0.0, "maximum": 720, "minimum": -720, "type": "number"}`
- `yaw_deg` · `{"default": 0.0, "maximum": 360, "minimum": -360, "type": "number"}`
- `yaw_rate_deg_s` · `{"default": 0.0, "maximum": 720, "minimum": -720, "type": "number"}`
- `roll_deg` · `{"default": 0.0, "maximum": 180, "minimum": -180, "type": "number"}`
- `roll_rate_deg_s` · `{"default": 0.0, "maximum": 720, "minimum": -720, "type": "number"}`
- `window` · `{"default": 48, "maximum": 2048, "minimum": 4, "type": "integer"}`
- `overlap` · `{"default": 36, "maximum": 2047, "minimum": 0, "type": "integer"}`
- `nfft` · `{"default": 512, "maximum": 4096, "minimum": 4, "type": "integer"}`

## WeatherConfig

- `enabled` · `{"default": false, "type": "boolean"}`
- `model` · `{"const": "itu", "default": "itu", "type": "string"}`
- `spatial_mode` · `{"const": "uniform", "default": "uniform", "type": "string"}`
- `gas_enabled` · `{"default": true, "type": "boolean"}`
- `rain_enabled` · `{"default": true, "type": "boolean"}`
- `fog_enabled` · `{"default": true, "type": "boolean"}`
- `temperature_k` · `{"default": 288.15, "maximum": 350, "minimum": 180, "type": "number"}`
- `pressure_hpa` · `{"default": 1013.25, "description": "Total air pressure", "exclusiveMinimum": 0, "maximum": 1200, "type": "number"}`
- `water_vapor_density_g_m3` · `{"default": 7.5, "maximum": 100, "minimum": 0, "type": "number"}`
- `rain_rate_mm_h` · `{"default": 0.0, "maximum": 1000, "minimum": 0, "type": "number"}`
- `liquid_water_density_g_m3` · `{"default": 0.0, "maximum": 10, "minimum": 0, "type": "number"}`
- `liquid_water_temperature_k` · `{"default": 288.15, "maximum": 333.15, "minimum": 233.15, "type": "number"}`
- `polarization_tilt_deg` · `{"default": 0.0, "description": "H=0, V=90, circular=45", "maximum": 90, "minimum": -90, "type": "number"}`
- `elevation_mode` · `{"default": "fixed", "enum": ["auto", "fixed"], "type": "string"}`
- `elevation_deg` · `{"default": 0.0, "maximum": 90, "minimum": -90, "type": "number"}`
- `exposure_fraction` · `{"default": 1.0, "description": "Fraction of path in the specified medium", "maximum": 1, "minimum": 0, "type": "number"}`
