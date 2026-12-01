# Observation space

Indices are zero-based and ranges are inclusive. Pure and PN residual use the same vector.

| Indices | Features | Count | Scaling |
|---|---|---:|---|
| 0 | Goal distance | 1 | / scale |
| 1 | Goal radial range rate | 1 | / 400 |
| 2-4 | Goal LOS unit vector | 3 | Unit vector |
| 5-7 | Goal LOS-rate vector | 3 | / 0.1 |
| 8 | Pursuer 1 distance | 1 | / scale |
| 9 | Pursuer 1 radial range rate | 1 | / 400 |
| 10-12 | Pursuer 1 LOS unit vector | 3 | Unit vector |
| 13-15 | Pursuer 1 LOS-rate vector | 3 | / 0.1 |
| 16 | Pursuer 2 distance | 1 | / scale |
| 17 | Pursuer 2 radial range rate | 1 | / 400 |
| 18-20 | Pursuer 2 LOS unit vector | 3 | Unit vector |
| 21-23 | Pursuer 2 LOS-rate vector | 3 | / 0.1 |
| 24-25 | Evader pitch and yaw | 2 | / pi |
| 26-27 | Actual evader Y/Z acceleration | 2 | / corresponding acceleration limit |

Radial range rate is dot(relative_position, relative_velocity) / distance: positive values indicate increasing separation. LOS rate is transverse relative velocity / max(distance, 20). These are scaled observations, not running-standardized inputs.

| Additional indices | Aero features | Count | Scaling |
|---|---|---:|---|
| 28 | Evader speed | 1 | / v_e0 |
| 29 | Local air density | 1 | / rho0 |
| 30-31 | Available evader Y/Z acceleration limits | 2 | / a_struct_ey, a_struct_ez |
| 32-33 | Pursuer speeds | 2 | / (v_p0 * max(0.55, difficulty)) |
| 34-35 | Available lateral acceleration limits of the two pursuers | 2 | / a_struct_py |
| 36 | Evader lateral position | 1 | / scale |
| 37 | Evader altitude minus cruise altitude | 1 | / scale |

Entries 26-27 use structural acceleration limits; entries 30-31 use dynamically available aerodynamic limits. Total: 38 entries.
