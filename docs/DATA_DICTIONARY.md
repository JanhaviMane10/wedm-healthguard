# Shift-log data dictionary

One row = one machine, one shift. File: `templates/shop_shift_log_template.csv`.

| Column | Unit | How to get it on the shop floor |
|---|---|---|
| day | integer | day counter (0 = first day of logging) |
| shift | 1 / 2 | shift number |
| machine_id | text | e.g. RW-MV1200S |
| machine_type | text | one of: Mitsubishi MV1200S, Mitsubishi MV2400S, Fanuc Robocut |
| material | text | D2, D3/HCHCr, OHNS, EN31, Mild steel, Aluminium, Carbide |
| thickness_mm | mm | workpiece height of the main job |
| taper_cut | 0/1 | 1 if any taper cutting in the shift |
| on_us, off_us | µs | pulse-on / pulse-off of the main cut (convert controller codes using the tech table) |
| sv_v | V | servo / gap voltage setting |
| wt_n | N | wire tension |
| cut_hours | h | cutting time from the machine's hour counter |
| ambient_c, water_temp_c | °C | shop thermometer / chiller display |
| speed_nominal_mm_min | mm/min | speed from the technology table for this job |
| speed_obs_mm_min | mm/min | actual average speed shown on the controller |
| conductivity_us_cm | µS/cm | water conductivity on the display (resistivity in kΩ·cm -> 1000 / value) |
| filter_dp_kgf_cm2 | kgf/cm² | filter pressure gauge |
| qc_dim_dev_um | µm | deviation measured on a QC test cut / first-off part |
| short_ratio_pct | % | short-circuit / abnormal-discharge % if the controller shows it (else leave blank) |
| wire_breaks | count | number of wire breaks in the shift |
| hrs_since_power_feed_contact, hrs_since_filter, hrs_since_di_resin, hrs_since_wire_guide | h | cutting hours since that part was last indexed / replaced |

`power_w`, `speed_ratio` and `cum_cut_hours` are calculated automatically by the app.
