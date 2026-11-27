# v6 route report

- new length 718.68 m (old 722.83 m), finish gate new 718.68 m (old 721.83 m)
- new->old line distance: median 0.089 m, p90 0.202 m, max 1.072 m
- compile stats: {"length_m": 718.68, "stations": 3595, "feasible_pct": 99.75, "blocked_count": 9, "blocked_s_preview": [192.2, 192.4, 192.6, 192.8, 193.0, 193.2, 193.4, 193.6, 193.8], "min_turn_radius_m": 0.45, "tight_under_1p5m": 10, "mean_width_m": 1.39, "start_ok": true, "end_ok": true}
- pose frame check (old route, |recomputed - stored| station): window_00.json med 0.000 max 0.011 (n=48); window_01.json med 0.000 max 0.007 (n=48); window_02.json med 0.000 max 0.002 (n=48); window_03.json med 0.000 max 0.003 (n=48); window_04.json med 0.000 max 0.001 (n=48); window_05.json med 0.000 max 0.001 (n=48); window_06.json med 0.000 max 0.002 (n=48); window_07.json med 0.000 max 0.003 (n=48); window_08.json med 0.000 max 0.001 (n=48); window_09.json med 0.000 max 0.002 (n=48); window_10.json med 0.000 max 0.004 (n=48); window_11.json med 0.000 max 0.004 (n=48); window_12.json med 0.000 max 0.005 (n=48); window_13.json med 0.000 max 0.011 (n=48); stairs_standing.json med 0.000 max 0.000 (n=6)
- ground nan fraction 0.0000; |z(lat=0) - route z| p99 0.0000 m
- width carried from old route: median 1.54 m (studio exact-footprint width median 1.15 m, not used)

| zone (old m) | turn/3m old | turn/3m new | width old | width new |
|---|---|---|---|---|
| 100-500 | 5.8 deg | 5.5 deg | 1.78 | 1.76 |
| 0-10 | 28.4 deg | 34.4 deg | 1.08 | 1.08 |
| 186-215 | 10.5 deg | 9.0 deg | 1.63 | 1.63 |
| 528-548 | 15.6 deg | 16.5 deg | 1.83 | 1.83 |
| 668-680 | 16.3 deg | 8.3 deg | 1.08 | 1.08 |
| 686-697 | 4.1 deg | 6.8 deg | 1.58 | 1.54 |
| 698-721.83 | 26.5 deg | 17.3 deg | 2.16 | 2.08 |
