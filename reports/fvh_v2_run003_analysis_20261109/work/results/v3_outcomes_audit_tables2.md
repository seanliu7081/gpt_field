TABLE_R
| run | rev | step | kind | grid | boxes / clearance | start inside an expanded box? | cell corners blocked | refused at 20 / 5 / 1 mm grid |
|---|---|---:|---|---|---|---|---|---|
| t04_002 | r2 | 276 | in flight (invalid_measured_start) after 1 actions | - | - | - | - | - |
| t04_002 | r2 | 369 | in flight (invalid_measured_start) after 10 actions | - | - | - | - | - |
| t04_003 | r3 | 270 | in flight (invalid_measured_start) after 3 actions | - | - | - | - | - |
| t04_004 | r4 | 515 | start refused | 429 x 1 mm | 3 / 55 mm | yes, by 5.08 mm | 8 of 8 | yes / yes / yes |
| t04_009 | r2 | 87 | start refused | 19 x 20 mm | 4 / 25 mm | yes, by 1.64 mm | 1 of 2 | yes / yes / yes |
| t08_002 | r3 | 870 | start refused | 63 x 5 mm | 3 / 35 mm | yes, by 3.65 mm | 1 of 1 | yes / yes / yes |
| t08_003 | r3 | 138 | start refused | 65 x 5 mm | 3 / 25 mm | yes, by 2.52 mm | 1 of 1 | yes / yes / yes |
| t08_003 | r3 | 628 | start refused | 87 x 5 mm | 3 / 35 mm | yes, by 4.78 mm | 4 of 8 | yes / yes / yes |
| t08_005 | r2 | 25 | start refused | 15 x 20 mm | 3 / 20 mm | no, 2.55 mm outside | 4 of 8 | yes / yes / no |
| t08_005 | r2 | 304 | start refused | 19 x 20 mm | 3 / 35 mm | yes, by 9.40 mm | 4 of 8 | yes / yes / yes |

TABLE_P
| run | rev | mug | aim error dx, dy mm | final error dx, dy mm | carry and release residual dx, dy mm | evaluator distance mm | DA3 plate-point error dx, dy mm | raw |
|---|---|---|---|---|---|---:|---|:-:|
| t04_001 | r1 | white | -18.7, +8.5 | -26.1, +12.7 | -7.5, +4.2 | 28.91 | -32.3, +3.8 | T |
| t04_001 | r1 | yellow | -33.0, +4.4 | -19.1, -2.6 | +13.8, -7.0 | 23.12 | -32.2, -0.7 | T |
| t04_002 | r2 | white | -9.3, -1.6 | -10.9, +1.4 | -1.6, +3.0 | 9.99 | -26.0, +8.5 | T |
| t04_002 | r2 | yellow | -16.7, +4.0 | -22.6, -3.6 | -5.9, -7.6 | 21.81 | -26.2, -5.3 | T |
| t04_003 | r3 | white | -27.6, -9.9 | -12.5, -0.4 | +15.1, +9.5 | 11.23 | -30.7, +0.2 | T |
| t04_003 | r3 | yellow | -28.2, -3.3 | -30.4, -4.0 | -2.2, -0.7 | 28.93 | -28.0, -0.8 | T |
| t04_004 | r4 | white | -8.7, -9.6 | -22.9, -0.4 | -14.2, +9.2 | 21.23 | -30.4, +3.0 | T |
| t04_004 | r4 | yellow | +5.7, -6.0 | -10.7, -8.4 | -16.4, -2.4 | 13.72 | -24.3, -4.5 | T |
| t04_005 | r3 | white | -29.2, +3.6 | -33.9, +3.2 | -4.7, -0.4 | 33.78 | -28.1, +9.2 | F |
| t04_005 | r3 | yellow | -31.4, +0.3 | -28.6, +9.9 | +2.8, +9.6 | 30.44 | -24.6, -9.6 | F |
| t04_006 | r1 | white | -37.8, -13.8 | -38.8, -2.1 | -1.0, +11.7 | 36.65 | -43.7, -1.6 | F |
| t04_006 | r1 | yellow | -33.0, +3.3 | -55.9, +5.5 | -23.0, +2.2 | 54.29 | -61.4, +11.5 | F |
| t04_007 | r3 | white | -21.5, -10.9 | -31.1, -16.1 | -9.7, -5.2 | 34.31 | no point measured | F |
| t04_007 | r3 | yellow | -2.6, -24.6 | +1.2, -13.1 | +3.8, +11.5 | 13.18 | no point measured | T |
| t04_008 | r1 | white | +2.0, -0.5 | +1.7, -2.2 | -0.3, -1.7 | 2.81 | -26.5, +12.6 | T |
| t04_008 | r1 | yellow | -22.2, +5.5 | -22.9, +2.4 | -0.8, -3.1 | 21.31 | -23.2, -3.8 | T |
| t04_009 | r2 | white | +12.6, +5.1 | +13.1, +12.9 | +0.5, +7.8 | 18.35 | -24.2, +7.8 | T |
| t04_009 | r2 | yellow | -27.6, +11.4 | -29.3, +23.6 | -1.8, +12.2 | 38.31 | -26.3, -5.2 | F |

TABLE_G
| run | rev | calls | model s | model s predicted from token counts at pooled rates | difference s | difference per call s |
|---|---|---:|---:|---:|---:|---:|
| t04_001 | r1 | 15 | 152.4 | 184.7 | -32.3 | -2.16 |
| t04_002 | r2 | 18 | 263.4 | 312.7 | -49.3 | -2.74 |
| t04_003 | r3 | 15 | 249.6 | 259.1 | -9.5 | -0.63 |
| t04_004 | r4 | 21 | 407.1 | 383.6 | +23.5 | +1.12 |
| t04_005 | r3 | 16 | 227.7 | 215.6 | +12.1 | +0.75 |
| t04_006 | r1 | 18 | 209.8 | 184.8 | +25.0 | +1.39 |
| t04_007 | r3 | 18 | 354.7 | 353.8 | +0.9 | +0.05 |
| t04_008 | r1 | 16 | 181.8 | 198.1 | -16.3 | -1.02 |
| t04_009 | r2 | 17 | 247.5 | 257.4 | -9.9 | -0.58 |
| t08_001 | r1 | 13 | 178.5 | 215.7 | -37.2 | -2.86 |
| t08_002 | r3 | 28 | 842.6 | 686.8 | +155.9 | +5.57 |
| t08_003 | r3 | 20 | 354.2 | 382.3 | -28.1 | -1.40 |
| t08_004 | r1 | 12 | 163.3 | 175.7 | -12.4 | -1.03 |
| t08_005 | r2 | 15 | 313.3 | 327.7 | -14.5 | -0.96 |
| t07_001 | r1 | 17 | 269.0 | 276.8 | -7.8 | -0.46 |

TABLE_K
| contrast | metric | mean A -> mean B | difference | ranges overlap? | difference / pooled within-revision sd | Welch p (rough) |
|---|---|---|---:|:-:|---:|---:|
| T04 r1->r2 | online s | 281 -> 386 | +105 (+37%) | no | 3.0 | 0.04 |
| T04 r1->r2 | actions | 499 -> 728 | +230 (+46%) | no | 4.5 | 0.01 |
| T04 r1->r2 | calls | 16 -> 18 | +1 (+7%) | yes | 0.9 | 0.34 |
| T04 r2->r3 | online s | 386 -> 403 | +17 (+4%) | yes | 0.2 | 0.80 |
| T04 r2->r3 | actions | 728 -> 681 | -48 (-7%) | yes | -0.4 | 0.62 |
| T04 r2->r3 | calls | 18 -> 16 | -1 (-7%) | yes | -0.9 | 0.34 |
| T04 r1->r3 | online s | 281 -> 403 | +122 (+44%) | no | 1.7 | 0.15 |
| T04 r1->r3 | actions | 499 -> 681 | +182 (+36%) | yes | 1.7 | 0.14 |
| T04 r1->r3 | calls | 16 -> 16 | +0 (+0%) | yes | 0.0 | 1.00 |
| T04 r3->r4 | online s | 403 -> 558 | +155 (+38%) | no | 1.6 | n/a (single run) |
| T04 r3->r4 | actions | 681 -> 757 | +76 (+11%) | yes | 0.6 | n/a (single run) |
| T04 r3->r4 | calls | 16 -> 21 | +5 (+29%) | no | 3.1 | n/a (single run) |
| T08 r1->r2 | online s | 250 -> 450 | +199 (+80%) | no | 13.8 | n/a (single run) |
| T08 r1->r2 | actions | 490 -> 936 | +446 (+91%) | no | 22.5 | n/a (single run) |
| T08 r1->r2 | calls | 12 -> 15 | +2 (+20%) | no | 3.5 | n/a (single run) |
| T08 r1->r3 | online s | 250 -> 765 | +515 (+206%) | no | 1.9 | 0.32 |
| T08 r1->r3 | actions | 490 -> 1106 | +616 (+126%) | no | 3.6 | 0.18 |
| T08 r1->r3 | calls | 12 -> 24 | +12 (+92%) | no | 2.9 | 0.22 |
