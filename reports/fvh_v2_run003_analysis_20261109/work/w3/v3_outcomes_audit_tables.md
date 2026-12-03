TABLE_A
| run | rev | end | online s | first raw s (step) | actions | calls exe/mea/fin/other | model s (share) | latency mean / median s | raw T | strict T | strict hold | combined |
|---|---|---|---:|---:|---:|---|---:|---:|:-:|:-:|:-:|:-:|
| t04_001 | r1 | finish | 243.8 | 229.9 (435) | 459 | 15: 11/3/1/0 | 152.4 (63%) | 10.2 / 7.2 | T | F | T | F |
| t04_006 | r1 | finish | 320.0 | never | 563 | 18: 12/5/1/0 | 209.8 (66%) | 11.7 / 10.7 | F | F | F | F |
| t04_008 | r1 | finish | 279.1 | 257.5 (444) | 474 | 16: 13/2/1/0 | 181.8 (65%) | 11.4 / 7.5 | T | T | T | T |
| t04_002 | r2 | finish | 405.5 | 368.7 (669) | 757 | 18: 13/4/1/0 | 263.4 (65%) | 14.6 / 10.9 | T | T | T | T |
| t04_009 | r2 | finish | 366.8 | never | 700 | 17: 15/1/1/0 | 247.5 (67%) | 14.6 / 9.6 | F | T | T | F |
| t04_003 | r3 | finish | 373.2 | 347.9 (586) | 649 | 15: 11/3/1/0 | 249.6 (67%) | 16.6 / 16.2 | T | T | T | T |
| t04_005 | r3 | finish | 325.2 | never | 561 | 16: 13/2/1/0 | 227.7 (70%) | 14.2 / 13.2 | F | T | T | F |
| t04_007 | r3 | finish | 511.3 | never | 832 | 18: 12/5/1/0 | 354.7 (69%) | 19.7 / 16.9 | F | T | T | F |
| t04_004 | r4 | finish | 558.0 | 501.8 (626) | 757 | 21: 17/3/1/0 | 407.1 (73%) | 19.4 / 13.8 | T | T | T | T |
| t08_001 | r1 | finish | 260.6 | 239.9 (438) | 476 | 13: 11/1/1/0 | 178.5 (68%) | 13.7 / 12.1 | T | F | T | F |
| t08_004 | r1 | finish | 240.1 | 215.4 (465) | 504 | 12: 10/1/1/0 | 163.3 (68%) | 13.6 / 8.3 | T | T | T | T |
| t08_005 | r2 | finish | 449.8 | 429.7 (861) | 936 | 15: 13/1/1/0 | 313.3 (70%) | 20.9 / 16.9 | T | T | T | T |
| t08_002 | r3 | user_stop | 1041.3 | never | 1278 | 28: 20/8/0/0 | 842.6 (81%) | 30.1 / 25.9 | F | F | n/a | F |
| t08_003 | r3 | user_stop | 489.1 | never | 935 | 20: 16/4/0/0 | 354.2 (72%) | 17.7 / 18.1 | F | F | n/a | F |
| t07_001 | r1 | finish | 358.2 | 320.2 (445) | 510 | 17: 15/1/1/0 | 269.0 (75%) | 15.8 / 12.3 | T | T | T | T |

TABLE_ATOMS
| run | rev | goal atom | xy distance to target mm | raw | strict at terminal | failing checks at terminal | strict after hold |
|---|---|---|---:|:-:|:-:|---|:-:|
| t04_001 | r1 | on porcelain_mug_1 plate_1 | 28.91 (limit 30) | T | T | none | T |
| t04_001 | r1 | on white_yellow_mug_1 plate_2 | 23.12 (limit 30) | T | F | at_rest | T |
| t04_006 | r1 | on porcelain_mug_1 plate_1 | 36.65 (limit 30) | F | T | none | T |
| t04_006 | r1 | on white_yellow_mug_1 plate_2 | 54.29 (limit 30) | F | F | com_over_target_footprint, supported_only_by_target | F |
| t04_008 | r1 | on porcelain_mug_1 plate_1 | 2.81 (limit 30) | T | T | none | T |
| t04_008 | r1 | on white_yellow_mug_1 plate_2 | 21.31 (limit 30) | T | T | none | T |
| t04_002 | r2 | on porcelain_mug_1 plate_1 | 9.99 (limit 30) | T | T | none | T |
| t04_002 | r2 | on white_yellow_mug_1 plate_2 | 21.81 (limit 30) | T | T | none | T |
| t04_009 | r2 | on porcelain_mug_1 plate_1 | 18.35 (limit 30) | T | T | none | T |
| t04_009 | r2 | on white_yellow_mug_1 plate_2 | 38.31 (limit 30) | F | T | none | T |
| t04_003 | r3 | on porcelain_mug_1 plate_1 | 11.23 (limit 30) | T | T | none | T |
| t04_003 | r3 | on white_yellow_mug_1 plate_2 | 28.93 (limit 30) | T | T | none | T |
| t04_005 | r3 | on porcelain_mug_1 plate_1 | 33.78 (limit 30) | F | T | none | T |
| t04_005 | r3 | on white_yellow_mug_1 plate_2 | 30.44 (limit 30) | F | T | none | T |
| t04_007 | r3 | on porcelain_mug_1 plate_1 | 34.31 (limit 30) | F | T | none | T |
| t04_007 | r3 | on white_yellow_mug_1 plate_2 | 13.18 (limit 30) | T | T | none | T |
| t04_004 | r4 | on porcelain_mug_1 plate_1 | 21.23 (limit 30) | T | T | none | T |
| t04_004 | r4 | on white_yellow_mug_1 plate_2 | 13.72 (limit 30) | T | T | none | T |
| t08_001 | r1 | on moka_pot_1 flat_stove_1_cook_region | 48.20 (region half-size 75; margin 27.0) | T | F | at_rest | T |
| t08_001 | r1 | on moka_pot_2 flat_stove_1_cook_region | 44.73 (region half-size 75; margin 31.8) | T | T | none | T |
| t08_004 | r1 | on moka_pot_1 flat_stove_1_cook_region | 52.72 (region half-size 75; margin 22.6) | T | T | none | T |
| t08_004 | r1 | on moka_pot_2 flat_stove_1_cook_region | 68.53 (region half-size 75; margin 19.5) | T | T | none | T |
| t08_005 | r2 | on moka_pot_1 flat_stove_1_cook_region | 47.90 (region half-size 75; margin 27.1) | T | T | none | T |
| t08_005 | r2 | on moka_pot_2 flat_stove_1_cook_region | 73.00 (region half-size 75; margin 7.3) | T | T | none | T |
| t08_002 | r3 | on moka_pot_1 flat_stove_1_cook_region | 98.13 (region half-size 75; margin 3.4) | T | F | orientation_kept | n/a |
| t08_002 | r3 | on moka_pot_2 flat_stove_1_cook_region | 268.24 (region half-size 75; margin -176.3) | F | F | com_over_region, supported_by_target, supported_only_by_target | n/a |
| t08_003 | r3 | on moka_pot_1 flat_stove_1_cook_region | 461.50 (region half-size 75; margin -386.5) | F | F | at_rest, com_over_region, not_held, supported_by_target, supported_only_by_target | n/a |
| t08_003 | r3 | on moka_pot_2 flat_stove_1_cook_region | 41.27 (region half-size 75; margin 37.3) | T | F | orientation_kept | n/a |
| t07_001 | r1 | in alphabet_soup_1 basket_1_contain_region | n/a  | T | T | none | T |
| t07_001 | r1 | in cream_cheese_1 basket_1_contain_region | n/a  | T | T | none | T |

TABLE_B
| run | rev | grip closures | actions transit / contact / gripper / hold | interrupted: transit stall / contact stall / grip budget / route refusal (start + in-flight) | boxes per transit min/med/max (transits) | measure calls / points | forbidden samples (episodes) |
|---|---|---:|---|---|---|---|---|
| t04_001 | r1 | 2 | 218 / 180 / 58 / 3 | 2 / 1 / 2 / 0 + 0 | 0/0/0 (12) | 3 / 9 | 0 (0) |
| t04_006 | r1 | 2 | 184 / 317 / 57 / 5 | 2 / 3 / 2 / 0 + 0 | 0/0/0 (9) | 5 / 11 | 1064 (2) |
| t04_008 | r1 | 2 | 193 / 218 / 61 / 2 | 2 / 1 / 2 / 0 + 0 | 0/0/0 (13) | 2 / 8 | 4 (1) |
| t04_002 | r2 | 2 | 188 / 507 / 58 / 4 | 2 / 2 / 2 / 0 + 2 | 3/3/4 (10) | 4 / 11 | 0 (0) |
| t04_009 | r2 | 2 | 151 / 481 / 66 / 2 | 2 / 1 / 3 / 1 + 0 | 3/4/4 (9) | 1 / 4 | 18 (1) |
| t04_003 | r3 | 2 | 191 / 397 / 58 / 3 | 2 / 1 / 2 / 0 + 1 | 3/3/4 (10) | 3 / 9 | 13 (1) |
| t04_005 | r3 | 2 | 174 / 307 / 78 / 2 | 2 / 1 / 3 / 0 + 0 | 3/3/4 (11) | 2 / 8 | 1023 (1) |
| t04_007 | r3 | 3 | 147 / 583 / 97 / 5 | 2 / 2 / 3 / 0 + 0 | 3/3/4 (9) | 5 / 11 | 0 (0) |
| t04_004 | r4 | 2 | 242 / 452 / 59 / 4 | 2 / 3 / 2 / 1 + 0 | 3/3/3 (14) | 3 / 13 | 41 (1) |
| t08_001 | r1 | 2 | 260 / 154 / 61 / 1 | 2 / 1 / 2 / 0 + 0 | 0/0/0 (14) | 1 / 3 | 53 (1) |
| t08_004 | r1 | 2 | 257 / 188 / 58 / 1 | 0 / 1 / 2 / 0 + 0 | 1/1/1 (14) | 1 / 3 | 565 (2) |
| t08_005 | r2 | 2 | 230 / 645 / 58 / 3 | 1 / 0 / 2 / 2 + 0 | 3/3/3 (13) | 1 / 4 | 874 (2) |
| t08_002 | r3 | 2 | 454 / 743 / 72 / 9 | 3 / 5 / 2 / 1 + 0 | 3/3/3 (20) | 8 / 13 | 13812 (7) |
| t08_003 | r3 | 3 | 398 / 454 / 77 / 6 | 3 / 1 / 2 / 2 + 0 | 3/3/3 (14) | 4 / 8 | 4612 (1) |
| t07_001 | r1 | 2 | 270 / 183 / 56 / 1 | 3 / 3 / 1 / 0 + 0 | 0/0/0 (16) | 1 / 3 | 3065 (4) |

TABLE_CONTACT
| run | rev | forbidden samples | by class and pair (samples) | episodes [first step-last step: samples] |
|---|---|---:|---|---|
| t04_001 | r1 | 0 | none | none |
| t04_006 | r1 | 1064 | robot_nonfinger_manipulated_object — robot0_gripper ~ white_yellow_mug_1: 1040; manipulated_object_scene — plate_2 ~ white_yellow_mug_1: 24 | 385-405: 1040; 523-524: 24 |
| t04_008 | r1 | 4 | manipulated_object_scene — porcelain_mug_1 ~ tomato_sauce_obstacle_1: 4 | 112-113: 4 |
| t04_002 | r2 | 0 | none | none |
| t04_009 | r2 | 18 | manipulated_object_scene — plate_2 ~ white_yellow_mug_1: 18 | 610-611: 18 |
| t04_003 | r3 | 13 | manipulated_object_scene — porcelain_mug_1 ~ tomato_sauce_obstacle_1: 13 | 136-144: 13 |
| t04_005 | r3 | 1023 | manipulated_object_scene — porcelain_mug_1 ~ tomato_sauce_obstacle_1: 1023 | 97-121: 1023 |
| t04_007 | r3 | 0 | none | none |
| t04_004 | r4 | 41 | manipulated_object_scene — porcelain_mug_1 ~ tomato_sauce_obstacle_1: 41 | 116-120: 41 |
| t08_001 | r1 | 53 | manipulated_object_scene — flat_stove_1 ~ moka_pot_1: 53 | 468-469: 53 |
| t08_004 | r1 | 565 | manipulated_object_scene — flat_stove_1 ~ moka_pot_2: 492; manipulated_object_scene — flat_stove_1 ~ moka_pot_1: 73 | 219-230: 492; 483-484: 73 |
| t08_005 | r2 | 874 | manipulated_object_scene — flat_stove_1 ~ moka_pot_2: 655; manipulated_object_scene — flat_stove_1 ~ moka_pot_1: 219 | 440-448: 655; 861-872: 219 |
| t08_002 | r3 | 13812 | manipulated_object_scene — flat_stove_1 ~ moka_pot_1: 11601; robot_nonfinger_manipulated_object — moka_pot_1 ~ robot0_gripper: 1636; robot_scene — arena ~ robot0_gripper: 575 | 329-384: 2415; 514-563: 2041; 691-713: 540; 720-744: 2122; 805-888: 3707; 1022-1056: 2370; 1122-1135: 617 |
| t08_003 | r3 | 4612 | manipulated_object_scene — flat_stove_1 ~ moka_pot_2: 4612 | 320-453: 4612 |
| t07_001 | r1 | 3065 | robot_nonfinger_manipulated_object — basket_1 ~ robot0_gripper: 1778; manipulated_object_scene — alphabet_soup_1 ~ basket_1: 700; robot_scene — arena ~ robot0_gripper: 587 | 176-205: 1545; 307-318: 583; 329-330: 4; 469-497: 933 |

TABLE_C
| run | rev | first call UTC | tokens in / out / reasoning | reasoning per call | visible per call | visible tok/s | output tok/s | model s minus pooled-rate prediction | sim s/action | guard s/action | other s/action | vision tools s |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t04_001 | r1 | 11-09 21:01 | 125900 / 3946 / 1528 | 102 | 161 | 78.2 | 31.4 | -32.3 | 0.143 | 0.025 | 0.009 | 10.1 |
| t04_006 | r1 | 11-10 07:55 | 134864 / 4010 / 1207 | 67 | 156 | 57.0 | 22.5 | +25.0 | 0.123 | 0.021 | 0.009 | 23.8 |
| t04_008 | r1 | 11-10 16:35 | 137164 / 4421 / 1607 | 100 | 176 | 73.5 | 28.4 | -16.3 | 0.127 | 0.022 | 0.008 | 23.0 |
| t04_002 | r2 | 11-10 04:31 | 155241 / 7466 / 3178 | 177 | 238 | 83.6 | 32.5 | -49.3 | 0.125 | 0.021 | 0.011 | 23.8 |
| t04_009 | r2 | 11-10 16:52 | 131664 / 6579 / 2297 | 135 | 252 | 69.2 | 30.5 | -9.9 | 0.125 | 0.021 | 0.011 | 9.2 |
| t04_003 | r3 | 11-10 05:41 | 131368 / 6592 / 2536 | 169 | 270 | 73.7 | 29.3 | -9.5 | 0.122 | 0.021 | 0.012 | 23.0 |
| t04_005 | r3 | 11-10 07:44 | 153065 / 5734 / 1695 | 106 | 252 | 67.8 | 28.4 | +12.1 | 0.125 | 0.021 | 0.011 | 9.3 |
| t04_007 | r3 | 11-10 16:07 | 153399 / 8388 / 3851 | 214 | 252 | 72.7 | 26.9 | +0.9 | 0.124 | 0.022 | 0.013 | 24.2 |
| t04_004 | r4 | 11-10 06:28 | 202739 / 9126 / 4015 | 191 | 243 | 69.5 | 25.4 | +23.5 | 0.125 | 0.021 | 0.018 | 26.5 |
| t08_001 | r1 | 11-09 21:36 | 93605 / 4684 / 2233 | 172 | 189 | 79.4 | 30.2 | -37.2 | 0.119 | 0.024 | 0.009 | 9.8 |
| t08_004 | r1 | 11-10 16:40 | 86375 / 3748 / 1688 | 141 | 172 | 75.0 | 26.3 | -12.4 | 0.104 | 0.020 | 0.010 | 8.8 |
| t08_005 | r2 | 11-10 16:59 | 119529 / 7740 / 3746 | 250 | 266 | 77.7 | 27.4 | -14.5 | 0.105 | 0.020 | 0.012 | 8.7 |
| t08_002 | r3 | 11-10 08:05 | 230429 / 15162 / 8431 | 301 | 240 | 51.7 | 18.9 | +155.9 | 0.103 | 0.020 | 0.013 | 24.8 |
| t08_003 | r3 | 11-10 16:17 | 158034 / 9111 / 4095 | 205 | 251 | 69.2 | 28.5 | -28.1 | 0.102 | 0.020 | 0.013 | 9.2 |
| t07_001 | r1 | 11-10 03:36 | 124780 / 5647 / 2910 | 171 | 161 | 67.2 | 24.6 | -7.8 | 0.126 | 0.022 | 0.009 | 9.0 |

TABLE_D
| cell | runs | online s | actions | calls | model s | reasoning tokens | contact-profile actions | raw at terminal | combined |
|---|---|---|---|---|---|---|---|---|---|
| T04 r1 | 001, 006, 008 | 244, 320, 279 (sd 38, cv 14%) | 459, 563, 474 (sd 56, cv 11%) | 15, 18, 16 (sd 2, cv 9%) | 152, 210, 182 (sd 29, cv 16%) | 1528, 1207, 1607 (sd 212, cv 15%) | 180, 317, 218 (sd 71, cv 30%) | 2/3 | 1/3 |
| T04 r2 | 002, 009 | 405, 367 (sd 27, cv 7%) | 757, 700 (sd 40, cv 6%) | 18, 17 (sd 1, cv 4%) | 263, 247 (sd 11, cv 4%) | 3178, 2297 (sd 623, cv 23%) | 507, 481 (sd 18, cv 4%) | 1/2 | 1/2 |
| T04 r3 | 003, 005, 007 | 373, 325, 511 (sd 97, cv 24%) | 649, 561, 832 (sd 138, cv 20%) | 15, 16, 18 (sd 2, cv 9%) | 250, 228, 355 (sd 68, cv 24%) | 2536, 1695, 3851 (sd 1087, cv 40%) | 397, 307, 583 (sd 141, cv 33%) | 1/3 | 1/3 |
| T04 r4 | 004 | 558 | 757 | 21 | 407 | 4015 | 452 | 1/1 | 1/1 |
| T08 r1 | 001, 004 | 261, 240 (sd 14, cv 6%) | 476, 504 (sd 20, cv 4%) | 13, 12 (sd 1, cv 6%) | 179, 163 (sd 11, cv 6%) | 2233, 1688 (sd 385, cv 20%) | 154, 188 (sd 24, cv 14%) | 2/2 | 1/2 |
| T08 r2 | 005 | 450 | 936 | 15 | 313 | 3746 | 645 | 1/1 | 1/1 |
| T08 r3 | 002, 003 | 1041, 489 (sd 390, cv 51%) | 1278, 935 (sd 243, cv 22%) | 28, 20 (sd 6, cv 24%) | 843, 354 (sd 345, cv 58%) | 8431, 4095 (sd 3066, cv 49%) | 743, 454 (sd 204, cv 34%) | 0/2 | 0/2 |
| T07 r1 | 001 | 358 | 510 | 17 | 269 | 2910 | 183 | 1/1 | 1/1 |

TABLE_E
| run | rev | upward moves in transit profile: n / actions / mm | upward moves in contact profile: n / actions / mm | mm per action transit / contact | releases: failed of n (model s after) | loaded transit stalls: n (model s after) |
|---|---|---|---|---|---|---|
| t04_001 | r1 | 4 / 42 / 465 | 0 / 0 / 0 | 6.8 / 1.24 | 2 of 2 (11.5) | 2 (13.7) |
| t04_006 | r1 | 4 / 44 / 460 | 0 / 0 / 0 | 6.8 / 1.27 | 2 of 2 (12.9) | 2 (20.1) |
| t04_008 | r1 | 5 / 50 / 525 | 0 / 0 / 0 | 10.3 / 1.23 | 2 of 2 (10.6) | 2 (23.4) |
| t04_002 | r2 | 3 / 23 / 325 | 4 / 223 / 285 | 5.7 / 1.27 | 2 of 2 (19.0) | 2 (23.1) |
| t04_009 | r2 | 1 / 10 / 115 | 5 / 289 / 350 | 10.3 / 1.21 | 2 of 2 (17.7) | 2 (19.6) |
| t04_003 | r3 | 3 / 22 / 306 | 3 / 150 / 205 | 6.3 / 1.30 | 2 of 2 (22.3) | 2 (33.8) |
| t04_005 | r3 | 4 / 41 / 370 | 2 / 116 / 140 | 9.6 / 1.22 | 2 of 2 (24.8) | 2 (26.5) |
| t04_007 | r3 | 3 / 29 / 225 | 4 / 245 / 295 | 9.8 / 1.21 | 3 of 3 (38.2) | 2 (44.0) |
| t04_004 | r4 | 4 / 45 / 389 | 4 / 223 / 270 | 7.9 / 1.25 | 2 of 2 (27.5) | 2 (26.4) |
| t08_001 | r1 | 6 / 69 / 710 | 0 / 0 / 0 | 10.3 / 1.21 | 2 of 2 (12.4) | 2 (24.5) |
| t08_004 | r1 | 6 / 70 / 700 | 0 / 0 / 0 | 9.8 / 1.26 | 2 of 2 (15.2) | 0 (0.0) |
| t08_005 | r2 | 2 / 23 / 282 | 7 / 424 / 485 | 9.4 / 1.21 | 2 of 2 (25.9) | 1 (61.6) |
| t08_002 | r3 | 3 / 35 / 414 | 4 / 220 / 280 | 4.8 / 1.25 | 2 of 3 (28.0) | 3 (60.6) |
| t08_003 | r3 | 2 / 27 / 256 | 4 / 241 / 275 | 5.4 / 1.17 | 2 of 2 (15.8) | 3 (34.5) |
| t07_001 | r1 | 5 / 67 / 772 | 0 / 0 / 0 | 10.8 / 1.30 | 1 of 2 (6.0) | 3 (63.6) |

TABLE_F
| quantity | H1 (2026-11-02) | V3 r1 #001 | V3 r1 #006 | V3 r1 #008 |
|---|---:|---:|---:|---:|
| stopping rule | oracle stop at first raw success | model finish | model finish | model finish |
| reported clock | control minus video 287.3 s (+ 17.4 s plan call) | online 243.8 s | online 320.0 s | online 279.1 s |
| reset to first raw success, model waits included, video excluded (s) | 304.7 | 229.9 | never | 257.5 |
| actions to first raw success | 549 | 435 | never | 444 |
| model calls completed by first raw success | 14 | 13 | never | 13 |
| model seconds by first raw success | 217.7 | 142.9 | never | 165.0 |
| simulator seconds by first raw success | 68.4 | 62.4 | never | 56.3 |
| guard + vision tool seconds by first raw success | 0 | 20.8 | never | 32.8 |
| gripper command at first raw success | closed (mug held) | open | never | closed |
| seconds from first raw success to finish claim | no finish phase | 13.9 | never | 21.7 |
| mug-to-plate xy distance at end, white / yellow (mm) | 15.04 / 15.98 | 28.91 / 23.12 | 36.65 / 54.29 | 2.81 / 21.31 |
| forbidden contact samples (episodes) | 3372 (3) | 0 (0) | 1064 (2) | 4 (1) |
| tokens in / out / reasoning | 646037 / 5544 / 1823 | 125900 / 3946 / 1528 | 134864 / 4010 / 1207 | 137164 / 4421 / 1607 |

H1_PRED: H1's 13 execution calls took 200.3 s; V3's pooled per-token rates predict 189.6 s for the same token counts (1604 reasoning, 3426 visible), excess +10.7 s.
H1_SPEED: H1 visible tokens per second 58.8, output tokens per second 31.6.
