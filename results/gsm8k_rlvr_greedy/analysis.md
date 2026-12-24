# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1219** (id 100–1318)
- Giải mã: greedy, RLVR checkpoint-400 và mô hình gốc. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 52.0 (434) | 72.6 (519) | 77.5 (547) | 78.4 (567) | 78.5 (579) | 78.6 (599) | 78.4 (619) | 78.5 (693) |
| `rlvr_hardtrunc_N100` | 62.9 (399) | 73.4 (444) | 75.3 (454) | 75.6 (459) | 75.6 (462) | 75.6 (469) | 75.6 (476) | 75.6 (502) |
| `rlvr_rpdi_legacy_W16_l1.5` | 64.1 (412) | 76.1 (449) | 77.5 (455) | 77.6 (458) | 77.6 (460) | 77.6 (464) | 77.6 (467) | 77.7 (481) |
| `rlvr_standard` | 62.7 (417) | 75.9 (451) | 76.9 (458) | 77.4 (464) | 77.5 (467) | 77.5 (472) | 77.6 (476) | 77.6 (493) |
| `rpdi_legacy_W16_l1.5` | 56.3 (443) | 74.4 (526) | 79.1 (558) | 80.1 (584) | 80.3 (604) | 80.1 (640) | 80.4 (673) | 80.4 (808) |
| `standard` | 47.9 (453) | 55.9 (580) | 65.0 (670) | 75.2 (776) | 77.7 (844) | 78.2 (959) | 78.8 (1069) | 78.7 (1502) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 51.4 | 19.0 | 6.7 | 2.5 | 2.2 | 1.9 | 1.9 | 1.8 |
| `rlvr_hardtrunc_N100` | 34.4 | 6.8 | 2.3 | 0.7 | 0.7 | 0.7 | 0.7 | 0.7 |
| `rlvr_rpdi_legacy_W16_l1.5` | 29.6 | 5.2 | 0.9 | 0.4 | 0.4 | 0.3 | 0.3 | 0.3 |
| `rlvr_standard` | 29.6 | 4.3 | 1.8 | 0.7 | 0.5 | 0.5 | 0.4 | 0.4 |
| `rpdi_legacy_W16_l1.5` | 50.2 | 19.4 | 7.6 | 4.4 | 3.6 | 3.3 | 3.3 | 3.3 |
| `standard` | 59.0 | 41.8 | 28.9 | 15.3 | 12.1 | 10.7 | 10.6 | 10.6 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 |
| `rlvr_hardtrunc_N100` | 87.4 | 87.4 | 87.4 | 87.4 | 87.4 | 87.4 | 87.4 | 87.4 |
| `rlvr_rpdi_legacy_W16_l1.5` | 25.1 | 25.1 | 25.1 | 25.1 | 25.1 | 25.1 | 25.1 | 25.1 |
| `rlvr_standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `rpdi_legacy_W16_l1.5` | 59.6 | 60.0 | 60.1 | 60.1 | 60.1 | 60.1 | 60.1 | 60.1 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rlvr_standard@768` | `standard@768` | 1219 | 75.9 | 55.9 | +19.9 | [+17.1; +22.6] | [+17.6; +22.1] | 2.34e-42 | 0.78 | – | 2048 | Hơn |
| `rlvr_standard@768` | `rpdi_legacy_W16_l1.5@768` | 1219 | 75.9 | 74.4 | +1.5 | [-0.7; +3.7] | [-0.3; +3.3] | 0.21 | 0.86 | 108% | 2048 | Không kém hơn quá δ |
| `rlvr_rpdi_legacy_W16_l1.5@768` | `rlvr_standard@768` | 1219 | 76.1 | 75.9 | +0.2 | [-1.1; +1.6] | [-0.8; +1.4] | 0.807 | 1.00 | 101% | 2048 | Tương đương (±δ) |
| `rlvr_hardtrunc_N100@768` | `rlvr_standard@768` | 1219 | 73.4 | 75.9 | -2.5 | [-4.4; -0.5] | [-4.1; -0.8] | 0.0168 | 0.98 | 88% | 1536 | Kém hơn (chưa chứng minh trong δ) |
| `rlvr_rpdi_legacy_W16_l1.5@768` | `rlvr_hardtrunc_N100@768` | 1219 | 76.1 | 73.4 | +2.7 | [+0.7; +4.6] | [+1.1; +4.3] | 0.00766 | 1.01 | 115% | 2048 | Hơn |
| `rlvr_standard@1024` | `standard@1024` | 1219 | 76.9 | 65.0 | +12.0 | [+9.4; +14.5] | [+9.8; +14.1] | 2.58e-19 | 0.68 | – | 2048 | Hơn |
| `rlvr_standard@1024` | `rpdi_legacy_W16_l1.5@1024` | 1219 | 76.9 | 79.1 | -2.1 | [-4.1; -0.2] | [-3.8; -0.4] | 0.0436 | 0.82 | 85% | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `rlvr_rpdi_legacy_W16_l1.5@1024` | `rlvr_standard@1024` | 1219 | 77.5 | 76.9 | +0.6 | [-0.7; +1.8] | [-0.4; +1.6] | 0.427 | 0.99 | 105% | 2048 | Tương đương (±δ) |
| `rlvr_hardtrunc_N100@1024` | `rlvr_standard@1024` | 1219 | 75.3 | 76.9 | -1.6 | [-3.5; +0.2] | [-3.3; -0.1] | 0.108 | 0.99 | 86% | 2048 | Chưa kết luận |
| `rlvr_rpdi_legacy_W16_l1.5@1024` | `rlvr_hardtrunc_N100@1024` | 1219 | 77.5 | 75.3 | +2.2 | [+0.4; +4.0] | [+0.7; +3.8] | 0.0217 | 1.00 | 121% | 2048 | Hơn |
| `rlvr_standard@2048` | `standard@2048` | 1219 | 77.5 | 77.7 | -0.2 | [-2.2; +2.0] | [-1.9; +1.6] | 0.939 | 0.55 | – | 2048 | Tương đương (±δ) |
| `rlvr_standard@2048` | `rpdi_legacy_W16_l1.5@2048` | 1219 | 77.5 | 80.3 | -2.8 | [-4.7; -0.9] | [-4.4; -1.1] | 0.00577 | 0.77 | -6% | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `rlvr_rpdi_legacy_W16_l1.5@2048` | `rlvr_standard@2048` | 1219 | 77.6 | 77.5 | +0.1 | [-1.1; +1.2] | [-0.9; +1.1] | 1 | 0.99 | 50% | 2048 | Tương đương (±δ) |
| `rlvr_hardtrunc_N100@2048` | `rlvr_standard@2048` | 1219 | 75.6 | 77.5 | -1.9 | [-3.8; -0.1] | [-3.4; -0.3] | 0.0542 | 0.99 | 1250% | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `rlvr_rpdi_legacy_W16_l1.5@2048` | `rlvr_hardtrunc_N100@2048` | 1219 | 77.6 | 75.6 | +2.0 | [+0.2; +3.8] | [+0.5; +3.4] | 0.0384 | 1.00 | 4% | 2048 | Hơn |
| `rlvr_standard@4096` | `standard@4096` | 1219 | 77.6 | 78.8 | -1.2 | [-3.3; +0.7] | [-3.0; +0.4] | 0.264 | 0.45 | – | 2048 | Tương đương (±δ) |
| `rlvr_standard@4096` | `rpdi_legacy_W16_l1.5@4096` | 1219 | 77.6 | 80.4 | -2.8 | [-4.7; -0.8] | [-4.4; -1.1] | 0.00612 | 0.71 | -79% | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `rlvr_rpdi_legacy_W16_l1.5@4096` | `rlvr_standard@4096` | 1219 | 77.6 | 77.6 | +0.0 | [-1.1; +1.1] | [-1.0; +1.0] | 1 | 0.98 | 100% | 2048 | Tương đương (±δ) |
| `rlvr_hardtrunc_N100@4096` | `rlvr_standard@4096` | 1219 | 75.6 | 77.6 | -2.0 | [-3.9; -0.2] | [-3.5; -0.4] | 0.0449 | 1.00 | 260% | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `rlvr_rpdi_legacy_W16_l1.5@4096` | `rlvr_hardtrunc_N100@4096` | 1219 | 77.6 | 75.6 | +2.0 | [+0.2; +3.8] | [+0.5; +3.4] | 0.0384 | 0.98 | 38% | 2048 | Hơn |
| `rlvr_standard@8192` | `standard@8192` | 1219 | 77.6 | 78.7 | -1.1 | [-3.1; +0.9] | [-2.8; +0.6] | 0.341 | 0.33 | – | 2048 | Tương đương (±δ) |
| `rlvr_standard@8192` | `rpdi_legacy_W16_l1.5@8192` | 1219 | 77.6 | 80.4 | -2.8 | [-4.7; -0.8] | [-4.4; -1.1] | 0.00612 | 0.61 | -62% | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `rlvr_rpdi_legacy_W16_l1.5@8192` | `rlvr_standard@8192` | 1219 | 77.7 | 77.6 | +0.1 | [-1.1; +1.2] | [-0.9; +1.1] | 1 | 0.98 | 92% | 2048 | Tương đương (±δ) |
| `rlvr_hardtrunc_N100@8192` | `rlvr_standard@8192` | 1219 | 75.6 | 77.6 | -2.0 | [-3.9; -0.2] | [-3.5; -0.4] | 0.0449 | 1.02 | 285% | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `rlvr_rpdi_legacy_W16_l1.5@8192` | `rlvr_hardtrunc_N100@8192` | 1219 | 77.7 | 75.6 | +2.1 | [+0.2; +3.9] | [+0.5; +3.5] | 0.0314 | 0.96 | 32% | 2048 | Hơn |

- `rlvr_standard@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 295 câu; ngược lại: 52 câu.
- `rlvr_standard@768` so với `rpdi_legacy_W16_l1.5@768`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 101 câu; ngược lại: 83 câu.
- `rlvr_rpdi_legacy_W16_l1.5@768` so với `rlvr_standard@768`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 35 câu; ngược lại: 32 câu.
- `rlvr_hardtrunc_N100@768` so với `rlvr_standard@768`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 59 câu; ngược lại: 89 câu.
- `rlvr_rpdi_legacy_W16_l1.5@768` so với `rlvr_hardtrunc_N100@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 89 câu; ngược lại: 56 câu.
- `rlvr_standard@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 210 câu; ngược lại: 64 câu.
- `rlvr_standard@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 64 câu; ngược lại: 90 câu.
- `rlvr_rpdi_legacy_W16_l1.5@1024` so với `rlvr_standard@1024`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 32 câu; ngược lại: 25 câu.
- `rlvr_hardtrunc_N100@1024` so với `rlvr_standard@1024`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 60 câu; ngược lại: 80 câu.
- `rlvr_rpdi_legacy_W16_l1.5@1024` so với `rlvr_hardtrunc_N100@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 78 câu; ngược lại: 51 câu.
- `rlvr_standard@2048` so với `standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 85 câu; ngược lại: 87 câu.
- `rlvr_standard@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 55 câu; ngược lại: 89 câu.
- `rlvr_rpdi_legacy_W16_l1.5@2048` so với `rlvr_standard@2048`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 26 câu; ngược lại: 25 câu.
- `rlvr_hardtrunc_N100@2048` so với `rlvr_standard@2048`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 54 câu; ngược lại: 77 câu.
- `rlvr_rpdi_legacy_W16_l1.5@2048` so với `rlvr_hardtrunc_N100@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 74 câu; ngược lại: 50 câu.
- `rlvr_standard@4096` so với `standard@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 71 câu; ngược lại: 86 câu.
- `rlvr_standard@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 56 câu; ngược lại: 90 câu.
- `rlvr_rpdi_legacy_W16_l1.5@4096` so với `rlvr_standard@4096`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 26 câu; ngược lại: 26 câu.
- `rlvr_hardtrunc_N100@4096` so với `rlvr_standard@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 54 câu; ngược lại: 78 câu.
- `rlvr_rpdi_legacy_W16_l1.5@4096` so với `rlvr_hardtrunc_N100@4096`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 74 câu; ngược lại: 50 câu.
- `rlvr_standard@8192` so với `standard@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 73 câu; ngược lại: 86 câu.
- `rlvr_standard@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 56 câu; ngược lại: 90 câu.
- `rlvr_rpdi_legacy_W16_l1.5@8192` so với `rlvr_standard@8192`: **Tương đương trong biên ±δ (KTC 90% nằm trong (−δ, +δ), tương đương kiểm định TOST α = 0,05)**. Target đúng mà reference sai: 27 câu; ngược lại: 26 câu.
- `rlvr_hardtrunc_N100@8192` so với `rlvr_standard@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 54 câu; ngược lại: 78 câu.
- `rlvr_rpdi_legacy_W16_l1.5@8192` so với `rlvr_hardtrunc_N100@8192`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 75 câu; ngược lại: 50 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

