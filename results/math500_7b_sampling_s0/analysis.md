# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **500** (id 0–499)
- Giải mã: sampling T=0.6, top-p=0.95, seed 0, DeepSeek-R1-Distill-Qwen-7B. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 52.4 (758) | 64.0 (964) | 69.0 (1113) | 74.8 (1326) | 76.8 (1481) | 81.6 (1866) |
| `rpdi_legacy_W16_l1.5` | 51.4 (809) | 63.4 (1020) | 68.4 (1175) | 74.2 (1405) | 77.0 (1572) | 81.2 (1983) |
| `standard` | 9.0 (975) | 25.2 (1398) | 41.2 (1735) | 62.0 (2188) | 72.2 (2485) | 85.8 (3123) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 47.8 | 33.6 | 25.4 | 17.6 | 13.2 | 6.8 |
| `rpdi_legacy_W16_l1.5` | 50.2 | 34.2 | 27.2 | 17.8 | 14.8 | 6.8 |
| `standard` | 90.4 | 73.8 | 57.4 | 35.0 | 24.2 | 9.6 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 99.4 | 99.4 | 99.4 | 99.4 | 99.4 | 99.4 |
| `rpdi_legacy_W16_l1.5` | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 | 94.0 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 500 | 51.4 | 9.0 | +42.4 | [+38.0; +46.8] | [+38.8; +46.0] | 8.2e-60 | 0.83 | – | 3072 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 500 | 68.4 | 41.2 | +27.2 | [+22.8; +31.6] | [+23.4; +30.8] | 1.94e-30 | 0.68 | – | 4096 | Hơn |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 500 | 77.0 | 72.2 | +4.8 | [+1.4; +8.2] | [+2.0; +7.8] | 0.0106 | 0.63 | – | 8192 | Hơn |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 500 | 81.2 | 85.8 | -4.6 | [-7.6; -1.6] | [-7.0; -2.2] | 0.0032 | 0.63 | – | 8192 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 500 | 52.4 | 51.4 | +1.0 | [-3.0; +5.0] | [-2.4; +4.4] | 0.699 | 0.94 | 102% | 3072 | Chưa kết luận |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 500 | 69.0 | 68.4 | +0.6 | [-2.8; +4.0] | [-2.2; +3.4] | 0.82 | 0.95 | 102% | 4096 | Không kém hơn quá δ |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 500 | 76.8 | 77.0 | -0.2 | [-3.6; +3.2] | [-3.0; +2.6] | 1 | 0.94 | 96% | 8192 | Chưa kết luận |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 500 | 81.6 | 81.2 | +0.4 | [-2.8; +3.6] | [-2.4; +3.0] | 0.904 | 0.94 | 91% | 8192 | Không kém hơn quá δ |

- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 215 câu; ngược lại: 3 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 149 câu; ngược lại: 13 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 53 câu; ngược lại: 29 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 17 câu; ngược lại: 40 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 56 câu; ngược lại: 51 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 40 câu; ngược lại: 37 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 37 câu; ngược lại: 38 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 35 câu; ngược lại: 33 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

