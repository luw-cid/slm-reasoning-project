# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **500** (id 100–599)
- Giải mã greedy. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 51.4 (442) | 73.0 (534) | 77.0 (571) | 79.2 (605) | 79.8 (627) | 80.4 (658) | 80.4 (681) | 80.4 (737) | 80.4 (802) |
| `rpdi_legacy_W16_l1.5` | 53.8 (446) | 74.0 (537) | 80.8 (571) | 81.8 (597) | 82.0 (614) | 82.6 (640) | 82.8 (659) | 82.6 (707) | 82.6 (773) |
| `standard` | 42.2 (461) | 51.4 (607) | 61.6 (713) | 74.4 (850) | 79.2 (929) | 81.4 (1029) | 82.4 (1097) | 83.6 (1249) | 83.6 (1403) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 55.8 | 20.6 | 10.4 | 5.4 | 3.2 | 2.6 | 2.2 | 1.0 | 0.8 |
| `rpdi_legacy_W16_l1.5` | 52.6 | 20.0 | 8.6 | 3.6 | 3.0 | 2.2 | 1.8 | 0.8 | 0.8 |
| `standard` | 64.8 | 49.6 | 35.4 | 19.6 | 12.6 | 7.2 | 5.6 | 2.8 | 1.6 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 92.4 | 92.4 | 92.4 | 92.4 | 92.4 | 92.4 | 92.4 | 92.4 | 92.4 |
| `rpdi_legacy_W16_l1.5` | 64.2 | 64.6 | 64.6 | 64.6 | 64.6 | 64.6 | 64.6 | 64.6 | 64.6 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 500 | 74.0 | 51.4 | +22.6 | [+18.2; +27.0] | [+19.0; +26.2] | 5.18e-22 | 0.89 | – | 1536 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 500 | 80.8 | 61.6 | +19.2 | [+15.2; +23.2] | [+15.8; +22.6] | 6.38e-19 | 0.80 | – | 3072 | Hơn |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 500 | 73.0 | 74.0 | -1.0 | [-5.2; +3.2] | [-4.6; +2.6] | 0.714 | 1.00 | 96% | 1536 | Chưa kết luận |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 500 | 77.0 | 80.8 | -3.8 | [-7.6; +0.0] | [-7.0; -0.6] | 0.053 | 1.00 | 80% | 2048 | Chưa kết luận |
| `rpdi_legacy_W16_l1.5@1024` | `standard@16384` | 500 | 80.8 | 83.6 | -2.8 | [-5.6; +0.0] | [-5.2; -0.4] | 0.0704 | 0.41 | 87% | 3072 | Chưa kết luận |
| `rpdi_legacy_W16_l1.5@1536` | `standard@16384` | 500 | 81.8 | 83.6 | -1.8 | [-4.6; +0.8] | [-4.2; +0.4] | 0.253 | 0.43 | 80% | 4096 | Chưa kết luận |
| `rpdi_legacy_W16_l1.5@2048` | `standard@16384` | 500 | 82.0 | 83.6 | -1.6 | [-4.4; +1.0] | [-3.8; +0.6] | 0.312 | 0.44 | 64% | 4096 | Chưa kết luận |
| `rpdi_legacy_W16_l1.5@16384` | `standard@16384` | 500 | 82.6 | 83.6 | -1.0 | [-3.6; +1.6] | [-3.2; +1.2] | 0.56 | 0.55 | – | 8192 | Chưa kết luận |
| `hardtrunc_N100@1024` | `standard@16384` | 500 | 77.0 | 83.6 | -6.6 | [-10.2; -3.2] | [-9.6; -3.6] | 0.000317 | 0.41 | 70% | 2048 | Kém hơn (chưa chứng minh trong δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 132 câu; ngược lại: 19 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 112 câu; ngược lại: 16 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 57 câu; ngược lại: 62 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 34 câu; ngược lại: 53 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@16384`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 19 câu; ngược lại: 33 câu.
- `rpdi_legacy_W16_l1.5@1536` so với `standard@16384`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 20 câu; ngược lại: 29 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@16384`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 20 câu; ngược lại: 28 câu.
- `rpdi_legacy_W16_l1.5@16384` so với `standard@16384`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 21 câu; ngược lại: 26 câu.
- `hardtrunc_N100@1024` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 24 câu; ngược lại: 57 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

