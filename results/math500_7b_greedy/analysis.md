# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **500** (id 0–499)
- Giải mã: greedy, DeepSeek-R1-Distill-Qwen-7B. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 57.6 (762) | 66.8 (961) | 71.0 (1111) | 76.0 (1334) | 78.6 (1495) | 83.0 (1897) |
| `rpdi_legacy_W16_l1.5` | 54.8 (806) | 64.4 (1004) | 69.2 (1154) | 74.2 (1364) | 75.8 (1521) | 79.0 (1939) |
| `standard` | 11.8 (976) | 27.2 (1381) | 44.8 (1694) | 62.2 (2127) | 71.2 (2429) | 82.0 (3117) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 46.0 | 33.2 | 26.2 | 18.4 | 13.4 | 6.8 |
| `rpdi_legacy_W16_l1.5` | 47.4 | 32.8 | 25.8 | 17.4 | 13.8 | 8.2 |
| `standard` | 87.4 | 71.0 | 53.2 | 34.8 | 25.0 | 13.4 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 99.4 | 99.4 | 99.4 | 99.4 | 99.4 | 99.4 |
| `rpdi_legacy_W16_l1.5` | 95.0 | 95.0 | 95.0 | 95.0 | 95.0 | 95.0 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 500 | 54.8 | 11.8 | +43.0 | [+38.6; +47.6] | [+39.2; +46.8] | 1.74e-58 | 0.83 | – | 3072 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 500 | 69.2 | 44.8 | +24.4 | [+20.2; +28.6] | [+20.8; +28.0] | 9.13e-28 | 0.68 | – | 4096 | Hơn |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 500 | 75.8 | 71.2 | +4.6 | [+1.2; +8.0] | [+1.8; +7.4] | 0.0117 | 0.63 | – | 8192 | Hơn |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 500 | 79.0 | 82.0 | -3.0 | [-6.2; +0.2] | [-5.8; -0.4] | 0.0912 | 0.62 | – | 8192 | Chưa kết luận |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 500 | 57.6 | 54.8 | +2.8 | [-0.8; +6.4] | [-0.2; +5.8] | 0.156 | 0.94 | 107% | 3072 | Không kém hơn quá δ |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 500 | 71.0 | 69.2 | +1.8 | [-1.4; +5.0] | [-0.8; +4.4] | 0.314 | 0.96 | 107% | 4096 | Không kém hơn quá δ |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 500 | 78.6 | 75.8 | +2.8 | [+0.0; +5.6] | [+0.4; +5.2] | 0.0704 | 0.98 | 161% | 8192 | Không kém hơn quá δ |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 500 | 83.0 | 79.0 | +4.0 | [+1.0; +7.0] | [+1.4; +6.6] | 0.0135 | 0.98 | -33% | > 8192 | Hơn |

- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 220 câu; ngược lại: 5 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 133 câu; ngược lại: 11 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 50 câu; ngược lại: 27 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 27 câu; ngược lại: 42 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 49 câu; ngược lại: 35 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 36 câu; ngược lại: 27 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 33 câu; ngược lại: 19 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 40 câu; ngược lại: 20 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

