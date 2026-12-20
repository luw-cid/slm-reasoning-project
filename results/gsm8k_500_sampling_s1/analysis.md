# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **500** (id 100–599)
- Giải mã greedy. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 52.8 (440) | 72.0 (528) | 78.0 (558) | 78.4 (582) | 79.2 (599) | 79.6 (621) | 80.0 (637) | 80.0 (671) | 80.0 (721) |
| `rpdi_legacy_W16_l1.5` | 51.4 (445) | 71.8 (531) | 76.2 (566) | 78.2 (604) | 78.4 (630) | 79.0 (664) | 79.0 (689) | 79.8 (762) | 79.6 (846) |
| `standard` | 43.0 (459) | 55.0 (596) | 61.2 (701) | 73.8 (830) | 77.6 (911) | 81.2 (1010) | 82.2 (1072) | 83.0 (1215) | 83.2 (1318) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 55.0 | 18.8 | 6.8 | 3.8 | 2.8 | 1.6 | 1.4 | 0.6 | 0.6 |
| `rpdi_legacy_W16_l1.5` | 51.8 | 19.8 | 9.8 | 6.2 | 4.2 | 2.6 | 2.2 | 1.6 | 0.8 |
| `standard` | 62.6 | 46.6 | 35.4 | 19.2 | 13.8 | 6.8 | 5.2 | 2.0 | 1.0 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 | 16384 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 93.8 | 93.8 | 93.8 | 93.8 | 93.8 | 93.8 | 93.8 | 93.8 | 93.8 |
| `rpdi_legacy_W16_l1.5` | 62.2 | 62.6 | 62.6 | 62.6 | 62.6 | 62.6 | 62.6 | 62.6 | 62.6 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 500 | 71.8 | 55.0 | +16.8 | [+12.8; +21.0] | [+13.4; +20.4] | 1.25e-14 | 0.89 | – | 1536 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 500 | 76.2 | 61.2 | +15.0 | [+11.2; +19.0] | [+11.8; +18.4] | 2.26e-13 | 0.81 | – | 2048 | Hơn |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 500 | 72.0 | 71.8 | +0.2 | [-3.0; +3.4] | [-2.6; +3.0] | 1 | 0.99 | 101% | 1536 | Chưa kết luận |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 500 | 78.0 | 76.2 | +1.8 | [-1.0; +4.6] | [-0.6; +4.2] | 0.272 | 0.98 | 112% | 3072 | Không kém hơn quá δ |
| `rpdi_legacy_W16_l1.5@1024` | `standard@16384` | 500 | 76.2 | 83.2 | -7.0 | [-10.0; -4.2] | [-9.4; -4.6] | 3.31e-06 | 0.43 | 68% | 2048 | Kém hơn (chưa chứng minh trong δ) |
| `rpdi_legacy_W16_l1.5@1536` | `standard@16384` | 500 | 78.2 | 83.2 | -5.0 | [-7.8; -2.4] | [-7.4; -2.8] | 0.00047 | 0.46 | 47% | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `rpdi_legacy_W16_l1.5@2048` | `standard@16384` | 500 | 78.4 | 83.2 | -4.8 | [-7.6; -2.2] | [-7.2; -2.6] | 0.000717 | 0.48 | 14% | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `rpdi_legacy_W16_l1.5@16384` | `standard@16384` | 500 | 79.6 | 83.2 | -3.6 | [-6.4; -1.0] | [-5.8; -1.4] | 0.0133 | 0.64 | – | 3072 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@1024` | `standard@16384` | 500 | 78.0 | 83.2 | -5.2 | [-8.2; -2.2] | [-7.8; -2.8] | 0.000862 | 0.42 | 76% | 3072 | Kém hơn (chưa chứng minh trong δ) |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 105 câu; ngược lại: 21 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 93 câu; ngược lại: 18 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 36 câu; ngược lại: 35 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 31 câu; ngược lại: 22 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 11 câu; ngược lại: 46 câu.
- `rpdi_legacy_W16_l1.5@1536` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 12 câu; ngược lại: 37 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 12 câu; ngược lại: 36 câu.
- `rpdi_legacy_W16_l1.5@16384` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 15 câu; ngược lại: 33 câu.
- `hardtrunc_N100@1024` so với `standard@16384`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 16 câu; ngược lại: 42 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

