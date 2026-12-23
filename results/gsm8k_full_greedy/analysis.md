# Kết quả RPDI-EE trên vLLM theo ngân sách token

- Số câu chung: **1219** (id 100–1318)
- Giải mã: greedy. Mỗi cặp (câu, phương pháp) sinh một lần ở ngân sách lớn nhất; các ngân sách nhỏ hơn suy ra bằng cách cắt chuỗi token.

## Accuracy % (token trung bình)

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 52.0 (434) | 72.6 (519) | 77.5 (547) | 78.4 (567) | 78.5 (579) | 78.6 (599) | 78.4 (619) | 78.5 (693) |
| `rpdi_legacy_W16_l1.5` | 56.3 (443) | 74.4 (526) | 79.1 (558) | 80.1 (584) | 80.3 (604) | 80.1 (640) | 80.4 (673) | 80.4 (808) |
| `standard` | 47.9 (453) | 55.9 (580) | 65.0 (670) | 75.2 (776) | 77.7 (844) | 78.2 (959) | 78.8 (1069) | 78.7 (1502) |

## Tỷ lệ cạn ngân sách %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 51.4 | 19.0 | 6.7 | 2.5 | 2.2 | 1.9 | 1.9 | 1.8 |
| `rpdi_legacy_W16_l1.5` | 50.2 | 19.4 | 7.6 | 4.4 | 3.6 | 3.3 | 3.3 | 3.3 |
| `standard` | 59.0 | 41.8 | 28.9 | 15.3 | 12.1 | 10.7 | 10.6 | 10.6 |

## Tỷ lệ phanh trong pha suy nghĩ %

| Phương pháp | 512 | 768 | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hardtrunc_N100` | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 | 92.6 |
| `rpdi_legacy_W16_l1.5` | 59.6 | 60.0 | 60.1 | 60.1 | 60.1 | 60.1 | 60.1 | 60.1 |
| `standard` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## So sánh chính (biên δ = 3 điểm, bootstrap 10000 lần)

| Target | Reference | n | Acc T | Acc R | Δ (T−R) | KTC 95% | KTC 90% | McNemar p | Token T/R | Phục hồi | `standard` cần ngân sách | Kết luận |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `rpdi_legacy_W16_l1.5@768` | `standard@768` | 1219 | 74.4 | 55.9 | +18.5 | [+15.8; +21.1] | [+16.2; +20.7] | 5.91e-40 | 0.91 | – | 1536 | Hơn |
| `rpdi_legacy_W16_l1.5@1024` | `standard@1024` | 1219 | 79.1 | 65.0 | +14.1 | [+11.7; +16.5] | [+12.1; +16.1] | 6.73e-31 | 0.83 | – | > 8192 | Hơn |
| `rpdi_legacy_W16_l1.5@2048` | `standard@2048` | 1219 | 80.3 | 77.7 | +2.6 | [+0.8; +4.3] | [+1.1; +4.1] | 0.00516 | 0.72 | – | > 8192 | Hơn |
| `rpdi_legacy_W16_l1.5@4096` | `standard@4096` | 1219 | 80.4 | 78.8 | +1.6 | [-0.2; +3.3] | [+0.1; +3.0] | 0.101 | 0.63 | – | > 8192 | Không kém hơn quá δ |
| `rpdi_legacy_W16_l1.5@8192` | `standard@8192` | 1219 | 80.4 | 78.7 | +1.7 | [+0.0; +3.5] | [+0.2; +3.2] | 0.0686 | 0.54 | – | > 8192 | Không kém hơn quá δ |
| `hardtrunc_N100@768` | `rpdi_legacy_W16_l1.5@768` | 1219 | 72.6 | 74.4 | -1.8 | [-4.1; +0.4] | [-3.7; +0.1] | 0.133 | 0.99 | 90% | 1536 | Chưa kết luận |
| `hardtrunc_N100@1024` | `rpdi_legacy_W16_l1.5@1024` | 1219 | 77.5 | 79.1 | -1.6 | [-3.6; +0.5] | [-3.3; +0.2] | 0.153 | 0.98 | 89% | 2048 | Chưa kết luận |
| `hardtrunc_N100@2048` | `rpdi_legacy_W16_l1.5@2048` | 1219 | 78.5 | 80.3 | -1.8 | [-3.7; +0.1] | [-3.4; -0.2] | 0.0798 | 0.96 | 31% | 4096 | Chưa kết luận |
| `hardtrunc_N100@4096` | `rpdi_legacy_W16_l1.5@4096` | 1219 | 78.4 | 80.4 | -2.0 | [-3.9; -0.1] | [-3.6; -0.3] | 0.0549 | 0.92 | -26% | 4096 | Kém hơn (chưa chứng minh trong δ) |
| `hardtrunc_N100@8192` | `rpdi_legacy_W16_l1.5@8192` | 1219 | 78.5 | 80.4 | -1.9 | [-3.8; +0.0] | [-3.5; -0.3] | 0.0673 | 0.86 | -10% | 4096 | Chưa kết luận |

- `rpdi_legacy_W16_l1.5@768` so với `standard@768`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 271 câu; ngược lại: 46 câu.
- `rpdi_legacy_W16_l1.5@1024` so với `standard@1024`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 207 câu; ngược lại: 35 câu.
- `rpdi_legacy_W16_l1.5@2048` so với `standard@2048`: **Hơn (cận dưới KTC 95% > 0)**. Target đúng mà reference sai: 78 câu; ngược lại: 46 câu.
- `rpdi_legacy_W16_l1.5@4096` so với `standard@4096`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 70 câu; ngược lại: 51 câu.
- `rpdi_legacy_W16_l1.5@8192` so với `standard@8192`: **Không kém hơn quá δ (cận dưới KTC 95% > −δ) nhưng chưa đủ để kết luận tương đương**. Target đúng mà reference sai: 71 câu; ngược lại: 50 câu.
- `hardtrunc_N100@768` so với `rpdi_legacy_W16_l1.5@768`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 87 câu; ngược lại: 109 câu.
- `hardtrunc_N100@1024` so với `rpdi_legacy_W16_l1.5@1024`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 70 câu; ngược lại: 89 câu.
- `hardtrunc_N100@2048` so với `rpdi_legacy_W16_l1.5@2048`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 61 câu; ngược lại: 83 câu.
- `hardtrunc_N100@4096` so với `rpdi_legacy_W16_l1.5@4096`: **Kém hơn, chưa chứng minh được nằm trong biên δ (cận dưới KTC 95% ≤ −δ)**. Target đúng mà reference sai: 60 câu; ngược lại: 84 câu.
- `hardtrunc_N100@8192` so với `rpdi_legacy_W16_l1.5@8192`: **Chưa kết luận được (khoảng tin cậy quá rộng so với δ)**. Target đúng mà reference sai: 61 câu; ngược lại: 84 câu.

- *Phục hồi* = (Acc T − Acc baseline ở ngân sách của T) / (Acc R − Acc baseline ở ngân sách của T).
- *Cần ngân sách* = ngân sách nhỏ nhất để `standard` đạt accuracy bằng target trên cùng tập câu.

