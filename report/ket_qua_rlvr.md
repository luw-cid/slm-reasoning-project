# Kết quả phương pháp 2 (RLVR) trên GSM8K, 24/12/2026

## 1. Thiết lập

- **Mô hình:** DeepSeek-R1-Distill-Qwen-1.5B và chính nó sau khi huấn luyện GRPO + LoRA 400 bước (400 câu tập huấn luyện GSM8K, tối đa 768 token, khoảng 6 giờ trên T4). Một lần huấn luyện, một hạt giống.
- **Đánh giá:** vLLM 0.6.3, fp16, Tesla T4, cùng cấu hình với lần chạy mô hình gốc; LoRA nạp riêng, không gộp vào trọng số. 1.219 câu (1.319 câu trừ 100 câu dùng chọn W và λ). W = 16, λ = 1,5, N = 100 giữ nguyên.
- **Bốn kịch bản:** KB1 mô hình gốc; KB2 gốc + RPDI-EE; KB3 RLVR; KB4 RLVR + RPDI-EE.
- **Ba phép so sánh định trước ở 768 token:** KB3 với KB1, KB3 với KB2, KB4 với KB3. Các ngân sách khác chỉ để khảo sát, không hiệu chỉnh đa so sánh.
- Thiết kế ban đầu là 200 câu (id 100–299), sau mở rộng lên 1.219 câu.

## 2. Kết quả ở 768 token

| Kịch bản | Tham lam: chính xác | Tham lam: token suy nghĩ | Tham lam: tổng token | Tham lam: cạn ngân sách | Lấy mẫu: chính xác | Lấy mẫu: token suy nghĩ | Lấy mẫu: tổng token | Lấy mẫu: cạn ngân sách |
|---|---|---|---|---|---|---|---|---|
| KB1: mô hình gốc | 55,9 | 420 | 580 | 41,8 | 53,7 | 440 | 595 | 45,2 |
| KB2: gốc + RPDI-EE | 74,4 | 134 | 526 | 19,4 | 71,0 | 135 | 537 | 20,5 |
| KB3: RLVR | 75,9 | 170 | 451 | 4,3 | 75,6 | 175 | 457 | 5,2 |
| KB4: RLVR + RPDI-EE | 76,1 | 143 | 449 | 5,2 | 75,1 | 143 | 455 | 5,9 |
| Gốc + cắt cứng | 72,6 | 99 | 519 | 19,0 | 70,7 | 99 | 533 | 18,9 |
| RLVR + cắt cứng | 73,4 | 98 | 444 | 6,8 | 74,1 | 98 | 464 | 8,2 |

| Giải mã | So sánh | Δ (điểm) [KTC 95%] | Câu lệch | p | p (Holm) | Tỷ số token |
|---|---|---|---|---|---|---|
| Tham lam | KB3 so với KB1 | +19,9 [17,1; 22,7] | 295 / 52 | 2,3×10^−42 | 7,0×10^−42 | 0,78 |
| Tham lam | KB3 so với KB2 | +1,5 [−0,7; 3,7] | 101 / 83 | 0,210 | 0,420 | 0,86 |
| Tham lam | KB4 so với KB3 | +0,2 [−1,1; 1,6] | 35 / 32 | 0,807 | 0,807 | 1,00 |
| Lấy mẫu | KB3 so với KB1 | +21,9 [19,0; 24,8] | 325 / 58 | 3,7×10^−46 | 1,1×10^−45 | 0,77 |
| Lấy mẫu | KB3 so với KB2 | +4,6 [2,1; 7,1] | 148 / 92 | 3,6×10^−4 | 7,3×10^−4 | 0,85 |
| Lấy mẫu | KB4 so với KB3 | −0,5 [−2,0; 0,9] | 37 / 43 | 0,576 | 0,576 | 1,00 |

Trên 200 câu của thiết kế ban đầu (tham lam): KB3−KB1 +25,0 [18,5; 31,5]; KB3−KB2 +5,0 [0,0; 10,5]; KB4−KB3 −3,5 [−7,5; 0,0].

## 3. Accuracy % (số token trung bình) theo ngân sách

| Giải mã | Kịch bản | 768 | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|---|---|
| Tham lam | KB1: mô hình gốc | 55,9 (580) | 65,0 (670) | 77,7 (844) | 78,8 (1.069) | 78,7 (1.502) |
| Tham lam | KB2: gốc + RPDI-EE | 74,4 (526) | 79,1 (558) | 80,3 (604) | 80,4 (673) | 80,4 (808) |
| Tham lam | KB3: RLVR | 75,9 (451) | 76,9 (458) | 77,5 (467) | 77,6 (476) | 77,6 (493) |
| Tham lam | KB4: RLVR + RPDI-EE | 76,1 (449) | 77,5 (455) | 77,6 (460) | 77,6 (467) | 77,7 (481) |
| Lấy mẫu | KB1: mô hình gốc | 53,7 (595) | 61,5 (697) | 77,8 (908) | 81,6 (1.072) | 82,0 (1.212) |
| Lấy mẫu | KB2: gốc + RPDI-EE | 71,0 (537) | 76,5 (573) | 78,7 (620) | 78,9 (669) | 79,1 (713) |
| Lấy mẫu | KB3: RLVR | 75,6 (457) | 76,6 (466) | 77,6 (481) | 77,8 (499) | 77,9 (509) |
| Lấy mẫu | KB4: RLVR + RPDI-EE | 75,1 (455) | 76,8 (463) | 77,1 (470) | 77,1 (475) | 77,1 (479) |

## 4. Chênh lệch theo ngân sách (điểm, KTC 95%)

| Giải mã | So sánh | 768 | 1.024 | 2.048 | 4.096 | 8.192 |
|---|---|---|---|---|---|---|
| Tham lam | KB3 so với KB1 | +19,9 [17,1; 22,7] | +12,0 [9,4; 14,5] | −0,2 [−2,3; 1,9] | −1,2 [−3,3; 0,7] | −1,1 [−3,1; 1,0] |
| Tham lam | KB3 so với KB2 | +1,5 [−0,7; 3,7] | −2,1 [−4,2; −0,2] | −2,8 [−4,8; −0,9] | −2,8 [−4,8; −0,8] | −2,8 [−4,8; −0,8] |
| Tham lam | KB4 so với KB3 | +0,2 [−1,1; 1,6] | +0,6 [−0,7; 1,8] | +0,1 [−1,1; 1,2] | 0,0 [−1,1; 1,1] | +0,1 [−1,1; 1,2] |
| Tham lam | RLVR: RPDI-EE so với cắt cứng | +2,7 [0,8; 4,7] | +2,2 [0,4; 4,0] | +2,0 [0,2; 3,8] | +2,0 [0,2; 3,8] | +2,1 [0,2; 3,9] |
| Tham lam | RLVR: cắt cứng so với sinh tự do | −2,5 [−4,4; −0,5] | −1,6 [−3,5; 0,2] | −1,9 [−3,8; −0,1] | −2,0 [−3,9; −0,2] | −2,0 [−3,9; −0,2] |
| Lấy mẫu | KB3 so với KB1 | +21,9 [19,0; 24,8] | +15,1 [12,3; 17,8] | −0,2 [−2,5; 2,1] | −3,9 [−6,0; −1,8] | −4,2 [−6,2; −2,1] |
| Lấy mẫu | KB3 so với KB2 | +4,6 [2,1; 7,1] | +0,1 [−2,2; 2,4] | −1,1 [−3,2; 1,1] | −1,1 [−3,3; 1,1] | −1,2 [−3,4; 1,0] |
| Lấy mẫu | KB4 so với KB3 | −0,5 [−2,0; 0,9] | +0,2 [−1,2; 1,5] | −0,5 [−1,8; 0,7] | −0,7 [−2,0; 0,6] | −0,7 [−2,1; 0,5] |
| Lấy mẫu | RLVR: RPDI-EE so với cắt cứng | +1,1 [−0,9; 3,0] | +0,9 [−1,0; 2,7] | +0,8 [−1,0; 2,6] | +0,8 [−1,0; 2,6] | +0,7 [−1,1; 2,5] |
| Lấy mẫu | RLVR: cắt cứng so với sinh tự do | −1,6 [−3,6; 0,5] | −0,7 [−2,7; 1,1] | −1,3 [−3,2; 0,6] | −1,5 [−3,4; 0,4] | −1,5 [−3,4; 0,4] |

## 5. Kết luận

1. **Ở 768 token, RLVR tăng 19,9 điểm** so với mô hình gốc (lấy mẫu: 21,9). Tỷ lệ câu cạn ngân sách giảm từ 41,8% xuống 4,3%.
2. **So với RPDI-EE:** hơn 4,6 điểm khi lấy mẫu; khi tham lam chênh 1,5 điểm, KTC chứa 0 nên chưa kết luận hơn.
3. **Sau RLVR, thêm RPDI-EE không giúp thêm:** +0,2 và −0,5 điểm, tương đương trong biên 3 điểm. RPDI-EE chỉ còn dừng ở 25% số câu (mô hình gốc 60%). Hai phương pháp thay thế cho nhau.
4. **Khi ngân sách rộng, RLVR mất lợi thế:** gần như không tăng sau 1.024 token. Khi lấy mẫu, thấp hơn mô hình gốc 3,9 điểm ở 4.096 và 4,2 điểm ở 8.192 token, nhưng chỉ dùng khoảng 500 token mỗi câu.

## 6. Hạn chế

- Một lần huấn luyện, một hạt giống; chưa thử MATH500 và mô hình 7B.
- Khi huấn luyện, câu lệnh không có token mở đầu chuỗi (transformers 5.20.2); khi đánh giá thì có (transformers 4.46.3), giống mọi lần chạy vLLM khác.
- Không dùng `eval_run1_checkpoint-400` (200 câu): lần đó gộp LoRA vào trọng số 16 bit nên mất một phần thay đổi đã học và lẫn hai kiểu số.

## 7. File kết quả

`results/gsm8k_rlvr_greedy`, `results/gsm8k_rlvr_sampling_s0` (đối chiếu với `gsm8k_full_greedy`, `gsm8k_full_sampling_s0`); nhật ký huấn luyện ở `results/grpo_run1`. Chạy lại bằng `rlvr_vllm_colab.ipynb`.
