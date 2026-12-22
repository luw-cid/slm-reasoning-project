### D.4. Chương 4: Phương pháp và hiện thực (21 trang)

| Mục | Nội dung | Trang |
|---|---|---|
| 4.1 | Kiến trúc tổng thể, hai pipeline (Transformers và vLLM) | 2 |
| 4.2 | RPDI-EE: định nghĩa, thuật toán, độ phức tạp, ví dụ | 5 |
| 4.3 | Điều chỉnh cho ngân sách hẹp | 2 |
| 4.4 | Các phương pháp đối chứng | 2 |
| 4.5 | Hiện thực bộ giám sát và kiểm thử | 3 |
| 4.6 | Suy ra mọi ngân sách từ một lần sinh | 2 |
| 4.7 | RLVR: dữ liệu, phần thưởng, cấu hình GRPO + LoRA, probe | 4 |
| 4.8 | Khung kết hợp 4 kịch bản | 1 |

#### 4.2. RPDI-EE

```latex
\mathrm{GTF}_i=\frac1i\sum_{j=1}^{i}H_j,\qquad \mathrm{LTF}_i=\frac1W\sum_{j=i-W+1}^{i}H_j,\qquad \mathrm{RPDI}_i=\frac{\mathrm{LTF}_i}{\mathrm{GTF}_i}
\text{Dừng tại bước đầu tiên thỏa: } i\ge W,\ t_i\in\mathcal{B},\ \mathrm{RPDI}_i>\lambda
```

Hai nhận xét nên đưa vào vì chúng giải thích kết quả:

1. Khi i = W thì LTF = GTF nên RPDI = 1. Khi W gần bằng độ dài chuỗi, hai trung bình gần như trùng nhau và RPDI nằm sát 1. Vì vậy cửa sổ 512 không thể kích hoạt trên chuỗi có trung vị 294 token.
2. Vì H_j ≥ 0 nên tổng cục bộ không vượt tổng toàn cục, suy ra RPDI_i ≤ i/W. Muốn RPDI > 2 với W = 512 thì chuỗi phải dài hơn 1.024 token. Riêng điều này đã cho thấy cấu hình gốc không thể dừng trong ngân sách 768 hay 1.024 token.

Chi phí thêm: hai phép cộng dồn mỗi token (O(1)), không thêm lượt forward. Entropy lấy từ logits đã có sẵn.

```text
Thuật toán RPDI-EE (bản dùng trong đồ án)
Đầu vào: W, λ, tập biên B
S_global ← 0; S_local ← 0; đang_giám_sát ← đúng
Với mỗi bước sinh i = 1, 2, ... trong khối suy nghĩ:
    nếu token vừa sinh là </think>: đang_giám_sát ← sai; dừng vòng lặp
    H_i ← entropy của phân phối token kế tiếp
    S_global += H_i;  S_local += H_i;  nếu i > W: S_local −= H_{i−W}
    nếu i ≥ W và token liền trước ∈ B:
        nếu (S_local / W) / (S_global / i) > λ:
            ép sinh chuỗi "</think>\n"; đang_giám_sát ← sai; dừng vòng lặp
Mô hình tự sinh lời giải với ngân sách còn lại
```

{{hinh:h02_luu_do_rpdi_ee|Lưu đồ bộ giám sát RPDI-EE}}

{{hinh:h04_vi_du_vet_entropy|Vết entropy và RPDI (W=16) của câu id 6 thuộc tập dev, lần chạy Standard bị cạn ngân sách. Đường cam là điểm mà quy tắc dừng thỏa lần đầu (tính lại từ vết, không phải lần chạy thật)}}

#### 4.3. Ba điểm khác so với bài gốc

| Thành phần | Bài gốc | Đồ án | Lý do |
|---|---|---|---|
| Cửa sổ, ngưỡng | W = 512, λ = 2,0 | W = 16, λ = 1,5 | Phải dừng đủ sớm để còn chỗ cho lời giải |
| Tập biên B | "Theo DEER"; có hai cách hiểu: token "Wait" hoặc token chứa xuống dòng | Dấu câu `. ; ? ! ,` và xuống dòng | Cho phép dừng ở cuối mỗi mệnh đề |
| Chuỗi chèn | `</think>` | `</think>` kèm xuống dòng | Tách rõ pha trả lời |

Lịch sử phát triển có thể viết thành nửa trang: bản đầu dùng W = 8, λ = 1,2 kèm rào `min_steps = 64`, khiến 17 lượt dừng dồn vào bước 64 đến 70 ("kẹt đập nhân tạo"). Rào này không có trong bài gốc và đã bị bỏ. *Không* chép lại câu "W = 8 quá hẹp" trong bản nháp cũ: lưới chạy thật sau này cho W = 8 đạt 73 đến 78% ở 768 token, ngang W = 16.

#### 4.4. Các phương pháp đối chứng

| Phương pháp | Cách dừng | Trả lời câu hỏi |
|---|---|---|
| Standard | Không can thiệp | Mốc cơ sở |
| Cắt cứng N | Ép `</think>` sau đúng N token suy nghĩ | Dừng mù có đủ không? |
| Dừng ngẫu nhiên | Bốc bước dừng từ phân phối thật của RPDI-EE, dừng ở biên kế tiếp | *Vị trí* dừng có quan trọng không? |
| Dừng ngẫu nhiên khớp tỷ lệ | Như trên, nhưng chỉ ở những câu RPDI-EE đã dừng | Tách *vị trí dừng* khỏi *quyết định có dừng hay không* |

N = 100 là trung vị bước dừng của RPDI-EE; N = 130 là số token suy nghĩ trung bình. Cả hai lấy từ chính RPDI-EE, điều này *có lợi* cho đối chứng và cần nêu rõ.

#### 4.5. Hiện thực và kiểm thử

| Thành phần | File | Ghi chú |
|---|---|---|
| Bộ giám sát trên Transformers | `method_c_rpdi_ee/logits_processor.py` | `LogitsProcessor`, chạy trong một lệnh `generate()`, giữ KV-cache |
| Lõi quyết định thuần Python | `method_c_rpdi_ee/vllm_engine/rpdi_core.py` | Không cần torch nên test được trên CPU; hai chế độ `paper` và `legacy` |
| Chạy trên vLLM | `vllm_engine/run_vllm.py` | Logits processor theo từng request |
| Suy ra ngân sách | `vllm_engine/budgets.py` | Cắt chuỗi token rồi chấm lại |
| Phân tích | `analyze_budgets.py`, `analyze_seeds.py`, `deep_dive.py`, `strict_scoring.py` | Bootstrap, McNemar, TOST |
| Đối chứng trên Transformers | `method_c_rpdi_ee/run_controls.py` | Có `--adapter_dir` để chạy mô hình GRPO |
| Chấm đáp án | `common/metrics.py`, `common/math_grader.py` | GSM8K so số; MATH500 so biểu thức LaTeX đã chuẩn hóa |
| Kiểm thử | `tests/` | 60 test |

**Một lỗi đáng kể lại** (cho thấy quy trình kiểm chứng): bản đầu vẫn giám sát sau khi mô hình tự đóng `</think>`, nên có thể chèn `</think>` vào giữa lời giải. Lỗi ảnh hưởng 61/705 lượt, trong đó 54 câu held-out. Bỏ các câu này, kết quả là 49,2% so với 70,6% (n = 551, +21,4 điểm), kết luận không đổi. Mọi thí nghiệm sau dùng bản đã sửa.

#### 4.6. Suy ra mọi ngân sách từ một lần sinh

Quyết định dừng tại bước i chỉ phụ thuộc các token trước i. Vì thế output dưới ngân sách b chính là b token đầu của lần sinh 16.384 token. Mỗi cặp (câu, phương pháp) chỉ sinh một lần, rồi cắt và chấm lại ở 9 mức ngân sách. Với greedy đây là đẳng thức chính xác về mặt thuật toán; với sampling, nó đúng với cùng một chuỗi mẫu đã rút. Các mức ngân sách của cùng một phương pháp vì vậy *không độc lập* với nhau.

#### 4.7. RLVR bằng GRPO + LoRA

> Phần này mô tả thiết kế và cấu hình của **một lần huấn luyện thử** (run1), không có trong bài báo.

{{hinh:h03_vong_lap_grpo|Vòng lặp huấn luyện GRPO + LoRA}}

| Tham số | Giá trị ở run1 | Ghi chú |
|---|---|---|
| Dữ liệu | 400 câu GSM8K train, đã loại câu trùng với test và 200 câu validation | `prepare_train_data.py` |
| Số lời giải mỗi câu G | 4 | |
| Batch, tích lũy gradient | 1 × 4 | Mỗi bước cập nhật ứng với 1 câu hỏi, 4 lời giải |
| Learning rate | 1×10^−5, warmup 10% | Mặc định của script là 5×10^−6, run1 dùng giá trị khác |
| Độ dài lời giải tối đa | 768 token | Mặc định của script là 512, run1 dùng 768 |
| LoRA | r = 16, α = 32, dropout 0,05; q, k, v, o, gate, up, down proj | |
| Kế hoạch, thực tế | 400 bước; checkpoint cuối 300, nhật ký đến 310 | |
| Thời gian | Khoảng 53 giây mỗi bước trên T4 (trung bình `step_time`) | |
| Phần mềm | TRL 1.16.0, Transformers 5.20.2, PyTorch 2.11.0+cu130, PEFT 0.21.2, Datasets 4.8.5 | fp16 |

| Phần thưởng | Điều kiện | Điểm |
|---|---|---|
| Đúng | Có `</think>` và đáp số sau đó khớp | +2,0 |
| Định dạng | Có `</think>`, không lặp thẻ mở, phần trả lời không rỗng | +1,0 |
| Định dạng, cộng thêm | Có `\boxed{}` hoặc `####` | +0,25 |
| Thẻ mở bị lặp | Có `</think>` nhưng dính thêm `<think>` | +0,2 |
| Bị cắt trước khi đóng `</think>` | | 0 |

**Quyết định thiết kế cần giải thích:** lời giải bị cắt nhận 0 điểm. Nếu không, bộ trích đáp án có thể lấy con số cuối trong phần nháp và thưởng cho chuỗi suy nghĩ vượt ngân sách. Hệ quả: dù không có phần thưởng độ dài tường minh, ngân sách 768 token vẫn **ngầm thưởng cho suy nghĩ ngắn**. Phải nêu điều này khi diễn giải kết quả rút ngắn.

**Bài học từ lần chạy thử:** với 512 token, khoảng 95% lời giải bị cắt, phần thưởng gần như toàn 0 và không có gradient. Vì vậy ngân sách huấn luyện được nâng lên 768, bằng ngân sách đánh giá.

**Probe RPDI:** cứ 50 bước, sinh greedy trên 8 câu validation cố định và ghi entropy, để theo dõi tín hiệu mà RPDI-EE dựa vào thay đổi thế nào.

### D.5. Chương 5: Thiết lập thực nghiệm (10 trang)

| Tập | Nguồn | Id | Số câu | Dùng để |
|---|---|---|---|---|
| Dev | GSM8K test | 0–99 | 100 | Chọn W, λ |
| Held-out chính | GSM8K test | 100–704 | 605 | Kết quả 768 token (Transformers) |
| Đối chứng | GSM8K test | 100–299 | 200 | Cắt cứng, ngẫu nhiên (Transformers); đánh giá GRPO |
| Quét ngân sách | GSM8K test | 100–599 | 500 | vLLM, greedy và sampling |
| Validation RLVR | GSM8K train | 200 câu, seed 2026 | 200 | Probe trong lúc huấn luyện |
| Huấn luyện RLVR | GSM8K train | | 400 | GRPO |
| MATH500 | MATH test | 0–499 | 500 | Bài khó hơn, không chỉnh lại tham số |

GSM8K test có 1.319 câu; đồ án mới dùng 705 câu đầu. Các tập held-out ở trên **lồng nhau**, nên không được coi 200, 500 và 605 câu là ba lần kiểm chứng độc lập.

**Prompt** (dùng chung mọi thí nghiệm, không dùng chat template):

```text
User: {câu hỏi}
Assistant: <think>
```

**Chấm điểm GSM8K:** lấy phần văn bản sau `</think>` (nếu không có thẻ đóng thì lấy toàn bộ output); ưu tiên `\boxed{}` cuối cùng, rồi `####`, rồi mẫu câu kết luận, cuối cùng là số cuối cùng; bỏ dấu phân cách hàng nghìn rồi so số. **MATH500:** nội dung `\boxed{}` cuối cùng, chuẩn hóa LaTeX theo cách của bộ MATH.

**Hai pipeline:**

| | Transformers | vLLM |
|---|---|---|
| Dùng cho | 605 câu, 200 câu đối chứng, đánh giá GRPO | Quét ngân sách, lưới online, sampling, MATH500 |
| Độ chính xác số | bf16 (riêng đánh giá GRPO là fp16) | fp16 |
| Cách chạy | Từng câu một | Tối đa 128 chuỗi đồng thời |
| Standard ở 768 token trên cùng 200 câu | 52,5% | 55,0% |

Chỉ so các phương pháp **trong cùng một pipeline**. Lần chạy 705 câu tốn 11,66 giờ GPU.

{{bang:lan_chay}}

**Nhiễu giữa các lần chạy.** Chạy lại toàn bộ Standard và RPDI-EE trên vLLM cho ra y hệt 79 đến 88% output, accuracy lệch tối đa 0,6 điểm. Cấu hình gốc không bao giờ dừng nhưng vẫn lệch Standard tới 2 điểm do số học fp16 theo lô. Vì vậy chênh lệch 1 đến 2 điểm nằm trong mức nhiễu.

### D.6. Chương 6: Kết quả RPDI-EE (26 trang)

| Mục | Bảng, hình | Trang |
|---|---|---|
| 6.1 Chọn tham số | luoi_offline, luoi_online, h05 | 3 |
| 6.2 Kết quả chính ở 768 token | heldout, heldout_nhom, heldout_matran, h06 | 4 |
| 6.3 Đối chứng ở 768 token | doi_chung_200 | 2 |
| 6.4 Quét ngân sách | ngan_sach_acc, _token, _can, so_sanh_500, h07, h08 | 5 |
| 6.5 Vì sao cấu hình gốc không kích hoạt | max_rpdi | 2 |
| 6.6 Hành vi dừng, phân tích lỗi, vòng lặp | buoc_dung, vong_lap, h09, ví dụ định tính | 4 |
| 6.7 Giải mã có lấy mẫu | sampling_acc, sampling_so_sanh, h10 | 2 |
| 6.8 MATH500 | math_*, h11, h12 | 4 |

#### 6.1. Chọn tham số

{{bang:luoi_offline}}

{{bang:luoi_offline_moc}}

{{bang:luoi_online}}

{{hinh:h05_luoi_W_lambda|Accuracy (%) của lưới W × λ chạy thật trên 100 câu dev. Ô in đậm là cấu hình đã chọn}}

Cách đọc:

- Ở lưới mô phỏng, accuracy giảm khi W hoặc λ tăng, và ô tốt nhất nằm ở góc lưới. Lưới chạy thật mở rộng cho thấy đó là vùng bằng phẳng: 15/16 ô đạt 71 đến 79% ở 768 token, chỉ W = 32, λ = 2,0 kém hơn (64%).
- Chạy thật lại ô W = 16, λ = 1,5 trên Transformers cho 73%, thấp hơn 78% của mô phỏng, chủ yếu vì bản phát lại mã hóa lại phần tiền tố. Do đó lưới mô phỏng *chỉ dùng để chọn tham số*.
- Cắt cứng N = 128 đã đạt 75% ngay trên tập dev, báo trước kết quả đối chứng.
- Với 100 câu, sai số khoảng ±9 điểm; không kết luận ô nào "tốt nhất".

#### 6.2. Kết quả chính ở 768 token

{{bang:heldout}}

{{bang:heldout_nhom}}

{{bang:heldout_matran}}

{{hinh:h06_heldout_605_theo_nhom|Accuracy trên 605 câu held-out, tách theo trạng thái của Standard. Thanh sai số: KTC Wilson 95%}}

Phép so chính: +19,3 điểm, KTC 95% [+15,5; +23,2], McNemar p = 2,4×10^−21. RPDI-EE dừng trong pha suy nghĩ ở 70,9% số câu. Toàn bộ mức tăng nằm ở 288 câu mà Standard cạn ngân sách.

*Cẩn thận:* việc tách nhóm dựa trên kết quả của Standard, nên có một phần hiệu ứng hồi quy về trung bình. Diễn đạt là "mức tăng tập trung ở nhóm cạn ngân sách", không viết thành quan hệ nhân quả cho từng câu.

#### 6.3. Đối chứng ở 768 token

{{bang:doi_chung_200}}

Cả ba cách dừng đều vượt Standard 16 đến 19,5 điểm. Cắt cứng và RPDI-EE hòa nhau. Với 200 câu, chưa loại trừ được lợi thế khoảng 5 điểm của tín hiệu entropy, nên cần thí nghiệm 500 câu ở mục sau. Điểm phụ đáng nêu: trong nhóm Standard tự kết thúc và đúng, RPDI-EE không làm hỏng câu nào, cắt cứng hỏng 4, ngẫu nhiên hỏng 5.

#### 6.4. Quét ngân sách từ 512 đến 16.384 token

{{bang:ngan_sach_acc}}

{{bang:ngan_sach_token}}

{{bang:ngan_sach_can}}

{{hinh:h07_accuracy_theo_ngan_sach|Accuracy theo ngân sách (trái) và theo số token sinh trung bình (phải), 500 câu GSM8K, greedy. Đường chấm: Standard ở 16.384 token}}

{{bang:so_sanh_500}}

{{hinh:h08_phan_bo_token_hai_pha|Số token trung bình của pha suy nghĩ và pha trả lời}}

Cách đọc:

- **Cùng ngân sách:** +21,0 điểm ở 768 token, +16,0 ở 1.024. Lợi thế thu hẹp khi ngân sách tăng vì Standard ít cạn hơn.
- **So với 16.384 token:** RPDI-EE ở 1.024 token đạt 80,0% so với 79,2%, KTC 95% [−2,2; +3,8], đủ kết luận *không kém hơn* với δ = 3, dùng 23% số token. Đây là kết quả *khám phá* vì mức 1.024 được chọn sau khi xem lần chạy thử 200 câu.
- **So với đối chứng:** RPDI-EE đứng trước mọi đối chứng ở 768 và 1.024 token từ 0,6 đến 3,8 điểm, nhưng không phép so nào còn ý nghĩa sau Holm (p nhỏ nhất 0,30). Riêng phép so với N = 130 ở 768 token có p thô 0,037, không được trích riêng con số này.
- Hai cấu hình gốc trùng với Standard vì không dừng lần nào. Ba dòng đó là *một* thuật toán, không phải ba bằng chứng.

**Độ nhạy với cách chấm** (nguồn `results/gsm8k_500/strict_scoring.md`; RPDI-EE@1.024 so với Standard@16.384):

| Cách chấm | RPDI-EE | Standard | Δ | KTC 95% |
|---|---|---|---|---|
| Mặc định | 80,0 | 79,2 | +0,8 | [−2,2; +3,8] |
| Chỉ tính khi khối suy nghĩ đã đóng | 80,0 | 76,0 | +4,0 | [+0,8; +7,2] |
| Chỉ tính khi cả output kết thúc trong ngân sách | 77,0 | 76,0 | +1,0 | [−2,4; +4,2] |

#### 6.5. Vì sao cấu hình gốc không kích hoạt

{{bang:max_rpdi}}

Lý do: chuỗi suy nghĩ của Standard có trung vị 294 token (tứ phân vị 147 và 860), chưa tới một nửa đạt 512 token. Ngay cả khi bỏ điều kiện biên, RPDI lớn nhất với W = 512 chỉ là 1,58. Kết quả này **không** chứng minh phương pháp gốc thất bại nói chung; nó cho thấy W và λ phải chọn theo độ dài chuỗi của bài toán.

#### 6.6. Hành vi dừng, phân tích lỗi và vòng lặp

{{bang:buoc_dung}}

{{hinh:h09_phan_bo_buoc_dung|Phân bố bước dừng của RPDI-EE trên GSM8K và MATH500 (greedy)}}

**Các câu RPDI-EE sai trong khi Standard ở 16.384 token đúng** (nguồn: bài báo, Bảng 7; trong ngoặc là số câu thành đúng khi RPDI-EE có đủ 16.384 token):

| Loại | Ngân sách 768 | Ngân sách 1.024 |
|---|---|---|
| Đã dừng, lời giải bị ngân sách cắt | 32 (22) | 11 (7) |
| Đã dừng, viết xong lời giải nhưng sai | 12 (0) | 17 (0) |
| Không dừng, bị ngân sách cắt | 2 (2) | 0 |
| Tổng số câu mất | 46 | 28 |
| Chiều ngược lại: RPDI-EE đúng, Standard sai | 28 | 32 |

Ở 768 token, lỗi chủ yếu là lời giải bị cắt *sau khi* đã dừng: pha trả lời có trung vị khoảng 500 token vì mô hình tiếp tục suy luận ngay trong lời giải. Đây là cơ sở cho hướng phát triển "giới hạn pha trả lời".

{{bang:vong_lap}}

Đọc bảng vòng lặp: khi greedy trên GSM8K, 10,6% số câu chiếm 73% tổng token của Standard. Phần lớn token tiết kiệm được ở ngân sách dài đến từ việc phá vòng lặp, và cắt cứng phá vòng lặp tốt ngang RPDI-EE (32 so với 33 câu đúng trên 53). Ví dụ output thật cho mục này nằm trong `vi_du_dinh_tinh.md`.

#### 6.7. Giải mã có lấy mẫu trên GSM8K

{{bang:sampling_acc}}

{{bang:sampling_so_sanh}}

{{hinh:h10_gsm8k_sampling_3_seed|GSM8K có lấy mẫu, trung bình 3 seed. Vùng mờ: ± một độ lệch chuẩn giữa các seed}}

- Lợi ích ở ngân sách hẹp giữ nguyên: +20,1 điểm ở 768 và +17,0 ở 1.024, cả ba seed cùng chiều.
- Cắt cứng N = 100 *tương đương* RPDI-EE trong ±3 điểm (KTC 90% nằm trọn trong biên).
- Kết luận "không kém hơn 16.384 token" **không còn đúng**: −4,7 điểm [−6,5; −2,9]. Lý do hợp lý: sampling gần như xóa vòng lặp nên Standard ở ngân sách dài mạnh lên (79,2 → 83,1).

#### 6.8. MATH500

{{bang:math_greedy}}

{{bang:math_sampling}}

{{hinh:h11_math500_theo_ngan_sach|MATH500: accuracy theo ngân sách với hai cách giải mã}}

{{bang:math_so_sanh_greedy}}

{{bang:math_so_sanh_sampling}}

{{bang:math_entropy_vs_cat}}

{{bang:math_level}}

{{bang:math_subject}}

{{hinh:h12_math500_theo_cap_do|MATH500 theo cấp độ khó, ngân sách 4.096 token}}

{{bang:math_token}}

{{bang:math_token_s}}

Cách đọc:

- Ở 1.024 token, RPDI-EE tăng 31,6 điểm với cả hai cách giải mã. Greedy: ở 4.096 token không kém hơn Standard 16.384 với 32% số token. Sampling: kém 11,2 điểm, nên kết luận này cũng chỉ đúng với greedy.
- RPDI-EE cao hơn cắt cứng ở cả 8 phép so từ 2.048 token trở lên. Sau Holm chỉ còn sampling ở 4.096 token (p = 0,024). Các mức ngân sách dùng chung một lần sinh nên 8 phép so này không độc lập.
- **Điểm yếu phải nêu:** trên MATH500, RPDI-EE dừng ở trung vị 70 token, còn cắt cứng dừng ở 100. Khác biệt vì vậy có thể do *dừng sớm hơn*, chưa chắc do tín hiệu entropy. Muốn tách bạch cần chạy cắt cứng N = 70 và ngẫu nhiên khớp tỷ lệ trên MATH500; hai đối chứng này **chưa có**.
- Các nhóm theo chủ đề chỉ có 38 đến 124 bài, chỉ dùng để mô tả, không kiểm định.
- W và λ giữ nguyên từ GSM8K, không chỉnh lại trên MATH500.

{{hinh:h16_tong_hop_chenh_lech|Tổng hợp các chênh lệch chính. Hình này hợp làm hình kết của Chương 6 hoặc mở đầu Chương 8}}

### D.7. Chương 7: RLVR, thiết kế và chạy thử (8 trang)

> **Phương pháp 2 chưa có thực nghiệm hoàn chỉnh và không có trong bài báo.** Dữ liệu dưới đây đến từ một lần huấn luyện thử (24/10/2026, dừng ở checkpoint-300 trên kế hoạch 400 bước) và một lần đánh giá dở dang. Mục 7.1 và 7.2 được dùng để mô tả lần chạy thử, kèm câu "một lần chạy, một seed, chưa hoàn thành". Các bảng và hình ghi "SƠ BỘ" ở mục 7.3 là **thông tin nội bộ, không đưa vào report** nếu chưa chạy đủ 200 câu.

#### 7.1. Diễn biến huấn luyện (4 trang)

{{bang:grpo_log}}

{{hinh:h13_duong_huan_luyen_grpo|Diễn biến huấn luyện GRPO (run1)}}

Tỷ lệ lời giải bị cắt giảm từ 56% ở 50 bước đầu xuống khoảng 4,5% ở bước 255 đến 300; độ dài trung bình từ 619 xuống 429 token; phần thưởng đúng tăng từ 0,84 lên 1,65 (tương ứng 42% và 83% lời giải huấn luyện đúng). Phần lớn thay đổi xảy ra trong khoảng 100 đến 150 bước đầu.

Lưu ý kỹ thuật: mỗi bản ghi chỉ là trung bình của 20 lời giải từ 5 câu hỏi nên rất nhiễu; và `train_log.jsonl` có 2 dòng cuối (bước 5 và 10) thuộc một lần khởi động lại, đã được loại. Accuracy trong nhật ký đo trên câu huấn luyện với sampling, *không so* được với accuracy đánh giá.

#### 7.2. Tín hiệu RPDI thay đổi thế nào khi huấn luyện (2 trang)

{{bang:grpo_probe}}

{{hinh:h14_probe_rpdi_khi_huan_luyen|Probe trên 8 câu validation trong lúc huấn luyện}}

Entropy pha suy nghĩ giảm từ 0,42 xuống 0,28 và RPDI lớn nhất trung bình từ 2,28 xuống 1,36, tức xuống dưới ngưỡng λ = 1,5. Hệ quả dự đoán: sau GRPO, RPDI-EE sẽ ít kích hoạt hơn. Kết quả sơ bộ ở mục sau khớp với dự đoán này. Probe chỉ có 8 câu nên accuracy của nó không có ý nghĩa thống kê.

#### 7.3. Đánh giá 4 kịch bản (2 trang)

Trong report chỉ viết *thiết kế* đánh giá (hình h01, 4 kịch bản, cùng tập câu, cùng kiểm định cặp) và nói rõ chưa thực hiện đầy đủ. Số liệu dở dang bên dưới chỉ để nhóm quyết định có nên chạy tiếp hay không.

{{bang:rlvr_45}}

{{hinh:h15_so_bo_grpo_45_cau|SƠ BỘ: mô hình gốc và mô hình sau GRPO trên 45 câu có đủ ba phương pháp}}

{{bang:rlvr_129}}

{{bang:rlvr_so_sanh}}

Hướng kết quả tạm thời, cần xác nhận bằng đủ 200 câu:

- GRPO + Standard đạt mức tương tự mô hình gốc + RPDI-EE. Hai cách có vẻ *thay thế* nhau hơn là cộng dồn.
- Trên mô hình GRPO, thêm RPDI-EE không đổi kết quả đúng/sai của câu nào trong 45 câu, và chỉ dừng ở 22% số câu.
- Cắt cứng N = 130 có thể *gây hại* cho mô hình GRPO: mất 6 câu, không cứu câu nào (p = 0,031, chưa hiệu chỉnh, n = 45). Nếu giữ nguyên ở 200 câu, đây là điểm đáng viết: dừng thích nghi biết "đứng yên" khi không cần, cắt cố định thì không.

**Vấn đề so sánh:** mô hình gốc chạy bf16 còn mô hình GRPO chạy fp16. Cách xử lý ở mục G.3.

**Hai kịch bản viết cho kết luận, tùy số liệu cuối:** (a) nếu RPDI-EE không thêm gì sau GRPO, kết luận là hai phương pháp thay thế nhau, chọn theo điều kiện có huấn luyện được hay không; (b) nếu có thêm lợi ích, phân tích xem lợi ích nằm ở nhóm câu nào, theo đúng cách tách nhóm của mục 6.2.

### D.8. Chương 8: Thảo luận (5 trang)

1. **Bản chất của lợi ích.** Ở ngân sách hẹp, nút thắt là số token còn lại cho lời giải. Bất kỳ cách nào kết thúc suy nghĩ sau khoảng 100 đến 130 token đều lấy lại phần lớn accuracy đã mất.
2. **Khi nào tín hiệu entropy đáng dùng?** GSM8K: không đo được lợi ích so với cắt cố định. MATH500: có dấu hiệu, còn lẫn với vị trí dừng. Ưu điểm thực tế là không phải chọn trước N.
3. **Vai trò của cách giải mã.** Greedy làm mốc 16.384 token yếu đi do vòng lặp. Đây là cảnh báo chung cho các bài đánh giá dừng sớm chỉ bằng greedy.
4. **Can thiệp lúc suy luận và lúc huấn luyện** (so về điều kiện áp dụng, *không* so hiệu quả vì phương pháp 2 chưa được đánh giá)**.**

| Tiêu chí | RPDI-EE | GRPO + LoRA |
|---|---|---|
| Chi phí ban đầu | Quét lưới trên 100 câu | Khoảng 4,6 giờ T4 cho 310 bước (53 giây mỗi bước, chưa kể probe) |
| Dữ liệu cần | Tập dev nhỏ | 400 câu có đáp án |
| Chi phí khi chạy | Tính entropy mỗi token | Không thêm |
| Cần quyền truy cập | Logits từng bước | Trọng số mô hình |
| Đổi ngân sách | Đổi tham số | Có thể phải huấn luyện lại |

5. **Hạn chế** (viết đủ, hội đồng sẽ hỏi): một mô hình; prompt thô không dùng chat template; các tập held-out lồng nhau; mức 1.024 token chọn sau lần chạy thử; MATH500 sampling mới 1 seed và thiếu đối chứng khớp vị trí dừng; hai pipeline lệch nhau; RPDI-EE gốc là bản cài lại theo Algorithm 1; phương pháp 2 mới dừng ở một lần huấn luyện thử, chưa được đánh giá đầy đủ; không đo thời gian thực và bộ nhớ trên thiết bị biên, nên "ngân sách hẹp mô phỏng thiết bị biên" chỉ là động cơ, không phải kết quả.

### D.9. Chương 9: Kết luận và hướng phát triển (3 trang)

Kết luận trả lời lần lượt câu hỏi 1 đến 4 ở B.1; câu 5 (phương pháp 2) ghi là chưa trả lời được. Hướng phát triển, xếp theo mức sẵn sàng:

1. Hoàn tất huấn luyện GRPO và đánh giá 4 kịch bản trên 200 câu, rồi 605 câu.
2. Đối chứng N = 70 và ngẫu nhiên khớp tỷ lệ trên MATH500; thêm seed.
3. Giới hạn hoặc định dạng pha trả lời sau khi dừng (kiểu "Final Answer:" của s1, hoặc ngân sách riêng kiểu Elastic Reasoning).
4. SVAMP (dữ liệu và notebook đã sẵn sàng), mô hình thứ hai (ví dụ Qwen3-1.7B), chat template.
5. Chọn λ có bảo đảm thống kê; đo độ trễ và bộ nhớ thật.

## E. Tài liệu tham khảo

### E.1. Đã dùng trong bài báo của nhóm, thông tin thư mục đã kiểm tra

{{tltk}}

### E.2. Cần thêm cho Chương 2, 3 và 5 (chưa kiểm tra)

Danh sách này ghi theo hiểu biết chung, phải mở trang gốc xác nhận tác giả, năm, nơi công bố trước khi trích.

| Tài liệu | arXiv | Dùng ở |
|---|---|---|
| Vaswani và cộng sự: Attention Is All You Need (2017) | 1706.03762 | 2.1 |
| Wei và cộng sự: Chain-of-Thought Prompting (2022) | 2201.11903 | 2.2 |
| Schulman và cộng sự: Proximal Policy Optimization (2017) | 1707.06347 | 2.6 |
| Shao và cộng sự: DeepSeekMath, nguồn của GRPO (2024) | 2402.03300 | 2.6 |
| Hu và cộng sự: LoRA (2021) | 2106.09685 | 2.7 |
| Lambert và cộng sự: Tülu 3, dùng thuật ngữ RLVR (2024) | 2411.15124 | 2.7 |
| Hendrycks và cộng sự: bộ dữ liệu MATH (2021) | 2103.03874 | 5 |
| Lightman và cộng sự: Let's Verify Step by Step, nguồn của MATH500 (2023) | 2305.20050 | 5 |
| Patel và cộng sự: SVAMP (2021) | 2103.07191 | 5, nếu dùng |
| Tina: GRPO + LoRA trên mô hình 1,5B (2025) | 2504.15777 | 3.5 |
| Wilson (1927), Holm (1979), Efron (1979) | | 2.8 |

Các bài còn lại của Chương 3 có mã arXiv trong `nguon/tong_quan_tai_lieu_nhanh_c.md`.

## F. Phụ lục đề xuất

| Phụ lục | Nội dung | Nguồn |
|---|---|---|
| A | Bảng đầy đủ: token trung bình, tỷ lệ cạn ngân sách, MATH500 theo chủ đề | `so_lieu.xlsx` |
| B | Ví dụ output nguyên văn | `vi_du_dinh_tinh.md` |
| C | Mã giả và trích đoạn `rpdi_core.py`, `reward_funcs.py` | repo |
| D | Hướng dẫn cài đặt và chạy lại | `README.md`, các notebook Colab |
| E | Danh sách lần chạy, phiên bản thư viện | bảng "Danh mục các lần chạy" |
| F | Ảnh chụp demo | `demo/rpdi_demo_offline.html` (mở bằng trình duyệt), `demo_colab.ipynb` |

## G. Lưu ý bắt buộc khi viết

### G.1. Không được viết

| Không viết | Vì sao | Viết thay bằng |
|---|---|---|
| "Lần đầu áp dụng RPDI trên mô hình 1,5B" | Bài gốc đã thử | "Đánh giá ở ngân sách hẹp, có đối chứng" |
| "Hiệu quả gấp 5 lần bài gốc" (+19,3 so với +3,7) | Khác ngân sách, dữ liệu, mốc so sánh | Nêu riêng từng kết quả kèm điều kiện |
| "RPDI-EE tốt hơn cắt cứng" trên GSM8K | Không phép so nào còn ý nghĩa sau Holm | "Ngang nhau trong phạm vi sai số" |
| "Chứng minh tín hiệu entropy vô dụng" | Không có ý nghĩa khác với bằng nhau; MATH500 còn dấu hiệu ngược lại | "Không tìm thấy bằng chứng trên GSM8K" |
| "1.024 token ngang 16.384 token" mà không ghi greedy | Sampling cho kết quả ngược lại | Luôn kèm "với giải mã greedy" |
| "Tín hiệu entropy hiệu quả trên bài khó" | 1/8 phép so còn ý nghĩa, lẫn với vị trí dừng | "Bằng chứng sơ bộ" |
| "GRPO + LoRA trên 1,5B là mới" | Đã có nhiều công trình | "Khảo sát tương tác giữa GRPO và dừng sớm" |
| "RLVR nâng accuracy từ 53% lên 78%", hoặc bất kỳ kết luận nào về hiệu quả của phương pháp 2 | Chưa thực nghiệm đầy đủ: 45 câu, khác độ chính xác số | "Đã thiết kế và huấn luyện thử, chưa đánh giá đầy đủ" |
| "Kết quả phương pháp 2 đã công bố trong bài báo" | Bài báo chỉ có phương pháp 1 | "Bài báo trình bày phương pháp 1" |

### G.2. Tài liệu cũ có chỗ đã lỗi thời

| File | Chỗ cần bỏ hoặc sửa |
|---|---|
| `chuong_4_thuc_nghiem_rpdi_ee.md` | Mục 4.8.4 còn ghi "đang thực hiện"; ước tính phục hồi khoảng 81% dựa trên DEER phải thay bằng số đo thật (D.6.4). Mục 4.8.3 chỉ nêu ngân sách, cần thêm yếu tố độ dài chuỗi. Mục 4.2.2 nói W = 8 quá hẹp, không khớp lưới chạy thật |
| `ablation_summary.md` | Câu "RPDI vượt rõ cắt cứng": các đối chứng sau đó không ủng hộ |
| `kich_ban_thuyet_trinh.md` | Slide 12 ghi bf16 và T4 fp16; thực tế cả hai lần đều bf16 |
| `context.txt`, `README.md` | Tiến độ cũ; `context.txt` ghi huấn luyện 512 token, run1 dùng 768 |
| `tong_quan_tai_lieu_nhanh_c.md` | Mục "Đề tài" trong các gap viết trước khi có đối chứng, sampling và MATH500 |
| `bao_cao_pilot_vllm_200.md` | Kết quả 200 câu đã được thay bằng 500 câu; chỉ dùng kể quá trình |

### G.3. Cách chạy nốt đánh giá GRPO (nếu chọn hướng a ở mục C.1)

Đánh giá hiện có dùng T4 nên script tự chọn fp16, trong khi mốc mô hình gốc là bf16. Cách sạch nhất là chạy lại từ đầu trên GPU hỗ trợ bf16 (L4 hoặc A100) và ghi vào **thư mục mới**, không nối tiếp vào file fp16 cũ. Khi đó so được trực tiếp với `results/rpdi_results/controls_*.jsonl`.

```bash
for m in standard rpdi:16:1.5 hardtrunc:130; do
  python method_c_rpdi_ee/run_controls.py --adapter_dir <đường dẫn checkpoint-300> \
    --torch_dtype bfloat16 --start 100 --end 300 --methods $m \
    --output_file <thư mục mới>/rlvr_${m%%:*}.jsonl
done
```

Notebook `train_grpo_colab.ipynb`, mục 7, có sẵn cell chạy song song ba tiến trình, theo dõi và phân tích (notebook ước tính 2 đến 3 giờ trên Colab); chỉ cần đổi `EVAL_DIR` và thêm `--torch_dtype bfloat16`. Script bỏ qua các câu đã có kết quả nên ngắt giữa chừng vẫn chạy tiếp được. Nếu chỉ có T4, chạy nốt phần còn lại ở fp16 **và** chạy lại mô hình gốc ở fp16 trên cùng 200 câu.

Khi có kết quả: chép ba file vào `results/eval_run1_checkpoint-300/` (sao lưu bản cũ trước), rồi chạy `tools/tao_so_lieu_va_hinh.py` và `tools/tao_tai_lieu.py`. Bảng và hình 7.3 tự cập nhật; phần chữ, các nhãn "SƠ BỘ" và ghi chú fp16 trong script phải sửa tay.

### G.4. Góp ý phản biện bài báo (23/11/2026) và tình trạng

Report nên chủ động trả lời các điểm này vì hội đồng có thể hỏi lại.

| # | Góp ý | Tình trạng | Viết ở đâu |
|---|---|---|---|
| 1 | Chạy cắt cứng, ngẫu nhiên trên vLLM ở 9 ngân sách | Đã xong | 6.4 |
| 2 | Xử lý các câu bị lỗi giám sát trong lần chạy 605 câu | Đã xong bằng cách loại 54 câu và so lại | 4.5 |
| 3 | Đối chứng khớp tỷ lệ dừng, chỉnh lại thông điệp | Đã xong | 6.4 |
| 4 | Báo cáo dao động giữa các lần chạy | Đã xong | 5 |
| 5 | Thêm bộ dữ liệu và sampling | Đã xong (MATH500, 3 seed), **chưa có trong bài báo**, đưa vào report | 6.7, 6.8 |
| 6 | Mở rộng lưới W, λ | Đã xong | 6.1 |
| 7 | Tỷ lệ dừng của hai pipeline trên cùng 500 câu | Đã xong: 71,4% (Transformers), 61,0% (vLLM; 60,8% nếu chỉ tính các lượt dừng trước token 768) | 5 hoặc 6.6 |
| 8 | Bảng độ nhạy với cách chấm chặt | Đã xong | 6.4 |
| 9 | Kiểm tra repo của tác giả gốc | Đã xong | 3 |
| 10–13 | Trích dẫn bản đã xuất bản, công bố mã, chi tiết thống kê, câu chữ | Đã sửa trong bài báo | 2.8, E |

### G.5. Câu hỏi hội đồng có thể hỏi

| Câu hỏi | Ý trả lời |
|---|---|
| Cắt cứng cũng tốt ngang thì RPDI-EE để làm gì? | Đó chính là một phát hiện. RPDI-EE không cần chọn trước N, và trên MATH500 có dấu hiệu tốt hơn. |
| Sao không dùng cả 1.319 câu? | Giới hạn GPU; 605 câu đã cho KTC khoảng ±4 điểm quanh hiệu ứng 19 điểm. |
| Sao greedy trong khi nhà phát triển khuyến nghị T = 0,6? | Để tái lập và khớp bài gốc; đã kiểm tra thêm sampling 3 seed và nêu rõ kết luận nào thay đổi. |
| W, λ có quá khớp tập dev không? | Mọi kết quả báo cáo trên câu held-out; lưới rộng cho thấy vùng bằng phẳng; MATH500 dùng lại nguyên tham số. |
| Sao cấu hình gốc không hoạt động, có phải cài sai? | Tính RPDI ở mọi vị trí, không phụ thuộc tập biên, giá trị lớn nhất là 1,58. Ngoài ra RPDI không thể vượt i/W. |
| Tên đề tài có 2 phương pháp, sao chỉ có kết quả của một? | Trả lời thẳng: phương pháp 1 được đánh giá đầy đủ; phương pháp 2 mới có thiết kế và một lần huấn luyện thử. Nên thống nhất trước với giảng viên hướng dẫn. |

### G.6. Quy ước trình bày

- Dùng dấu phẩy thập phân và dấu chấm phân cách hàng nghìn (52,2%; 16.384 token).
- Luôn ghi n, ngân sách, cách giải mã và pipeline dưới mỗi bảng.
- Chênh lệch accuracy ghi "điểm", không ghi "%".
- Chọn một thuật ngữ và giữ nguyên: "dừng sớm" (tài liệu cũ dùng "phanh"), "cắt cứng", "ngân sách", "pha suy nghĩ", "pha trả lời".
- Report được dùng lại số liệu của bài báo, nhưng nên viết lại câu chữ và ghi rõ phần nào đã có trong bài báo của nhóm.
