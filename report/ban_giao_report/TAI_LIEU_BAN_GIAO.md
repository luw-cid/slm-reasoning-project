# Tài liệu bàn giao để viết report đồ án

Tổng hợp ngày 22/12/2026. Tài liệu này gom đủ số liệu, công thức, hình, bảng, dàn ý và lưu ý để viết report tối thiểu 100 trang. Đây là nguyên liệu, chưa phải bản report.

## A. Đọc phần này trước

### A.1. Report nói về điều gì

Đề tài nghiên cứu hai cách giúp mô hình suy luận nhỏ (1,5 tỷ tham số) trả lời đúng khi chỉ được sinh ít token:

- **Phương pháp 1, RPDI-EE (can thiệp lúc suy luận):** theo dõi entropy trong khối `<think>`, khi entropy cục bộ tăng vọt so với trung bình cả chuỗi thì ép đóng `</think>` để mô hình chuyển sang viết lời giải. Không cần huấn luyện.
- **Phương pháp 2, RLVR (can thiệp lúc huấn luyện):** dùng học tăng cường GRPO + LoRA với phần thưởng kiểm chứng được, để mô hình tự học cách suy nghĩ gọn trong ngân sách.
- **Kết hợp:** ma trận 4 kịch bản (có hoặc không huấn luyện × có hoặc không RPDI-EE).

> **Tình trạng hai phương pháp.** Phương pháp 1 (RPDI-EE) đã thực nghiệm đầy đủ và là toàn bộ nội dung bài báo của nhóm. **Phương pháp 2 (RLVR) không có trong bài báo và chưa có thực nghiệm hoàn chỉnh**: repo chỉ có mã nguồn, một lần huấn luyện thử dừng giữa chừng và một phần đánh giá dở dang. Report không được trình bày phương pháp 2 như đã có kết quả.

### A.2. Bốn kết quả chính (đều thuộc phương pháp 1)

| # | Kết quả | Con số | Mức chắc chắn |
|---|---|---|---|
| 1 | Ở ngân sách hẹp, dừng sớm tăng accuracy rất mạnh | GSM8K 768 token, 605 câu held-out: 52,2% → 71,6% (+19,3 điểm, p ≈ 2×10^−21) | Cao: lặp lại trên 2 pipeline, 2 kiểu giải mã, 2 bộ dữ liệu |
| 2 | Mức tăng đến từ việc nhường token cho pha trả lời | Nhóm Standard cạn ngân sách: 21,2% → 63,2%. Nhóm tự kết thúc: 80,4% → 79,2% | Cao |
| 3 | Trên GSM8K, tín hiệu entropy không hơn cắt cố định một cách đo được | 1.024 token: RPDI-EE 80,0; cắt cứng N=100 79,4; ngẫu nhiên khớp tỷ lệ 78,2 | Cao trong phạm vi sai số ±3 điểm |
| 4 | Trên MATH500, RPDI-EE nhỉnh hơn cắt cứng từ 2.048 token trở lên | +2,0 đến +5,4 điểm ở 8/8 phép so; chỉ 1 phép còn ý nghĩa sau Holm | Sơ bộ |

### A.3. Việc còn thiếu, cần chốt trước khi viết

Đây là các mục tôi không thể tự điền từ dữ liệu trong repo.

| Ưu tiên | Còn thiếu | Ảnh hưởng | Ai xử lý |
|---|---|---|---|
| 1 | **Phương pháp 2 chưa có thực nghiệm hoàn chỉnh.** Chốt một trong ba hướng ở mục C.1: chạy cho xong, chỉ trình bày thiết kế, hoặc bỏ | Chương 7, mục tiêu, kết luận, và chữ "2 phương pháp" trong tên đề tài | Nhóm và giảng viên hướng dẫn |
| 2 | Nếu chạy cho xong: lần huấn luyện thử dừng ở checkpoint-300 trên kế hoạch 400 bước, đánh giá mới có 45/200 câu đủ ba cách chạy | Chương 7 | Người có GPU (mục G.3) |
| 3 | Mẫu report của khoa: bìa, lề, cỡ chữ, quy cách trích dẫn, thứ tự chương | Định dạng, và số trang thực tế | Hỏi giảng viên hoặc văn phòng khoa |
| 4 | Tên giảng viên hướng dẫn: `context.txt` ghi "Thầy Vũ Hồng", bài báo ghi "Vũ Đình Hồng" | Trang bìa, lời cảm ơn | Nhóm xác nhận |
| 5 | Lời cảm ơn, lời cam đoan, phân công công việc từng thành viên | Phần đầu report | Nhóm tự viết |
| 6 | Đối chiếu số liệu tài liệu tham khảo với PDF gốc | Chương 3 | Người viết Chương 3 |

### A.4. Trong gói có gì

| File | Dùng để làm gì |
|---|---|
| `TAI_LIEU_BAN_GIAO.docx`, `.md` | Tài liệu này |
| `so_lieu.xlsx` | 31 bảng số liệu, mỗi sheet một bảng kèm nguồn, dán thẳng vào report hoặc vẽ lại |
| `hinh/` | 16 hình PNG 220 dpi, nhãn tiếng Việt |
| `vi_du_dinh_tinh.md` | 5 câu hỏi kèm nguyên văn output, cho phần phân tích lỗi và phụ lục |
| `tools/` | Script sinh lại bảng, hình và tài liệu này |
| `nguon/` (chỉ có trong file zip) | Bản nháp Chương 4 cũ, tổng quan tài liệu, các báo cáo thí nghiệm, bài báo tiếng Việt và tiếng Anh |

> Mọi số trong các bảng có dòng "Nguồn" được sinh bằng script từ dữ liệu trong `results/` và `report/grpo_run1/`, không chép tay từ báo cáo cũ (đa số tính lại từ kết quả từng câu; lưới mô phỏng và bảng RPDI lớn nhất lấy từ file tổng hợp có sẵn). Các bảng không có dòng "Nguồn" là phần tổng hợp hoặc trích từ báo cáo đã ghi tên. Khi số ở đây khác số trong báo cáo cũ, dùng số ở đây.

## B. Thông tin chung của đề tài

| Mục | Nội dung |
|---|---|
| Tên đề tài | Nghiên cứu 2 phương pháp mới nhằm nâng cao và tối ưu hóa năng lực suy luận chuỗi tư duy (Chain-of-Thought) trên mô hình ngôn ngữ nhỏ (Small Language Models) |
| Loại hình | Đồ án tốt nghiệp đại học, 6 tín chỉ |
| Sinh viên | Phạm Tiến Lực, Nguyễn Hoàng Phúc |
| Đơn vị | Khoa Công nghệ thông tin, Trường Đại học Tôn Đức Thắng |
| Giảng viên hướng dẫn | Cần xác nhận cách ghi tên (xem A.3) |
| Mô hình | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` |
| Dữ liệu | GSM8K (chính), MATH500 (mở rộng); SVAMP đã chuẩn bị nhưng chưa chạy |
| Mã nguồn | `github.com/luw-cid/slm-reasoning-project`, khoảng 7.500 dòng Python, 60 unit test chạy trên CPU (đều qua ngày 22/12/2026) |

**Về chữ "mới" trong tên đề tài.** Cả hai phương pháp đều có tiền lệ: RPDI-EE là của Guan và cộng sự (2026), GRPO trên mô hình 1,5B đã có nhiều công trình. Trong report nên định nghĩa "mới" là *mới được đề xuất gần đây trong cộng đồng*, còn đóng góp của nhóm là phần liệt kê ở B.2.

### B.1. Câu hỏi nghiên cứu

1. Khi ngân sách chỉ khoảng một nghìn token, dừng sớm không cần huấn luyện có giúp mô hình 1,5B không, và giúp bao nhiêu?
2. Lợi ích đó đến từ đâu: từ tín hiệu entropy chọn đúng chỗ dừng, hay chỉ từ việc dừng?
3. Cấu hình của bài gốc có dùng được trong chế độ ngân sách hẹp không?
4. Kết luận có giữ nguyên khi đổi cách giải mã (greedy, sampling) và đổi độ khó bài toán không?
5. Sau khi huấn luyện GRPO trong ngân sách hẹp, dừng sớm từ bên ngoài còn cần thiết không? (*Phương pháp 2: chỉ giữ câu hỏi này nếu chạy xong thực nghiệm; nếu không, chuyển sang hướng phát triển.*)

### B.2. Đóng góp được phép nêu

1. Đánh giá có đối chứng RPDI-EE ở ngân sách 512 đến 16.384 token trên mô hình 1,5B, có tập phát triển tách riêng, khoảng tin cậy và kiểm định cặp.
2. Chỉ ra cấu hình gốc W=512, λ=2,0 không kích hoạt lần nào trên GSM8K với mô hình này, kèm giải thích (RPDI lớn nhất ở mọi vị trí là 1,58).
3. Bộ đối chứng tách riêng "dừng ở đâu" và "có dừng hay không": cắt cứng, ngẫu nhiên, ngẫu nhiên khớp tỷ lệ. Bài RPDI-EE gốc không có các đối chứng này.
4. Phân tách cơ chế theo trạng thái cạn ngân sách và theo vòng lặp.
5. Kiểm tra độ bền: lấy mẫu 3 seed trên GSM8K, MATH500 với hai cách giải mã.

Phương pháp 2 hiện **không** tạo ra đóng góp nào được phép nêu. Nếu chỉ trình bày thiết kế thì ghi là "đề xuất thiết kế và mã nguồn cho khung kết hợp", không ghi là kết quả.

## C. Dàn ý và phân bổ trang

Tổng phần nội dung chính khoảng 118 trang, chưa tính phần đầu và phụ lục, với phương pháp 2 ở mức "thiết kế và chạy thử". Nếu quy định 100 trang chỉ đếm nội dung chính thì vẫn đủ. Số trang ước lượng với chữ 13, giãn dòng 1,5, khổ A4; mẫu của khoa khác đi thì tính lại.

| Phần | Nội dung | Trang | Nguyên liệu trong tài liệu này | Tình trạng |
|---|---|---|---|---|
| Đầu | Bìa, lời cảm ơn, cam đoan, tóm tắt Việt và Anh, mục lục, danh mục hình, bảng, viết tắt | 10–12 | D.0 | Nhóm viết |
| 1 | Giới thiệu | 9 | D.1 | Đủ |
| 2 | Cơ sở lý thuyết | 22 | D.2 | Đủ ý và công thức, cần triển khai |
| 3 | Công trình liên quan | 14 | D.3, `nguon/tong_quan_tai_lieu_nhanh_c.md` | Đủ, cần kiểm tra PDF |
| 4 | Phương pháp và hiện thực | 21 | D.4 | Đủ |
| 5 | Thiết lập thực nghiệm | 10 | D.5 | Đủ |
| 6 | Kết quả RPDI-EE | 26 | D.6 | Đủ |
| 7 | RLVR: thiết kế và chạy thử | 8 | D.7 | **Chưa có thực nghiệm hoàn chỉnh, không có trong bài báo** |
| 8 | Thảo luận | 5 | D.8 | Đủ |
| 9 | Kết luận và hướng phát triển | 3 | D.9 | Đủ, trừ phần RLVR |
| | **Cộng nội dung chính** | **118** | | |
| Cuối | Tài liệu tham khảo | 4–5 | E | Đủ, cần kiểm tra |
| Phụ lục | Bảng đầy đủ, ví dụ, mã nguồn, hướng dẫn chạy | 15–20 | F | Đủ |

### C.1. Ba hướng xử lý phương pháp 2

| Hướng | Việc phải làm | Trang nội dung chính | Rủi ro |
|---|---|---|---|
| (a) Chạy cho xong | Huấn luyện nốt hoặc chốt ở bước 300; đánh giá đủ 200 câu (G.3) | Khoảng 121 | Cần GPU và thời gian |
| (b) Trình bày thiết kế và lần chạy thử, **không kết luận** (dàn ý này đang theo hướng này) | Viết Chương 7 theo D.7, ghi rõ chưa hoàn thành | Khoảng 118 | Phải giải thích với hội đồng vì sao tên đề tài có 2 phương pháp |
| (c) Bỏ hẳn | Bỏ các mục 2.6, 2.7, 3.5, 4.7, 4.8 và Chương 7 (21 trang) | Khoảng 97 | Lệch tên đề tài, cần giảng viên đồng ý; phải viết thêm vài trang ở Chương 2 và 6 |

### C.2. Chia việc

**Cách chia việc gợi ý cho 2 người.** Người 1: Chương 2, 3, 7. Người 2: Chương 4, 5, 6. Chương 1, 8, 9 viết chung sau cùng. Lý do: Chương 4 đến 6 dùng chung ký hiệu và bảng, còn Chương 2, 3, 7 cùng xoay quanh lý thuyết và RLVR.

**Để đủ trang mà không loãng**, ưu tiên theo thứ tự: chứng minh và ví dụ tính tay cho công thức; hình minh họa; phân tích từng bảng (mỗi bảng ít nhất một đoạn nêu điều đọc được, một đoạn giải thích); ví dụ output thật. Không kéo dài bằng cách lặp lại kết quả ở nhiều chương.

## D. Nguyên liệu cho từng chương

### D.0. Phần đầu

**Tóm tắt (có thể dùng gần nguyên văn; viết theo hướng b ở mục C.1).** Mô hình ngôn ngữ suy luận viết một chuỗi suy nghĩ dài trước khi trả lời. Khi ngân sách token hẹp, mô hình nhỏ thường dùng hết ngân sách trước khi viết được đáp án. Đồ án xem xét hai cách xử lý vấn đề này trên DeepSeek-R1-Distill-Qwen-1.5B: dừng sớm dựa trên entropy lúc suy luận (RPDI-EE), được thực nghiệm đầy đủ, và học tăng cường với phần thưởng kiểm chứng được (RLVR), ở mức thiết kế và chạy thử. Với ngân sách 768 token, RPDI-EE đã chỉnh lại tham số nâng độ chính xác trên 605 câu GSM8K held-out từ 52,2% lên 71,6%. Với giải mã greedy, phương pháp ở 1.024 token không kém hơn sinh tự do ở 16.384 token trong biên 3 điểm, trong khi chỉ dùng 23% số token; kết luận này không còn đúng khi giải mã có lấy mẫu. Các đối chứng cắt cố định và dừng ngẫu nhiên cho thấy trên GSM8K mức tăng đến từ việc chuyển token từ pha suy nghĩ sang pha trả lời, không phải từ tín hiệu entropy; trên MATH500 có dấu hiệu sơ bộ rằng tín hiệu entropy có ích thêm. Với RLVR, đồ án trình bày thiết kế phần thưởng, quy trình huấn luyện GRPO + LoRA và khung đánh giá kết hợp; việc đánh giá đầy đủ được để cho giai đoạn sau.

**Danh mục viết tắt.**

| Viết tắt | Đầy đủ | Nghĩa dùng trong report |
|---|---|---|
| CoT | Chain-of-Thought | Chuỗi suy nghĩ từng bước |
| SLM, LLM | Small, Large Language Model | Mô hình ngôn ngữ nhỏ, lớn |
| RPDI | Reasoning Path Deviation Index | Chỉ số lệch hướng suy luận |
| EE | Early Exit | Dừng sớm pha suy nghĩ |
| LTF, GTF | Local, Global Thinking Fluctuation | Entropy trung bình cục bộ, toàn cục |
| RLVR | Reinforcement Learning with Verifiable Rewards | Học tăng cường với phần thưởng kiểm chứng được |
| GRPO | Group Relative Policy Optimization | Thuật toán học tăng cường dùng trong đồ án |
| PPO | Proximal Policy Optimization | Thuật toán tiền thân của GRPO |
| LoRA | Low-Rank Adaptation | Tinh chỉnh bằng ma trận hạng thấp |
| KTC | Khoảng tin cậy | Confidence interval |
| TOST | Two One-Sided Tests | Kiểm định tương đương |
| ĐLC, TB | Độ lệch chuẩn, trung bình | |

### D.1. Chương 1: Giới thiệu (9 trang)

| Mục | Nội dung cần viết | Trang |
|---|---|---|
| 1.1 Bối cảnh | Mô hình suy luận (o1, DeepSeek-R1) viết khối `<think>`; vì sao SLM quan trọng (chạy cục bộ, chi phí, riêng tư) | 2 |
| 1.2 Vấn đề | Overthinking và cạn ngân sách. Số liệu mở bài: 47,6% trong 605 câu held-out dùng hết 768 token, accuracy chỉ 52,2% | 2 |
| 1.3 Mục tiêu và câu hỏi nghiên cứu | Lấy từ B.1 | 1 |
| 1.4 Phạm vi | Một mô hình, toán bằng tiếng Anh, 512 đến 16.384 token, T4 và L4 | 1 |
| 1.5 Đóng góp | Lấy từ B.2 | 1 |
| 1.6 Ý nghĩa khoa học và thực tiễn | Mốc cắt cố định rẻ, dễ triển khai; bài học về đối chứng khi đánh giá phương pháp thích nghi | 1 |
| 1.7 Bố cục report | | 1 |

**Ví dụ mở bài tốt nhất: câu id 125** (`vi_du_dinh_tinh.md`). Standard đã tìm ra đáp án 10 ngay trong phần nháp nhưng tiếp tục tự nghi ngờ cho đến hết 768 token và bị chấm sai. RPDI-EE dừng sau 48 token suy nghĩ, dùng tổng cộng 473 token và trả lời đúng.

![Hình 1. Tổng quan hai phương pháp và bốn kịch bản đánh giá (KB: kịch bản, PP: phương pháp). File `h01_tong_quan_4_kich_ban.png`](hinh/h01_tong_quan_4_kich_ban.png)

### D.2. Chương 2: Cơ sở lý thuyết (22 trang)

Công thức viết dạng LaTeX, mỗi dòng một công thức. Trong Word: Insert → Equation → chọn chế độ LaTeX rồi dán.

#### 2.1. Mô hình ngôn ngữ và Transformer (4 trang)

Mô hình tự hồi quy, tokenization, self-attention, giải mã từng token, KV-cache (cần cho phần hiện thực: mỗi token chỉ tốn một lượt forward).

```latex
p(y_{1:T}\mid x)=\prod_{t=1}^{T} p_\theta(y_t\mid x, y_{<t})
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

#### 2.2. Chain-of-Thought và mô hình suy luận (3 trang)

CoT prompting (Wei và cộng sự, 2022); mô hình suy luận huấn luyện bằng RL (DeepSeek-R1); chưng cất sang mô hình nhỏ. Cấu trúc output gồm hai pha: *pha suy nghĩ* trong `<think>…</think>` và *pha trả lời* sau đó. Đặt ký hiệu ở đây và dùng thống nhất: ngân sách B là **tổng** số token sinh ra của cả hai pha.

#### 2.3. Overthinking và ngân sách token (2 trang)

Overthinking là tiếp tục suy nghĩ khi đã đủ thông tin để trả lời. Gọi T_think, T_ans là số token mỗi pha. Câu bị *cạn ngân sách* khi:

```latex
T_{\text{think}} + T_{\text{ans}} \ge B
```

Hệ quả dùng xuyên suốt report: với B cố định, mỗi token bớt ở pha suy nghĩ là một token thêm cho pha trả lời. Đây là lý do cắt thô cũng có tác dụng.

#### 2.4. Chiến lược giải mã (2 trang)

Greedy; sampling với nhiệt độ T và top-p. Nêu hiện tượng lặp khi greedy hoặc nhiệt độ thấp (Pipis và cộng sự, 2025). Số liệu của đồ án minh họa ngay: trên GSM8K, Standard ở 16.384 token không đóng được khối suy nghĩ ở 53/500 câu khi greedy, còn khi sampling chỉ 3, 5 và 8 câu ở ba seed.

```latex
p_T(v)=\frac{\exp(z_v/T)}{\sum_u \exp(z_u/T)}
```

#### 2.5. Entropy và độ bất định (2 trang)

```latex
H_i=-\sum_{v\in V} p_i(v)\ln p_i(v),\qquad 0\le H_i\le \ln|V|
```

Đơn vị là nat (logarit tự nhiên). Ví dụ tính tay: phân phối (0,97; 0,01; 0,01; 0,01) có H ≈ 0,17 nat; phân phối đều trên 4 token có H = ln 4 ≈ 1,39 nat. Lưu ý: entropy cao nghĩa là mô hình *không chắc token kế tiếp*, không đồng nghĩa với suy luận sai.

#### 2.6. Học tăng cường, PPO và GRPO (4 trang)

Trình bày theo thứ tự: chính sách và phần thưởng → policy gradient → PPO cần mô hình giá trị → GRPO bỏ mô hình giá trị bằng cách so sánh trong nhóm G lời giải của cùng câu hỏi.

```latex
\hat A_{j}=\frac{r_j-\mathrm{mean}(r_{1:G})}{\mathrm{std}(r_{1:G})+\epsilon}
\mathcal{L}=-\mathbb{E}\Big[\min\big(\rho_{j,t}\hat A_j,\ \mathrm{clip}(\rho_{j,t},1-\varepsilon,1+\varepsilon)\hat A_j\big)\Big]+\beta\,D_{KL}(\pi_\theta\|\pi_{ref}),\quad \rho_{j,t}=\frac{\pi_\theta(y_{j,t})}{\pi_{old}(y_{j,t})}
```

Điểm cần nhấn mạnh vì nó giải thích nhật ký huấn luyện: **nếu cả nhóm nhận cùng phần thưởng thì lợi thế bằng 0 và không có gradient.** Trong lần huấn luyện thử (run1), trung bình 55% số nhóm rơi vào trường hợp này.

*Lưu ý:* script không đặt hệ số β. Trước khi viết "có" hoặc "không có" số hạng KL, kiểm tra giá trị mặc định của TRL 1.16.0.

#### 2.7. RLVR và LoRA (2 trang)

RLVR: phần thưởng do quy tắc kiểm chứng được tính ra (so khớp đáp số), không cần mô hình chấm điểm. LoRA:

```latex
W' = W + \frac{\alpha}{r}BA,\qquad A\in\mathbb{R}^{r\times d_{in}},\ B\in\mathbb{R}^{d_{out}\times r}
```

Trong đồ án r = 16, α = 32, nên hệ số nhân là 2.

#### 2.8. Phương pháp thống kê (3 trang)

Nên viết kỹ, đây là điểm mạnh của đồ án so với các bài cùng hướng.

```latex
\text{Wilson: }\ \frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}
\text{McNemar: }\ p=\min\Big(1,\ 2\sum_{k=0}^{\min(b,c)}\binom{b+c}{k}2^{-(b+c)}\Big)
```

- **McNemar:** b, c là số câu chỉ một trong hai phương pháp đúng. Ví dụ tính tay với kết quả chính: b = 141, c = 24, p = 2,4×10^−21.
- **Bootstrap theo cặp:** lấy mẫu lại câu hỏi 10.000 lần, lấy phân vị 2,5 và 97,5 của chênh lệch.
- **Không kém hơn:** cận dưới KTC 95% của Δ lớn hơn −δ, với δ = 3 điểm chốt trước khi chạy. **Tương đương (TOST):** KTC 90% nằm trọn trong (−δ; +δ).
- **Holm:** hiệu chỉnh khi làm nhiều phép so cùng lúc.
- **Gộp seed:** lấy trung bình đúng/sai theo từng câu qua 3 seed rồi bootstrap theo câu hỏi, vì 3 kết quả của cùng một câu không độc lập.

### D.3. Chương 3: Công trình liên quan (14 trang)

Nguồn đầy đủ: `nguon/tong_quan_tai_lieu_nhanh_c.md` (30 bài chia 5 nhóm, 10 khoảng trống, 9 bài bổ sung). Dưới đây là phần cô đọng.

| Mục | Bài chính | Điều cần rút ra | Trang |
|---|---|---|---|
| 3.1 Dừng sớm thích nghi | RPDI-EE, DEER, Dynasor, Answer Convergence, FlashThink, EAT, probe hidden state, REFRAIN, DeepConf | Theo dõi tín hiệu rồi dừng; đều đánh giá ở 8k đến 130k token | 4 |
| 3.2 Cắt cố định, kiểm soát ngân sách | s1, NoThinking, ThinkLess, Elastic Reasoning, TALE, Chain of Draft | Cắt thô là mốc mạnh, phương pháp thích nghi phải so với nó | 3 |
| 3.3 Can thiệp giải mã, hidden state | SEAL, Overclocking, NoWait, TIP, EM-INF | SEAL thử trên chính 1.5B: GSM8K 74,1 → 82,0 | 2 |
| 3.4 Overthinking và vòng lặp ở mô hình nhỏ | Chen, Su, Wu, Pipis | Câu sai thường dài hơn câu đúng; mô hình nhỏ có thể cần CoT dài hơn | 2 |
| 3.5 RL kiểm soát độ dài trên 1.5B | L1, ThinkPrune, Elastic Reasoning, Tina, DeepScaleR, ShorterBetter, LASER, DAST | GRPO/LoRA trên 1.5B **đã có**; phần mới chỉ là tương tác với dừng sớm | 2 |
| 3.6 Khoảng trống và định vị | Bảng định vị bên dưới | | 1 |

**Số liệu của bài RPDI-EE gốc** (đã đối chiếu PDF): W = 512, λ = 2,0, chọn từ ablation trên mô hình 32B; ngân sách ít nhất 8.192, chủ yếu 16.384 token. Mô hình 1.5B chỉ xuất hiện trong Table 1 dưới dạng trung bình nhóm "Math Easy" (GSM8K, AMC23, MATH500): 65,7 → 69,4, độ dài 5.615 → 5.177 token. Tỷ lệ kích hoạt trên GSM8K chỉ 2,0% với 4 mô hình lớn hơn (Fig. 5).

| Tiêu chí | RPDI-EE gốc | DEER | SEAL | Overclocking | NoThinking | Đồ án |
|---|---|---|---|---|---|---|
| Không cần huấn luyện, một chuỗi suy luận | Có | Có, thêm đáp án thử | Có, thêm vector tính trước | Không (cần probe) | Có | Có (PP1) |
| Mô hình suy luận ≤ 2B | Có | Có | Có | Không | Không | Có |
| Ngân sách ≤ 1.024 token | Không | Không | Không | Có | Có (≈ 700) | Có |
| Đối chứng cắt cứng hoặc ngẫu nhiên | Không | Không | Một điểm | Prompt, nhiệt độ | Budget forcing | Có |
| Khoảng tin cậy, kiểm định cặp | Không | Không | Không | Không | Không | Có |

**Cẩn trọng khi viết chương này.**

- Các số trong file tổng quan lấy từ bản HTML trên arXiv, phải mở PDF kiểm tra trước khi đưa vào report.
- Bài số 31 đến 39 mới đọc abstract. EntroCut (#31) nhắm đúng mô hình suy luận cỡ nhỏ với cắt theo entropy, nên **cần đọc toàn văn** trước khi viết "chưa ai làm".
- Có hai bài cùng tên LEASH: Quamar và Areeb 2025 (dừng theo entropy, không huấn luyện) và Li 2025 (RL phạt độ dài).
- Tác giả đầu của RPDI-EE là **Guan**, không phải Li như một số file cũ ghi.
- Repo `guanziju/RPDI-EE` có script baseline và tài liệu phản biện, **không** có mã bộ giám sát. Viết "không tìm thấy bản cài đặt bộ giám sát do tác giả công bố", không viết "không có mã nguồn".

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

![Hình 2. Lưu đồ bộ giám sát RPDI-EE. File `h02_luu_do_rpdi_ee.png`](hinh/h02_luu_do_rpdi_ee.png)

![Hình 3. Vết entropy và RPDI (W=16) của câu id 6 thuộc tập dev, lần chạy Standard bị cạn ngân sách. Đường cam là điểm mà quy tắc dừng thỏa lần đầu (tính lại từ vết, không phải lần chạy thật). File `h04_vi_du_vet_entropy.png`](hinh/h04_vi_du_vet_entropy.png)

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

![Hình 4. Vòng lặp huấn luyện GRPO + LoRA. File `h03_vong_lap_grpo.png`](hinh/h03_vong_lap_grpo.png)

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

**Bảng 1.** Danh mục các lần chạy trên vLLM 0.6.3.post1 (torch 2.4.0+cu121, transformers 4.46.3, fp16, tối đa 128 chuỗi đồng thời). Dấu *: chạy nối tiếp sau khi bị ngắt, chỉ tính lần chạy cuối.

| Thư mục | GPU | Dữ liệu | Id câu | Số phương pháp | Ngân sách tối đa | Giải mã | Số lượt | Phút chạy | Ngày chạy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| grid | Tesla T4 | gsm8k | 0–99 | 18 | 1024 | greedy | 1800 | 11 | 2026-11-26 |
| gsm8k_500 | Tesla T4 | gsm8k | 100–599 | 4 | 16384 | greedy | 2000 | 215 | 2026-11-05 |
| gsm8k_500_controls | Tesla T4 | gsm8k | 100–599 | 4 | 16384 | greedy | 2000 | 62 | 2026-11-25 |
| gsm8k_500_repeat | Tesla T4 | gsm8k | 100–599 | 2 | 16384 | greedy | 1000 | 10* | 2026-11-26 |
| gsm8k_500_sampling_s0 | Tesla T4 | gsm8k | 100–599 | 3 | 16384 | T=0,6; top-p=0,95; seed 0 | 1500 | 31 | 2026-11-26 |
| gsm8k_500_sampling_s1 | NVIDIA L4 | gsm8k | 100–599 | 3 | 16384 | T=0,6; top-p=0,95; seed 1 | 1500 | 32 | 2026-12-19 |
| gsm8k_500_sampling_s2 | NVIDIA L4 | gsm8k | 100–599 | 3 | 16384 | T=0,6; top-p=0,95; seed 2 | 1500 | 34 | 2026-12-19 |
| math500 | Tesla T4 | math500 | 0–499 | 3 | 4096 | greedy | 1500 | 60 | 2026-11-26 |
| math500_16k | NVIDIA L4 | math500 | 0–499 | 3 | 16384 | greedy | 1500 | 286 | 2026-12-19 |
| math500_sampling_s0 | NVIDIA L4 | math500 | 0–499 | 3 | 16384 | T=0,6; top-p=0,95; seed 0 | 1500 | 189 | 2026-12-19 |
| pilot_200 | Tesla T4 | gsm8k | 100–299 | 4 | 16384 | greedy | 800 | 26* | 2026-11-02 |

Nguồn: `results/*/run_info.json`. Sheet Excel: `lan_chay`.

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

**Bảng 2.** Lưới W × λ trên 100 câu dev, 768 token, điểm dừng mô phỏng từ vết entropy (accuracy %).

| W | λ=1,5 | λ=2,0 | λ=2,5 | λ=3,0 |
| --- | --- | --- | --- | --- |
| 16 | 78 | 76 | 66 | 61 |
| 32 | 74 | 62 | 61 | 59 |
| 64 | 68 | 60 | 59 | 59 |
| 128 | 60 | 59 | 59 | 59 |

Nguồn: `results/ablation_grid_results.json`. Sheet Excel: `luoi_offline`.

**Bảng 3.** Mốc so sánh cùng lưới offline (accuracy %).

| Cấu hình | Accuracy |
| --- | --- |
| Standard (No Exit) | 59 |
| HardTrunc(N=32) | 69 |
| HardTrunc(N=64) | 68 |
| HardTrunc(N=96) | 65 |
| HardTrunc(N=128) | 75 |
| HardTrunc(N=256) | 73 |

Nguồn: `results/ablation_grid_results.json`. Sheet Excel: `luoi_offline_moc`.

**Bảng 4.** Lưới W × λ chạy thật trên vLLM, 100 câu dev: accuracy % (tỷ lệ dừng).

| Ngân sách | W | λ=1,1 | λ=1,25 | λ=1,5 | λ=2,0 |
| --- | --- | --- | --- | --- | --- |
| 768 | 4 | 77 (99%) | 71 (98%) | 72 (88%) | 77 (75%) |
| 768 | 8 | 73 (90%) | 78 (85%) | 76 (71%) | 74 (55%) |
| 768 | 16 | 74 (85%) | 78 (72%) | 76 (61%) | 72 (48%) |
| 768 | 32 | 79 (68%) | 76 (59%) | 74 (51%) | 64 (29%) |
| 1024 | 4 | 83 (99%) | 78 (98%) | 77 (88%) | 81 (75%) |
| 1024 | 8 | 80 (90%) | 85 (85%) | 82 (71%) | 78 (55%) |
| 1024 | 16 | 81 (85%) | 82 (72%) | 79 (61%) | 78 (48%) |
| 1024 | 32 | 84 (68%) | 82 (59%) | 79 (51%) | 74 (33%) |
| 768 | Mốc | Standard: 57 | Cắt cứng N=128: 72 |  |  |
| 1024 | Mốc | Standard: 70 | Cắt cứng N=128: 77 |  |  |

Nguồn: `results/grid/budgets.jsonl`. Sheet Excel: `luoi_online`.

![Hình 5. Accuracy (%) của lưới W × λ chạy thật trên 100 câu dev. Ô in đậm là cấu hình đã chọn. File `h05_luoi_W_lambda.png`](hinh/h05_luoi_W_lambda.png)

Cách đọc:

- Ở lưới mô phỏng, accuracy giảm khi W hoặc λ tăng, và ô tốt nhất nằm ở góc lưới. Lưới chạy thật mở rộng cho thấy đó là vùng bằng phẳng: 15/16 ô đạt 71 đến 79% ở 768 token, chỉ W = 32, λ = 2,0 kém hơn (64%).
- Chạy thật lại ô W = 16, λ = 1,5 trên Transformers cho 73%, thấp hơn 78% của mô phỏng, chủ yếu vì bản phát lại mã hóa lại phần tiền tố. Do đó lưới mô phỏng *chỉ dùng để chọn tham số*.
- Cắt cứng N = 128 đã đạt 75% ngay trên tập dev, báo trước kết quả đối chứng.
- Với 100 câu, sai số khoảng ±9 điểm; không kết luận ô nào "tốt nhất".

#### 6.2. Kết quả chính ở 768 token

**Bảng 5.** GSM8K, 768 token, pipeline Transformers (greedy, bf16).

| Tập, phương pháp | n | Số câu đúng | Accuracy % | KTC 95% Wilson | Token suy nghĩ TB | Tổng token TB | Cạn ngân sách % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Held-out 100–704, Standard | 605 | 316 | 52,23 | [48,2; 56,2] | 465,1 | 611,7 | 47,6 |
| Held-out 100–704, RPDI-EE | 605 | 433 | 71,57 | [67,8; 75,0] | 133,6 | 547,9 | 22,6 |
| Toàn bộ 0–704, Standard | 705 | 375 | 53,19 | [49,5; 56,8] | 464,5 | 612,2 | 47,1 |
| Toàn bộ 0–704, RPDI-EE | 705 | 506 | 71,77 | [68,3; 75,0] | 131,8 | 544,6 | 21,6 |

Nguồn: `results/method_c_results_705.json`. Sheet Excel: `heldout`.

**Bảng 6.** 605 câu held-out tách theo trạng thái của Standard: accuracy % (số câu đúng).

| Nhóm câu | n | Standard | RPDI-EE | Chênh lệch |
| --- | --- | --- | --- | --- |
| Standard tự kết thúc | 317 | 80,4 (255) | 79,2 (251) | −1,3 |
| Standard cạn ngân sách | 288 | 21,2 (61) | 63,2 (182) | +42,0 |

Nguồn: `results/method_c_results_705.json`. Sheet Excel: `heldout_nhom`.

**Bảng 7.** Ma trận đối đầu trên 605 câu held-out.

|  | RPDI-EE đúng | RPDI-EE sai |
| --- | --- | --- |
| Standard đúng | 292 | 24 |
| Standard sai | 141 | 148 |

Nguồn: `results/method_c_results_705.json`. Sheet Excel: `heldout_matran`.

![Hình 6. Accuracy trên 605 câu held-out, tách theo trạng thái của Standard. Thanh sai số: KTC Wilson 95%. File `h06_heldout_605_theo_nhom.png`](hinh/h06_heldout_605_theo_nhom.png)

Phép so chính: +19,3 điểm, KTC 95% [+15,5; +23,2], McNemar p = 2,4×10^−21. RPDI-EE dừng trong pha suy nghĩ ở 70,9% số câu. Toàn bộ mức tăng nằm ở 288 câu mà Standard cạn ngân sách.

*Cẩn thận:* việc tách nhóm dựa trên kết quả của Standard, nên có một phần hiệu ứng hồi quy về trung bình. Diễn đạt là "mức tăng tập trung ở nhóm cạn ngân sách", không viết thành quan hệ nhân quả cho từng câu.

#### 6.3. Đối chứng ở 768 token

**Bảng 8.** Đối chứng trên 200 câu held-out (id 100–299), 768 token, pipeline Transformers. Δ và p so với RPDI-EE.

| Phương pháp | Accuracy % | KTC 95% | Tỷ lệ dừng % | Token suy nghĩ TB | Tổng token TB | Δ (điểm) | Chỉ PP đúng / chỉ RPDI đúng | p McNemar |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | 52,5 | [45,6; 59,3] | 0,0 | 492,2 | 619,3 | −19,0 | 5 / 43 | 1,4×10^−8 |
| Cắt cứng N=130 | 72,0 | [65,4; 77,8] | 85,0 | 126,2 | 551,0 | +0,5 | 18 / 17 | 1,000 |
| Dừng ngẫu nhiên | 68,5 | [61,8; 74,5] | 85,0 | 126,8 | 552,1 | −3,0 | 13 / 19 | 0,377 |
| RPDI-EE (W=16, λ=1,5) | 71,5 | [64,9; 77,3] | 70,5 | 133,1 | 564,8 | – | – | – |

Nguồn: `results/rpdi_results/controls_*.jsonl`. Sheet Excel: `doi_chung_200`.

Cả ba cách dừng đều vượt Standard 16 đến 19,5 điểm. Cắt cứng và RPDI-EE hòa nhau. Với 200 câu, chưa loại trừ được lợi thế khoảng 5 điểm của tín hiệu entropy, nên cần thí nghiệm 500 câu ở mục sau. Điểm phụ đáng nêu: trong nhóm Standard tự kết thúc và đúng, RPDI-EE không làm hỏng câu nào, cắt cứng hỏng 4, ngẫu nhiên hỏng 5.

#### 6.4. Quét ngân sách từ 512 đến 16.384 token

**Bảng 9.** Accuracy % theo ngân sách token, 500 câu GSM8K held-out (id 100–599), vLLM greedy.

| Phương pháp | 512 | 768 | 1.024 | 1.536 | 2.048 | 3.072 | 4.096 | 8.192 | 16.384 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard (sinh tự do) | 46,4 | 54,6 | 64,0 | 74,8 | 77,6 | 79,0 | 78,8 | 78,4 | 79,2 |
| RPDI-EE gốc (W=512, λ=2,0; Wait) | 46,6 | 54,6 | 63,8 | 74,2 | 76,2 | 77,0 | 77,6 | 77,8 | 78,2 |
| RPDI-EE gốc (W=512, λ=2,0; xuống dòng) | 46,8 | 53,8 | 63,4 | 74,4 | 77,2 | 78,8 | 78,8 | 78,8 | 79,2 |
| RPDI-EE (W=16, λ=1,5) | 54,0 | 75,6 | 80,0 | 81,4 | 81,2 | 81,0 | 81,2 | 81,0 | 81,0 |
| Cắt cứng N=100 | 54,4 | 73,8 | 79,4 | 80,0 | 80,2 | 80,2 | 80,0 | 80,2 | 80,2 |
| Cắt cứng N=130 | 52,2 | 71,8 | 77,2 | 78,4 | 78,6 | 78,6 | 78,6 | 78,8 | 78,6 |
| Dừng ngẫu nhiên | 54,2 | 72,8 | 78,0 | 79,4 | 79,8 | 79,8 | 79,8 | 79,6 | 79,6 |
| Dừng ngẫu nhiên khớp tỷ lệ | 56,0 | 73,4 | 78,2 | 79,6 | 80,0 | 79,8 | 79,8 | 79,6 | 79,6 |

Nguồn: `results/gsm8k_500/budgets.jsonl, results/gsm8k_500_controls/budgets.jsonl`. Sheet Excel: `ngan_sach_acc`.

**Bảng 10.** Số token sinh trung bình theo ngân sách, 500 câu GSM8K.

| Phương pháp | 512 | 768 | 1.024 | 1.536 | 2.048 | 3.072 | 4.096 | 8.192 | 16.384 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard (sinh tự do) | 455 | 583 | 673 | 780 | 848 | 964 | 1075 | 1509 | 2377 |
| RPDI-EE gốc (W=512, λ=2,0; Wait) | 455 | 584 | 674 | 781 | 848 | 964 | 1073 | 1485 | 2304 |
| RPDI-EE gốc (W=512, λ=2,0; xuống dòng) | 455 | 583 | 674 | 784 | 850 | 957 | 1059 | 1452 | 2239 |
| RPDI-EE (W=16, λ=1,5) | 445 | 527 | 558 | 583 | 601 | 636 | 671 | 810 | 1089 |
| Cắt cứng N=100 | 437 | 522 | 550 | 568 | 578 | 594 | 611 | 676 | 807 |
| Cắt cứng N=130 | 433 | 519 | 543 | 562 | 577 | 604 | 628 | 727 | 923 |
| Dừng ngẫu nhiên | 442 | 529 | 559 | 586 | 605 | 638 | 669 | 792 | 1037 |
| Dừng ngẫu nhiên khớp tỷ lệ | 444 | 526 | 555 | 582 | 602 | 637 | 672 | 811 | 1090 |

Nguồn: `results/gsm8k_500/budgets.jsonl, results/gsm8k_500_controls/budgets.jsonl`. Sheet Excel: `ngan_sach_token`.

**Bảng 11.** Tỷ lệ câu cạn ngân sách %, 500 câu GSM8K.

| Phương pháp | 512 | 768 | 1.024 | 1.536 | 2.048 | 3.072 | 4.096 | 8.192 | 16.384 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard (sinh tự do) | 59,4 | 43,2 | 28,0 | 15,2 | 11,8 | 11,0 | 10,6 | 10,6 | 10,6 |
| RPDI-EE gốc (W=512, λ=2,0; Wait) | 59,6 | 43,2 | 28,2 | 15,0 | 11,8 | 11,0 | 10,2 | 10,0 | 10,0 |
| RPDI-EE gốc (W=512, λ=2,0; xuống dòng) | 59,6 | 43,0 | 28,8 | 15,2 | 11,2 | 10,2 | 9,6 | 9,6 | 9,6 |
| RPDI-EE (W=16, λ=1,5) | 51,8 | 18,4 | 7,4 | 4,2 | 3,4 | 3,4 | 3,4 | 3,4 | 3,4 |
| Cắt cứng N=100 | 52,0 | 19,4 | 6,2 | 2,2 | 1,6 | 1,6 | 1,6 | 1,6 | 1,6 |
| Cắt cứng N=130 | 50,2 | 17,8 | 5,2 | 3,2 | 2,8 | 2,4 | 2,4 | 2,4 | 2,4 |
| Dừng ngẫu nhiên | 53,4 | 18,6 | 8,0 | 4,2 | 3,4 | 3,0 | 3,0 | 3,0 | 3,0 |
| Dừng ngẫu nhiên khớp tỷ lệ | 50,2 | 18,2 | 7,6 | 4,2 | 3,6 | 3,4 | 3,4 | 3,4 | 3,4 |

Nguồn: `results/gsm8k_500/budgets.jsonl, results/gsm8k_500_controls/budgets.jsonl`. Sheet Excel: `ngan_sach_can`.

![Hình 7. Accuracy theo ngân sách (trái) và theo số token sinh trung bình (phải), 500 câu GSM8K, greedy. Đường chấm: Standard ở 16.384 token. File `h07_accuracy_theo_ngan_sach.png`](hinh/h07_accuracy_theo_ngan_sach.png)

**Bảng 12.** So sánh theo cặp trên 500 câu GSM8K (bootstrap 10.000 lần; Holm trên 8 phép so với đối chứng).

| Phương pháp xét | Tham chiếu | Δ (điểm) | KTC 95% | Chỉ xét đúng / chỉ tham chiếu đúng | p McNemar | p Holm | Tỷ số token | Kết luận |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RPDI-EE (W=16, λ=1,5) @768 | Standard (sinh tự do) @768 | +21,0 | [+16,8; +25,2] | 121 / 16 | 3,9×10^−21 | – | 0,90 | hơn |
| RPDI-EE (W=16, λ=1,5) @1024 | Standard (sinh tự do) @1024 | +16,0 | [+12,2; +20,0] | 94 / 14 | 1,0×10^−15 | – | 0,83 | hơn |
| RPDI-EE (W=16, λ=1,5) @768 | Standard (sinh tự do) @16384 | −3,6 | [−7,0; −0,2] | 28 / 46 | 0,047 | – | 0,22 | kém hơn |
| RPDI-EE (W=16, λ=1,5) @1024 | Standard (sinh tự do) @16384 | +0,8 | [−2,2; +3,8] | 32 / 28 | 0,699 | – | 0,23 | không kém hơn (δ=3) |
| RPDI-EE (W=16, λ=1,5) @16384 | Standard (sinh tự do) @16384 | +1,8 | [−1,0; +4,6] | 31 / 22 | 0,272 | – | 0,46 | không kém hơn (δ=3) |
| RPDI-EE (W=16, λ=1,5) @768 | Cắt cứng N=100 @768 | +1,8 | [−1,6; +5,2] | 45 / 36 | 0,374 | 1,00 | 1,01 | không kém hơn (δ=3) |
| RPDI-EE (W=16, λ=1,5) @768 | Cắt cứng N=130 @768 | +3,8 | [+0,4; +7,2] | 47 / 28 | 0,037 | 0,30 | 1,02 | chưa kết luận (mất ý nghĩa sau Holm) |
| RPDI-EE (W=16, λ=1,5) @768 | Dừng ngẫu nhiên @768 | +2,8 | [−0,4; +6,2] | 45 / 31 | 0,135 | 0,81 | 1,00 | không kém hơn (δ=3) |
| RPDI-EE (W=16, λ=1,5) @768 | Dừng ngẫu nhiên khớp tỷ lệ @768 | +2,2 | [−0,8; +5,2] | 36 / 25 | 0,200 | 1,00 | 1,00 | không kém hơn (δ=3) |
| RPDI-EE (W=16, λ=1,5) @1024 | Cắt cứng N=100 @1024 | +0,6 | [−2,4; +3,8] | 34 / 31 | 0,804 | 1,00 | 1,01 | không kém hơn (δ=3) |
| RPDI-EE (W=16, λ=1,5) @1024 | Cắt cứng N=130 @1024 | +2,8 | [−0,2; +5,8] | 37 / 23 | 0,092 | 0,65 | 1,03 | không kém hơn (δ=3) |
| RPDI-EE (W=16, λ=1,5) @1024 | Dừng ngẫu nhiên @1024 | +2,0 | [−1,0; +5,0] | 35 / 25 | 0,245 | 1,00 | 1,00 | không kém hơn (δ=3) |
| RPDI-EE (W=16, λ=1,5) @1024 | Dừng ngẫu nhiên khớp tỷ lệ @1024 | +1,8 | [−0,8; +4,4] | 28 / 19 | 0,243 | 1,00 | 1,00 | không kém hơn (δ=3) |
| Cắt cứng N=100 @1024 | Standard (sinh tự do) @16384 | +0,2 | [−3,4; +3,8] | 41 / 40 | 1,000 | – | 0,23 | chưa kết luận |

Nguồn: `results/gsm8k_500/budgets.jsonl, results/gsm8k_500_controls/budgets.jsonl`. Sheet Excel: `so_sanh_500`.

![Hình 8. Số token trung bình của pha suy nghĩ và pha trả lời. File `h08_phan_bo_token_hai_pha.png`](hinh/h08_phan_bo_token_hai_pha.png)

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

**Bảng 13.** Giá trị RPDI lớn nhất trên mọi vị trí của chuỗi suy nghĩ Standard (500 câu GSM8K), không xét điều kiện biên.

| W | Số chuỗi ≥ W token | Lớn nhất | Số chuỗi có max > 1,3 | > 1,5 | > 2,0 |
| --- | --- | --- | --- | --- | --- |
| 512 | 228 | 1,58 | 34 | 1 | 0 |
| 256 | 262 | 2,01 | 127 | 51 | 1 |
| 128 | 412 | 2,61 | 208 | 147 | 25 |

Nguồn: `results/gsm8k_500/deep_dive.json`. Sheet Excel: `max_rpdi`.

Lý do: chuỗi suy nghĩ của Standard có trung vị 294 token (tứ phân vị 147 và 860), chưa tới một nửa đạt 512 token. Ngay cả khi bỏ điều kiện biên, RPDI lớn nhất với W = 512 chỉ là 1,58. Kết quả này **không** chứng minh phương pháp gốc thất bại nói chung; nó cho thấy W và λ phải chọn theo độ dài chuỗi của bài toán.

#### 6.6. Hành vi dừng, phân tích lỗi và vòng lặp

**Bảng 14.** Phân bố bước dừng (token suy nghĩ trước khi dừng) và độ dài pha trả lời sau khi dừng, ngân sách 16.384.

| Thí nghiệm | Phương pháp | Tỷ lệ dừng % | P10 | P25 | Trung vị | P75 | P90 | Trung vị token trả lời |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K greedy | RPDI-EE (W=16, λ=1,5) | 61,0 | 56 | 75 | 100 | 141 | 221 | 500 |
| GSM8K greedy | Cắt cứng N=100 | 93,2 | 100 | 100 | 100 | 100 | 100 | 450 |
| GSM8K greedy | Cắt cứng N=130 | 81,0 | 130 | 130 | 130 | 130 | 130 | 450 |
| GSM8K greedy | Dừng ngẫu nhiên | 81,8 | 61 | 75 | 102 | 139 | 188 | 459 |
| GSM8K greedy | Dừng ngẫu nhiên khớp tỷ lệ | 58,6 | 65 | 86 | 111 | 146 | 214 | 497 |
| GSM8K sampling s0 | RPDI-EE (W=16, λ=1,5) | 65,4 | 60 | 76 | 101 | 148 | 223 | 518 |
| GSM8K sampling s0 | Cắt cứng N=100 | 94,2 | 100 | 100 | 100 | 100 | 100 | 460 |
| MATH500 greedy | RPDI-EE (W=16, λ=1,5) | 98,8 | 44 | 54 | 70 | 95 | 127 | 1394 |
| MATH500 greedy | Cắt cứng N=100 | 99,6 | 100 | 100 | 100 | 100 | 100 | 1249 |
| MATH500 sampling s0 | RPDI-EE (W=16, λ=1,5) | 98,4 | 47 | 55 | 73 | 100 | 146 | 1562 |
| MATH500 sampling s0 | Cắt cứng N=100 | 99,8 | 100 | 100 | 100 | 100 | 100 | 1328 |

Nguồn: `results/*/budgets.jsonl`. Sheet Excel: `buoc_dung`.

![Hình 9. Phân bố bước dừng của RPDI-EE trên GSM8K và MATH500 (greedy). File `h09_phan_bo_buoc_dung.png`](hinh/h09_phan_bo_buoc_dung.png)

**Các câu RPDI-EE sai trong khi Standard ở 16.384 token đúng** (nguồn: bài báo, Bảng 7; trong ngoặc là số câu thành đúng khi RPDI-EE có đủ 16.384 token):

| Loại | Ngân sách 768 | Ngân sách 1.024 |
|---|---|---|
| Đã dừng, lời giải bị ngân sách cắt | 32 (22) | 11 (7) |
| Đã dừng, viết xong lời giải nhưng sai | 12 (0) | 17 (0) |
| Không dừng, bị ngân sách cắt | 2 (2) | 0 |
| Tổng số câu mất | 46 | 28 |
| Chiều ngược lại: RPDI-EE đúng, Standard sai | 28 | 32 |

Ở 768 token, lỗi chủ yếu là lời giải bị cắt *sau khi* đã dừng: pha trả lời có trung vị khoảng 500 token vì mô hình tiếp tục suy luận ngay trong lời giải. Đây là cơ sở cho hướng phát triển "giới hạn pha trả lời".

**Bảng 15.** Lượt Standard dùng hết 16.384 token mà không đóng khối suy nghĩ, và số câu đúng của từng phương pháp trên đúng các câu đó.

| Thí nghiệm | n | Chạm trần 16k | Không đóng </think> | Tỷ lệ % | Tỷ trọng token của Standard % | Standard đúng | RPDI-EE đúng | Cắt cứng đúng |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K greedy | 500 | 53 | 53 | 10,6 | 73,0 | 16/53 | 33/53 | 32/53 |
| GSM8K sampling s0 | 500 | 3 | 3 | 0,6 | 8,4 | 0/3 | 1/3 | 1/3 |
| GSM8K sampling s1 | 500 | 5 | 5 | 1,0 | 12,4 | 1/5 | 3/5 | 3/5 |
| GSM8K sampling s2 | 500 | 8 | 8 | 1,6 | 18,7 | 0/8 | 4/8 | 4/8 |
| MATH500 greedy | 500 | 145 | 144 | 28,8 | 74,7 | 1/144 | 52/144 | 50/144 |
| MATH500 sampling s0 | 500 | 37 | 35 | 7,0 | 24,5 | 0/35 | 13/35 | 12/35 |

Nguồn: `results/*/budgets.jsonl`. Sheet Excel: `vong_lap`.

Đọc bảng vòng lặp: khi greedy trên GSM8K, 10,6% số câu chiếm 73% tổng token của Standard. Phần lớn token tiết kiệm được ở ngân sách dài đến từ việc phá vòng lặp, và cắt cứng phá vòng lặp tốt ngang RPDI-EE (32 so với 33 câu đúng trên 53). Ví dụ output thật cho mục này nằm trong `vi_du_dinh_tinh.md`.

#### 6.7. Giải mã có lấy mẫu trên GSM8K

**Bảng 16.** GSM8K có sampling (T=0,6; top-p=0,95): accuracy % trung bình ± độ lệch chuẩn của 3 seed.

| Phương pháp | 512 | 768 | 1.024 | 1.536 | 2.048 | 3.072 | 4.096 | 8.192 | 16.384 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Standard (sinh tự do) | 41,5 ± 2,0 | 52,9 ± 1,9 | 61,4 ± 0,2 | 73,3 ± 1,5 | 77,9 ± 1,1 | 80,9 ± 0,6 | 81,9 ± 0,6 | 83,0 ± 0,6 | 83,1 ± 0,6 |
| RPDI-EE (W=16, λ=1,5) | 52,3 ± 1,3 | 73,0 ± 1,1 | 78,4 ± 2,3 | 80,0 ± 1,8 | 80,3 ± 1,8 | 80,7 ± 1,8 | 80,9 ± 1,9 | 81,3 ± 1,4 | 81,2 ± 1,5 |
| Cắt cứng N=100 | 51,8 ± 0,9 | 72,0 ± 1,0 | 77,1 ± 0,9 | 78,2 ± 1,1 | 78,9 ± 1,1 | 79,3 ± 1,3 | 79,4 ± 1,4 | 79,5 ± 1,3 | 79,5 ± 1,3 |

Nguồn: `results/gsm8k_500_sampling_s{0,1,2}/budgets.jsonl`. Sheet Excel: `sampling_acc`.

**Bảng 17.** GSM8K có sampling, gộp 3 seed: so sánh theo cặp (bootstrap theo câu hỏi).

| Phương pháp xét | Tham chiếu | Δ (điểm) | KTC 95% | KTC 90% | Δ từng seed | Kết luận |
| --- | --- | --- | --- | --- | --- | --- |
| RPDI-EE (W=16, λ=1,5) @768 | Standard (sinh tự do) @768 | +20,1 | [+17,1; +23,1] | [+17,6; +22,6] | +21,0 / +16,8 / +22,6 | hơn |
| RPDI-EE (W=16, λ=1,5) @1024 | Standard (sinh tự do) @1024 | +17,0 | [+14,3; +19,7] | [+14,7; +19,3] | +16,8 / +15,0 / +19,2 | hơn |
| Cắt cứng N=100 @768 | RPDI-EE (W=16, λ=1,5) @768 | −1,0 | [−3,3; +1,3] | [−2,9; +0,9] | −2,2 / +0,2 / −1,0 | tương đương (δ=3) |
| Cắt cứng N=100 @1024 | RPDI-EE (W=16, λ=1,5) @1024 | −1,3 | [−3,1; +0,5] | [−2,9; +0,2] | −2,0 / +1,8 / −3,8 | tương đương (δ=3) |
| RPDI-EE (W=16, λ=1,5) @1024 | Standard (sinh tự do) @16384 | −4,7 | [−6,5; −2,9] | [−6,2; −3,1] | −4,2 / −7,0 / −2,8 | kém hơn |
| RPDI-EE (W=16, λ=1,5) @2048 | Standard (sinh tự do) @16384 | −2,8 | [−4,4; −1,2] | [−4,1; −1,4] | −2,0 / −4,8 / −1,6 | kém hơn |
| RPDI-EE (W=16, λ=1,5) @16384 | Standard (sinh tự do) @16384 | −1,9 | [−3,4; −0,3] | [−3,1; −0,6] | −1,0 / −3,6 / −1,0 | kém hơn |

Nguồn: `results/gsm8k_500_sampling_s{0,1,2}/budgets.jsonl`. Sheet Excel: `sampling_so_sanh`.

![Hình 10. GSM8K có lấy mẫu, trung bình 3 seed. Vùng mờ: ± một độ lệch chuẩn giữa các seed. File `h10_gsm8k_sampling_3_seed.png`](hinh/h10_gsm8k_sampling_3_seed.png)

- Lợi ích ở ngân sách hẹp giữ nguyên: +20,1 điểm ở 768 và +17,0 ở 1.024, cả ba seed cùng chiều.
- Cắt cứng N = 100 *tương đương* RPDI-EE trong ±3 điểm (KTC 90% nằm trọn trong biên).
- Kết luận "không kém hơn 16.384 token" **không còn đúng**: −4,7 điểm [−6,5; −2,9]. Lý do hợp lý: sampling gần như xóa vòng lặp nên Standard ở ngân sách dài mạnh lên (79,2 → 83,1).

#### 6.8. MATH500

**Bảng 18.** MATH500 greedy: accuracy % theo ngân sách (500 bài).

| Phương pháp | 1.024 | 1.536 | 2.048 | 3.072 | 4.096 | 8.192 | 16.384 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Standard (sinh tự do) | 10,2 | 29,2 | 41,4 | 56,0 | 60,4 | 64,4 | 65,2 |
| RPDI-EE (W=16, λ=1,5) | 41,8 | 53,8 | 59,2 | 64,6 | 67,0 | 69,4 | 69,6 |
| Cắt cứng N=100 | 41,8 | 52,8 | 56,6 | 60,8 | 62,6 | 65,4 | 65,8 |

Nguồn: `results/math500_16k/budgets.jsonl`. Sheet Excel: `math_greedy`.

**Bảng 19.** MATH500 có sampling, seed 0: accuracy % theo ngân sách (500 bài).

| Phương pháp | 1.024 | 1.536 | 2.048 | 3.072 | 4.096 | 8.192 | 16.384 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Standard (sinh tự do) | 5,6 | 23,4 | 37,4 | 54,8 | 61,8 | 72,2 | 79,4 |
| RPDI-EE (W=16, λ=1,5) | 37,2 | 51,2 | 57,0 | 64,0 | 68,2 | 73,2 | 77,2 |
| Cắt cứng N=100 | 36,6 | 49,8 | 55,0 | 60,2 | 62,8 | 70,4 | 73,2 |

Nguồn: `results/math500_sampling_s0/budgets.jsonl`. Sheet Excel: `math_sampling`.

![Hình 11. MATH500: accuracy theo ngân sách với hai cách giải mã. File `h11_math500_theo_ngan_sach.png`](hinh/h11_math500_theo_ngan_sach.png)

**Bảng 20.** MATH500 greedy: RPDI-EE so với Standard.

| Phương pháp xét | Tham chiếu | Δ (điểm) | KTC 95% | Chỉ xét đúng / chỉ tham chiếu đúng | p McNemar | Tỷ số token | Kết luận |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RPDI-EE (W=16, λ=1,5) @1024 | Standard (sinh tự do) @1024 | +31,6 | [+27,4; +35,8] | 162 / 4 | 6,7×10^−43 | 0,91 | hơn |
| RPDI-EE (W=16, λ=1,5) @2048 | Standard (sinh tự do) @2048 | +17,8 | [+14,0; +21,8] | 101 / 12 | 1,1×10^−18 | 0,82 | hơn |
| RPDI-EE (W=16, λ=1,5) @4096 | Standard (sinh tự do) @4096 | +6,6 | [+2,6; +10,6] | 67 / 34 | 0,001 | 0,78 | hơn |
| RPDI-EE (W=16, λ=1,5) @8192 | Standard (sinh tự do) @8192 | +5,0 | [+1,2; +8,6] | 57 / 32 | 0,011 | 0,76 | hơn |
| RPDI-EE (W=16, λ=1,5) @4096 | Standard (sinh tự do) @16384 | +1,8 | [−2,0; +5,6] | 52 / 43 | 0,412 | 0,32 | không kém hơn (δ=3) |
| RPDI-EE (W=16, λ=1,5) @8192 | Standard (sinh tự do) @16384 | +4,2 | [+0,4; +8,0] | 56 / 35 | 0,035 | 0,47 | hơn |
| RPDI-EE (W=16, λ=1,5) @16384 | Standard (sinh tự do) @16384 | +4,4 | [+0,6; +8,0] | 56 / 34 | 0,026 | 0,74 | hơn |

Nguồn: `results/math500_16k`. Sheet Excel: `math_so_sanh_greedy`.

**Bảng 21.** MATH500 có sampling (seed 0): RPDI-EE so với Standard.

| Phương pháp xét | Tham chiếu | Δ (điểm) | KTC 95% | Chỉ xét đúng / chỉ tham chiếu đúng | p McNemar | Tỷ số token | Kết luận |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RPDI-EE (W=16, λ=1,5) @1024 | Standard (sinh tự do) @1024 | +31,6 | [+27,4; +35,8] | 161 / 3 | 6,3×10^−44 | 0,91 | hơn |
| RPDI-EE (W=16, λ=1,5) @2048 | Standard (sinh tự do) @2048 | +19,6 | [+15,2; +24,0] | 120 / 22 | 1,6×10^−17 | 0,81 | hơn |
| RPDI-EE (W=16, λ=1,5) @4096 | Standard (sinh tự do) @4096 | +6,4 | [+2,8; +10,0] | 60 / 28 | 8,5×10^−4 | 0,77 | hơn |
| RPDI-EE (W=16, λ=1,5) @8192 | Standard (sinh tự do) @8192 | +1,0 | [−2,4; +4,4] | 41 / 36 | 0,649 | 0,76 | không kém hơn (δ=3) |
| RPDI-EE (W=16, λ=1,5) @4096 | Standard (sinh tự do) @16384 | −11,2 | [−14,8; −7,8] | 17 / 73 | 1,9×10^−9 | 0,44 | kém hơn |
| RPDI-EE (W=16, λ=1,5) @8192 | Standard (sinh tự do) @16384 | −6,2 | [−9,6; −2,8] | 23 / 54 | 5,4×10^−4 | 0,60 | kém hơn |
| RPDI-EE (W=16, λ=1,5) @16384 | Standard (sinh tự do) @16384 | −2,2 | [−5,4; +1,0] | 28 / 39 | 0,222 | 0,78 | chưa kết luận |

Nguồn: `results/math500_sampling_s0`. Sheet Excel: `math_so_sanh_sampling`.

**Bảng 22.** MATH500: RPDI-EE so với cắt cứng N=100 (Δ dương: RPDI-EE cao hơn; Holm trong từng chế độ giải mã).

| Giải mã | Ngân sách | Δ (điểm) | KTC 95% | Chỉ RPDI đúng / chỉ cắt cứng đúng | p McNemar | p Holm |
| --- | --- | --- | --- | --- | --- | --- |
| greedy | 2048 | +2,6 | [−1,2; +6,6] | 53 / 40 | 0,213 | 0,213 |
| greedy | 4096 | +4,4 | [+0,6; +8,2] | 58 / 36 | 0,030 | 0,119 |
| greedy | 8192 | +4,0 | [+0,2; +7,8] | 59 / 39 | 0,054 | 0,163 |
| greedy | 16384 | +3,8 | [−0,2; +7,6] | 59 / 40 | 0,070 | 0,163 |
| sampling | 2048 | +2,0 | [−1,8; +5,8] | 52 / 42 | 0,353 | 0,353 |
| sampling | 4096 | +5,4 | [+1,6; +9,2] | 59 / 32 | 0,006 | 0,024 |
| sampling | 8192 | +2,8 | [−0,8; +6,6] | 52 / 38 | 0,170 | 0,340 |
| sampling | 16384 | +4,0 | [+0,4; +7,6] | 51 / 31 | 0,035 | 0,106 |

Nguồn: `results/math500_16k, results/math500_sampling_s0`. Sheet Excel: `math_entropy_vs_cat`.

**Bảng 23.** MATH500 theo cấp độ khó, ngân sách 4.096 token: accuracy %.

| Cấp độ khó | n | Standard (greedy) | RPDI-EE (greedy) | Cắt cứng (greedy) | Standard (sampling) | RPDI-EE (sampling) | Cắt cứng (sampling) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 43 | 88,4 | 88,4 | 81,4 | 83,7 | 88,4 | 86,0 |
| 2 | 90 | 72,2 | 83,3 | 80,0 | 80,0 | 83,3 | 77,8 |
| 3 | 105 | 70,5 | 77,1 | 70,5 | 71,4 | 76,2 | 71,4 |
| 4 | 128 | 58,6 | 63,3 | 57,0 | 63,3 | 68,8 | 62,5 |
| 5 | 134 | 37,3 | 44,8 | 44,0 | 33,6 | 44,8 | 38,8 |

Nguồn: `results/math500_16k, results/math500_sampling_s0; common/data/math500_test.json`. Sheet Excel: `math_level`.

**Bảng 24.** MATH500 theo chủ đề, ngân sách 4.096 token: accuracy %.

| Chủ đề | n | Standard (greedy) | RPDI-EE (greedy) | Cắt cứng (greedy) | Standard (sampling) | RPDI-EE (sampling) | Cắt cứng (sampling) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Algebra | 124 | 80,6 | 87,1 | 79,8 | 81,5 | 87,9 | 80,6 |
| Counting & Probability | 38 | 50,0 | 65,8 | 60,5 | 65,8 | 63,2 | 68,4 |
| Geometry | 41 | 46,3 | 51,2 | 41,5 | 46,3 | 53,7 | 43,9 |
| Intermediate Algebra | 97 | 38,1 | 47,4 | 44,3 | 38,1 | 45,4 | 46,4 |
| Number Theory | 62 | 64,5 | 77,4 | 71,0 | 69,4 | 79,0 | 71,0 |
| Prealgebra | 82 | 73,2 | 72,0 | 73,2 | 73,2 | 75,6 | 69,5 |
| Precalculus | 56 | 48,2 | 50,0 | 48,2 | 42,9 | 55,4 | 42,9 |

Nguồn: `results/math500_16k, results/math500_sampling_s0; common/data/math500_test.json`. Sheet Excel: `math_subject`.

![Hình 12. MATH500 theo cấp độ khó, ngân sách 4.096 token. File `h12_math500_theo_cap_do.png`](hinh/h12_math500_theo_cap_do.png)

**Bảng 25.** MATH500 greedy: số token sinh trung bình.

| Phương pháp | 1.024 | 1.536 | 2.048 | 3.072 | 4.096 | 8.192 | 16.384 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Standard (sinh tự do) | 1004 | 1412 | 1730 | 2211 | 2599 | 3921 | 6315 |
| RPDI-EE (W=16, λ=1,5) | 910 | 1191 | 1413 | 1757 | 2038 | 2963 | 4669 |
| Cắt cứng N=100 | 900 | 1167 | 1372 | 1695 | 1973 | 2911 | 4635 |

Nguồn: `results/math500_16k/budgets.jsonl`. Sheet Excel: `math_token`.

**Bảng 26.** MATH500 có sampling: số token sinh trung bình.

| Phương pháp | 1.024 | 1.536 | 2.048 | 3.072 | 4.096 | 8.192 | 16.384 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Standard (sinh tự do) | 1009 | 1442 | 1789 | 2301 | 2682 | 3723 | 4677 |
| RPDI-EE (W=16, λ=1,5) | 916 | 1219 | 1452 | 1802 | 2074 | 2816 | 3666 |
| Cắt cứng N=100 | 917 | 1202 | 1417 | 1762 | 2043 | 2824 | 3660 |

Nguồn: `results/math500_sampling_s0/budgets.jsonl`. Sheet Excel: `math_token_s`.

Cách đọc:

- Ở 1.024 token, RPDI-EE tăng 31,6 điểm với cả hai cách giải mã. Greedy: ở 4.096 token không kém hơn Standard 16.384 với 32% số token. Sampling: kém 11,2 điểm, nên kết luận này cũng chỉ đúng với greedy.
- RPDI-EE cao hơn cắt cứng ở cả 8 phép so từ 2.048 token trở lên. Sau Holm chỉ còn sampling ở 4.096 token (p = 0,024). Các mức ngân sách dùng chung một lần sinh nên 8 phép so này không độc lập.
- **Điểm yếu phải nêu:** trên MATH500, RPDI-EE dừng ở trung vị 70 token, còn cắt cứng dừng ở 100. Khác biệt vì vậy có thể do *dừng sớm hơn*, chưa chắc do tín hiệu entropy. Muốn tách bạch cần chạy cắt cứng N = 70 và ngẫu nhiên khớp tỷ lệ trên MATH500; hai đối chứng này **chưa có**.
- Các nhóm theo chủ đề chỉ có 38 đến 124 bài, chỉ dùng để mô tả, không kiểm định.
- W và λ giữ nguyên từ GSM8K, không chỉnh lại trên MATH500.

![Hình 13. Tổng hợp các chênh lệch chính. Hình này hợp làm hình kết của Chương 6 hoặc mở đầu Chương 8. File `h16_tong_hop_chenh_lech.png`](hinh/h16_tong_hop_chenh_lech.png)

### D.7. Chương 7: RLVR, thiết kế và chạy thử (8 trang)

> **Phương pháp 2 chưa có thực nghiệm hoàn chỉnh và không có trong bài báo.** Dữ liệu dưới đây đến từ một lần huấn luyện thử (24/10/2026, dừng ở checkpoint-300 trên kế hoạch 400 bước) và một lần đánh giá dở dang. Mục 7.1 và 7.2 được dùng để mô tả lần chạy thử, kèm câu "một lần chạy, một seed, chưa hoàn thành". Các bảng và hình ghi "SƠ BỘ" ở mục 7.3 là **thông tin nội bộ, không đưa vào report** nếu chưa chạy đủ 200 câu.

#### 7.1. Diễn biến huấn luyện (4 trang)

**Bảng 27.** Nhật ký huấn luyện GRPO (run1), trung bình các bản ghi trong từng khoảng bước.

| Bước | Số bản ghi | Tỷ lệ bị cắt % | Độ dài TB (token) | Thưởng đúng (0–2) | Thưởng định dạng (0–1,25) | Tổng thưởng (0–3,25) | Entropy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5–50 | 10 | 56,0 | 619,3 | 0,84 | 0,68 | 1,52 | 0,33 |
| 55–100 | 10 | 28,5 | 534,1 | 1,18 | 0,98 | 2,16 | 0,24 |
| 105–150 | 10 | 7,0 | 482,2 | 1,54 | 1,21 | 2,75 | 0,19 |
| 155–200 | 10 | 6,5 | 466,8 | 1,58 | 1,20 | 2,78 | 0,18 |
| 205–250 | 10 | 2,5 | 430,3 | 1,65 | 1,25 | 2,90 | 0,16 |
| 255–300 | 10 | 4,5 | 428,9 | 1,65 | 1,23 | 2,88 | 0,17 |
| 305–310 | 2 | 5,0 | 439,7 | 1,75 | 1,21 | 2,96 | 0,16 |

Nguồn: `report/grpo_run1/train_log.jsonl`. Sheet Excel: `grpo_log`.

![Hình 14. Diễn biến huấn luyện GRPO (run1). File `h13_duong_huan_luyen_grpo.png`](hinh/h13_duong_huan_luyen_grpo.png)

Tỷ lệ lời giải bị cắt giảm từ 56% ở 50 bước đầu xuống khoảng 4,5% ở bước 255 đến 300; độ dài trung bình từ 619 xuống 429 token; phần thưởng đúng tăng từ 0,84 lên 1,65 (tương ứng 42% và 83% lời giải huấn luyện đúng). Phần lớn thay đổi xảy ra trong khoảng 100 đến 150 bước đầu.

Lưu ý kỹ thuật: mỗi bản ghi chỉ là trung bình của 20 lời giải từ 5 câu hỏi nên rất nhiễu; và `train_log.jsonl` có 2 dòng cuối (bước 5 và 10) thuộc một lần khởi động lại, đã được loại. Accuracy trong nhật ký đo trên câu huấn luyện với sampling, *không so* được với accuracy đánh giá.

#### 7.2. Tín hiệu RPDI thay đổi thế nào khi huấn luyện (2 trang)

**Bảng 28.** Probe RPDI trong lúc huấn luyện (8 câu validation cố định, greedy, 768 token).

| Bước | Accuracy % | Tổng token TB | Token suy nghĩ TB | Đóng </think> % | Entropy pha suy nghĩ | RPDI lớn nhất TB | Tỷ lệ dừng mô phỏng % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 50,0 | 636 | 437 | 87,5 | 0,423 | 2,28 | 75,0 |
| 50 | 75,0 | 583 | 275 | 100,0 | 0,324 | 1,74 | 37,5 |
| 100 | 75,0 | 480 | 159 | 100,0 | 0,285 | 1,38 | 25,0 |
| 150 | 62,5 | 473 | 148 | 100,0 | 0,283 | 1,38 | 37,5 |
| 200 | 62,5 | 475 | 148 | 100,0 | 0,281 | 1,39 | 37,5 |
| 250 | 62,5 | 474 | 148 | 100,0 | 0,281 | 1,39 | 37,5 |
| 300 | 62,5 | 473 | 154 | 100,0 | 0,278 | 1,36 | 25,0 |

Nguồn: `report/grpo_run1/rpdi_probe.jsonl`. Sheet Excel: `grpo_probe`.

![Hình 15. Probe trên 8 câu validation trong lúc huấn luyện. File `h14_probe_rpdi_khi_huan_luyen.png`](hinh/h14_probe_rpdi_khi_huan_luyen.png)

Entropy pha suy nghĩ giảm từ 0,42 xuống 0,28 và RPDI lớn nhất trung bình từ 2,28 xuống 1,36, tức xuống dưới ngưỡng λ = 1,5. Hệ quả dự đoán: sau GRPO, RPDI-EE sẽ ít kích hoạt hơn. Kết quả sơ bộ ở mục sau khớp với dự đoán này. Probe chỉ có 8 câu nên accuracy của nó không có ý nghĩa thống kê.

#### 7.3. Đánh giá 4 kịch bản (2 trang)

Trong report chỉ viết *thiết kế* đánh giá (hình h01, 4 kịch bản, cùng tập câu, cùng kiểm định cặp) và nói rõ chưa thực hiện đầy đủ. Số liệu dở dang bên dưới chỉ để nhóm quyết định có nên chạy tiếp hay không.

**Bảng 29.** SƠ BỘ, CHƯA ĐỦ MẪU: mô hình gốc và mô hình sau GRPO trên 45 câu chung (id 100–144), 768 token.

| Mô hình | Phương pháp | Số câu đúng | Accuracy % | KTC 95% | Token suy nghĩ TB | Tổng token TB | Cạn ngân sách % | Tỷ lệ dừng % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gốc | Standard | 24 | 53,3 | [39,1; 67,1] | 492,5 | 616,8 | 46,7 | 0,0 |
| Gốc | RPDI-EE (W=16, λ=1,5) | 34 | 75,6 | [61,3; 85,8] | 116,1 | 569,6 | 26,7 | 73,3 |
| Gốc | Cắt cứng N=130 | 31 | 68,9 | [54,3; 80,5] | 125,5 | 549,0 | 28,9 | 84,4 |
| GRPO checkpoint-300 | Standard | 35 | 77,8 | [63,7; 87,5] | 168,2 | 457,4 | 2,2 | 0,0 |
| GRPO checkpoint-300 | RPDI-EE (W=16, λ=1,5) | 35 | 77,8 | [63,7; 87,5] | 144,1 | 446,7 | 4,4 | 22,2 |
| GRPO checkpoint-300 | Cắt cứng N=130 | 29 | 64,4 | [49,8; 76,8] | 120,3 | 440,4 | 8,9 | 60,0 |

Nguồn: `results/eval_run1_checkpoint-300/, results/rpdi_results/controls_*.jsonl`. Sheet Excel: `rlvr_45`.

![Hình 16. SƠ BỘ: mô hình gốc và mô hình sau GRPO trên 45 câu có đủ ba phương pháp. File `h15_so_bo_grpo_45_cau.png`](hinh/h15_so_bo_grpo_45_cau.png)

**Bảng 30.** SƠ BỘ, CHƯA ĐỦ MẪU: mô hình gốc và mô hình sau GRPO trên 129 câu chung (id 100–228), 768 token.

| Mô hình | Phương pháp | Số câu đúng | Accuracy % | KTC 95% | Token suy nghĩ TB | Tổng token TB | Cạn ngân sách % | Tỷ lệ dừng % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gốc | Standard | 72 | 55,8 | [47,2; 64,1] | 489,5 | 622,5 | 49,6 | 0,0 |
| Gốc | RPDI-EE (W=16, λ=1,5) | 93 | 72,1 | [63,8; 79,1] | 135,6 | 572,1 | 27,1 | 69,8 |
| Gốc | Cắt cứng N=130 | 92 | 71,3 | [63,0; 78,4] | 126,0 | 554,0 | 31,0 | 84,5 |
| GRPO checkpoint-300 | RPDI-EE (W=16, λ=1,5) | 94 | 72,9 | [64,6; 79,8] | 137,8 | 426,7 | 4,7 | 28,7 |
| GRPO checkpoint-300 | Cắt cứng N=130 | 89 | 69,0 | [60,6; 76,3] | 121,2 | 437,5 | 8,5 | 65,9 |

Nguồn: `results/eval_run1_checkpoint-300/, results/rpdi_results/controls_*.jsonl`. Sheet Excel: `rlvr_129`.

**Bảng 31.** SƠ BỘ: so sánh theo cặp quanh mô hình GRPO (không hiệu chỉnh đa so sánh; mô hình gốc chạy bf16, mô hình GRPO chạy fp16).

| A | B | n | Δ A−B (điểm) | Chỉ A đúng / chỉ B đúng | p McNemar |
| --- | --- | --- | --- | --- | --- |
| GRPO + Standard | Gốc + Standard | 45 | +24,4 | 12 / 1 | 0,003 |
| GRPO + Standard | Gốc + RPDI-EE | 45 | +2,2 | 4 / 3 | 1,000 |
| GRPO + RPDI-EE | GRPO + Standard | 45 | +0,0 | 0 / 0 | 1,000 |
| GRPO + Cắt cứng | GRPO + Standard | 45 | −13,3 | 0 / 6 | 0,031 |
| GRPO + RPDI-EE | Gốc + RPDI-EE | 129 | +0,8 | 15 / 14 | 1,000 |
| GRPO + RPDI-EE | GRPO + Cắt cứng | 129 | +3,9 | 9 / 4 | 0,267 |

Nguồn: `như trên`. Sheet Excel: `rlvr_so_sanh`.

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

1. Aggarwal, P., Welleck, S.: L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning. arXiv preprint arXiv:2503.04697 (2025)
2. Chen, R., Zhang, Z., Hong, J., Kundu, S., Wang, Z.: SEAL: Steerable Reasoning Calibration of Large Language Models for Free. arXiv preprint arXiv:2504.07986 (2025)
3. Chen, X., Xu, J., Liang, T., et al.: Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs. arXiv preprint arXiv:2412.21187 (2024)
4. Cobbe, K., Kosaraju, V., Bavarian, M., et al.: Training Verifiers to Solve Math Word Problems. arXiv preprint arXiv:2110.14168 (2021)
5. Eisenstadt, R., Zimerman, I., Wolf, L.: Overclocking LLM Reasoning: Monitoring and Controlling Thinking Path Lengths in LLMs. arXiv preprint arXiv:2506.07240 (2025)
6. Fu, Y., Chen, J., Zhu, S., et al.: Efficiently Scaling LLM Reasoning with Certaindex. arXiv preprint arXiv:2412.20993 (2024)
7. Guan, W., Li, L., Liu, J., et al.: Mitigating Overthinking in Large Reasoning Language Models via Reasoning Path Deviation Monitoring. arXiv preprint arXiv:2603.14251 (2026)
8. Guo, D., Yang, D., Zhang, H., et al.: DeepSeek-R1 Incentivizes Reasoning in LLMs through Reinforcement Learning. Nature 645(8081), 633–638 (2025). https://doi.org/10.1038/s41586-025-09422-z
9. Han, T., Wang, Z., Fang, C., Zhao, S., Ma, S., Chen, Z.: Token-Budget-Aware LLM Reasoning. In: Findings of the Association for Computational Linguistics: ACL 2025, pp. 24842–24855 (2025). https://doi.org/10.18653/v1/2025.findings-acl.1274
10. Hou, B., Zhang, Y., Ji, J., et al.: ThinkPrune: Pruning Long Chain-of-Thought of LLMs via Reinforcement Learning. arXiv preprint arXiv:2504.01296 (2025)
11. Kwon, W., Li, Z., Zhuang, S., et al.: Efficient Memory Management for Large Language Model Serving with PagedAttention. In: Proceedings of the 29th Symposium on Operating Systems Principles (SOSP), pp. 611–626. ACM (2023). https://doi.org/10.1145/3600006.3613165
12. Li, G., Gao, Y., Li, Y., Wu, Y.: ThinkLess: A Training-Free Inference-Efficient Method for Reducing Reasoning Redundancy. arXiv preprint arXiv:2505.15684 (2025)
13. Li, J., Zhao, W., Zhang, Y., Gan, C.: Steering LLM Thinking with Budget Guidance. arXiv preprint arXiv:2506.13752 (2025)
14. Liu, X., Wang, L.: Answer Convergence as a Signal for Early Stopping in Reasoning. In: Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 17907–17918 (2025). https://doi.org/10.18653/v1/2025.emnlp-main.904
15. Ma, W., He, J., Snell, C., Griggs, T., Min, S., Zaharia, M.: Reasoning Models Can Be Effective Without Thinking. arXiv preprint arXiv:2504.09858 (2025)
16. McNemar, Q.: Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. Psychometrika 12(2), 153–157 (1947). https://doi.org/10.1007/BF02295996
17. Muennighoff, N., Yang, Z., Shi, W., et al.: s1: Simple Test-Time Scaling. In: Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 20286–20332 (2025). https://doi.org/10.18653/v1/2025.emnlp-main.1025
18. Pipis, C., Garg, S., Kontonis, V., Shrivastava, V., Krishnamurthy, A., Papailiopoulos, D.: Wait, Wait, Wait... Why Do Reasoning Models Loop?. arXiv preprint arXiv:2512.12895 (2025)
19. Quamar, M.A., Areeb, M.: Logit-Entropy Adaptive Stopping Heuristic for Efficient Chain-of-Thought Reasoning. arXiv preprint arXiv:2511.04654 (2025)
20. Schuirmann, D.J.: A Comparison of the Two One-Sided Tests Procedure and the Power Approach for Assessing the Equivalence of Average Bioavailability. Journal of Pharmacokinetics and Biopharmaceutics 15(6), 657–680 (1987). https://doi.org/10.1007/BF01068419
21. Su, J., Healey, J., Nakov, P., Cardie, C.: Between Underthinking and Overthinking: An Empirical Study of Reasoning Length and Correctness in LLMs. arXiv preprint arXiv:2505.00127 (2025)
22. Sui, Y., Chuang, Y.N., Wang, G., et al.: Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models. arXiv preprint arXiv:2503.16419 (2025)
23. Sun, R., Cheng, W., Li, D., Chen, H., Wang, W.: Stop When Enough: Adaptive Early-Stopping for Chain-of-Thought Reasoning. In: Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 27250–27268 (2026). https://doi.org/10.18653/v1/2026.acl-long.1256
24. Wang, C., Feng, Y., Chen, D., Chu, Z., Krishna, R., Zhou, T.: Wait, We Don't Need to "Wait"! Removing Thinking Tokens Improves Reasoning Efficiency. In: Findings of the Association for Computational Linguistics: EMNLP 2025, pp. 7459–7482 (2025). https://doi.org/10.18653/v1/2025.findings-emnlp.394
25. Wang, X., McInerney, J., Wang, L., Kallus, N.: Entropy After </Think> for reasoning model early exiting. arXiv preprint arXiv:2509.26522 (2025)
26. Wu, Y., Wang, Y., Ye, Z., Du, T., Jegelka, S., Wang, Y.: When More is Less: Understanding Chain-of-Thought Length in LLMs. arXiv preprint arXiv:2502.07266 (2025)
27. Xu, Y., Dong, H., Wang, L., Sahoo, D., Li, J., Xiong, C.: Scalable Chain of Thoughts via Elastic Reasoning. arXiv preprint arXiv:2505.05315 (2025)
28. Yang, C., Si, Q., Duan, Y., et al.: Dynamic Early Exit in Reasoning Models. arXiv preprint arXiv:2504.15895 (2025)
29. Zhang, A., Chen, Y., Pan, J., et al.: Reasoning Models Know When They're Right: Probing Hidden States for Self-Verification. arXiv preprint arXiv:2504.05419 (2025)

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
