# Lab 21 - Báo cáo đánh giá Fine-tuning LLM bằng LoRA

**Họ tên**: Huỳnh Hoàng Việt  
**MSSV**: 2A202601105  
**Ngày thực hiện**: 21/08/2026  
**Tier**: `T4`  
**Base model**: `unsloth/Qwen3.5-4B`  
**GPU thực tế**: T4, khoảng 16 GB VRAM

> Báo cáo này được viết dựa trên các artefact trong `results/results/`, gồm `mask_proof.json`, `template_check.json`, `token_stats.json`, `baselines_frozen.json`, `runs.csv`, `autopsy.json` và `verdict.json`.

---

## 1. Setup

| Mục | Giá trị |
|---|---|
| Dataset | 250 ticket CSKH tiếng Việt -> JSON triage 4 trường |
| Tập train | 250 mẫu trong `data/train_seed.jsonl` |
| Tập eval target | 50 mẫu trong `data/eval_target.jsonl` |
| Tập eval regression | 15 mẫu trong `data/eval_regression.jsonl` |
| Tập holdout | 20 mẫu trong `data/holdout_secret.jsonl` |
| `max_length` | 256 |
| p95 token length | 98 |
| `MASK_MODE` | `assistant-only` |
| `max_steps` | 30 |
| Eval limit khi chạy | 8 mẫu |

Kết quả `template_check.json` cho thấy template hợp lệ: `ok = true`, có mở khối `<think>`, có nội dung body và reasoning được giữ lại an toàn để train trên trace. Điều này quan trọng vì nếu chat template làm mất khối reasoning hoặc làm sai ranh giới assistant thì phần loss mask và kết quả fine-tune sẽ không còn đáng tin.

---

## 2. Mask proof (NB1)

| Mục | Giá trị |
|---|---|
| `mask_mode` | `assistant-only` |
| `n_supervised` | 39 |
| `n_total` | 94 |
| `supervised_fraction` | 0.4149 |
| Câu trả lời nằm trong loss | `true` |
| Câu hỏi không nằm trong loss | `true` |

Đoạn được tính loss bắt đầu từ phần assistant, cụ thể là câu trả lời JSON sau khối `</think>`:

```text
</think>

{"intent": "doi_tra", "urgency": "trung_binh", "product": "balo laptop", "sentiment": "trung_tinh"}<|im_end|>
```

Kết luận cho câu hỏi lab thứ nhất: phần được tính loss đúng là phần câu trả lời của assistant. Phần system và user prompt được mask ra ngoài loss, nên model không bị huấn luyện để học lại câu hỏi của người dùng. Đây là điều kiện nền tảng để fine-tune có ý nghĩa: model học cách sinh JSON triage, không học cách sao chép ticket đầu vào.

---

## 3. Baseline và fine-tune

| Run | target | regression | format | latency (ms) | n |
|---|---:|---:|---:|---:|---:|
| (a) base + naive prompt | 0.0000 | 0.7500 | 0.0000 | 3523.5 | 8 |
| (b) base + optimized prompt | 0.6875 | 0.7500 | 1.0000 | 1010.2 | 8 |
| (c) LoRA fine-tune | 0.9375 | 0.6250 | 1.0000 | 1574.4 | 8 |

Baseline (b) mạnh hơn baseline (a) rất rõ. Prompt tối ưu giúp model sinh đúng format JSON hoàn toàn trên tập đo rút gọn, trong khi prompt naive không đạt format hợp lệ. Về target accuracy, prompt tối ưu tăng từ 0.0000 lên 0.6875. Điều này chứng minh rằng trước khi fine-tune, chỉ riêng prompt engineering đã tạo ra một baseline mạnh và bắt buộc phải được dùng làm mốc so sánh công bằng.

Bản LoRA fine-tune đạt target 0.9375, cao hơn baseline prompt tối ưu 0.2500 điểm. Tuy nhiên regression giảm từ 0.7500 xuống 0.6250. Vì vậy, nếu chỉ nhìn vào target task thì fine-tune thắng, nhưng nếu xét đầy đủ cả năng lực chung thì kết quả chưa đạt cổng hồi quy.

---

## 4. Giải phẫu các cấu hình sai

| Run | Vị trí adapter | r | Trainable params | LR | Final loss | Target | Format | Latency (ms) | VRAM GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `correct` | text-linear | 16 | 32,464,896 | 1e-4 | 0.6264 | 0.9375 | 1.0000 | 1574.4 | 12.01 |
| `attn_only` | q,v only | 283 | 32,456,704 | 1e-4 | 0.5362 | 0.9375 | 1.0000 | 961.4 | 12.02 |
| `wrong_lr` | text-linear | 16 | 32,464,896 | 1e-5 | 1.5704 | 0.0000 | 0.0000 | 5076.9 | 12.01 |
| `qlora` | text-linear | 16 | 32,464,896 | 1e-4 | 0.7058 | 0.8438 | 1.0000 | 1797.7 | 7.09 |

### 4.1. `attn_only` so với `correct`

`attn_only` được nâng rank lên `r = 283` để có số tham số trainable gần bằng `correct`, nhưng chỉ gắn adapter vào q,v attention. Trên tập target rút gọn, `attn_only` hòa với `correct` ở mức 0.9375, thậm chí final loss thấp hơn `correct` là 0.5362 so với 0.6264. Tuy nhiên kết quả này không đủ để kết luận rank là đòn bẩy duy nhất, vì hai cấu hình khác nhau ở vị trí gắn adapter. Bài học chính là rank cao không thay thế hoàn toàn được quyết định đặt adapter ở đâu; cần đo trên target và regression thay vì chỉ nhìn train loss.

### 4.2. `wrong_lr`

`wrong_lr` chỉ khác `correct` ở learning rate: dùng 1e-5 thay vì 1e-4. Kết quả cho thấy final loss cao hơn rất nhiều, 1.5704 so với 0.6264, target rơi xuống 0.0000 và format cũng 0.0000. Nếu chỉ biết đây là cùng kiến trúc LoRA mà không để ý LR, tôi có thể kết luận sai rằng LoRA hoặc data không hiệu quả. Thực tế, cấu hình học quá yếu làm model không học được mapping sang JSON triage trong số bước giới hạn.

### 4.3. `qlora`

`qlora` giảm peak VRAM từ khoảng 12.01 GB xuống 7.09 GB, tiết kiệm khoảng 4.92 GB, tương đương gần 41%. Đổi lại, target giảm từ 0.9375 xuống 0.8438 và final loss cao hơn `correct` là 0.7058. Trong lần chạy này QLoRA vẫn giữ format 1.0000, nên không phải thất bại hoàn toàn, nhưng có trả giá về chất lượng target. Số đo này ủng hộ khuyến nghị cần thận trọng khi dùng QLoRA cho dòng model này: tiết kiệm bộ nhớ rõ ràng, nhưng không miễn phí.

---

## 5. Phán quyết NB5

**Kết quả cổng hồi quy**: `FAILED`  
**target delta**: `+0.2500`  
**regression delta**: `-0.1250`  
**valid_trace_rate**: `0.0000`

Lý do fail từ `verdict.json`: năng lực chung bị regression 0.125, vượt quá ngưỡng dung sai 0.020. Đây là kết quả quan trọng nhất của lab. Fine-tune đã giúp model làm tốt hơn trên bài toán chính là triage ticket tiếng Việt, nhưng đồng thời làm giảm điểm ở nhóm câu hỏi regression. Nói cách khác, model đã chuyên biệt hóa theo task mục tiêu nhưng trả giá bằng khả năng tổng quát. Nếu chỉ báo cáo target accuracy, tôi sẽ kết luận rằng fine-tune thành công. Nhưng khi dùng thiết kế đánh giá ba baseline và cổng hồi quy, kết luận đúng hơn là: bản fine-tune này có tín hiệu tốt cho task, nhưng chưa đủ điều kiện deploy trực tiếp.

Một hướng sửa hợp lý là thêm 1-5% replay data hoặc dữ liệu giữ năng lực chung vào quá trình train, sau đó chạy lại NB5 để kiểm tra regression. Ngoài ra, vì lần chạy dùng `EVAL_LIMIT = 8`, kết quả có tính smoke/rút gọn; nếu có đủ thời gian GPU, cần chạy eval đầy đủ để có kết luận ổn định hơn.

---

## 6. Nhận xét định tính

Một số mẫu trong `qualitative.json` cho thấy fine-tune sinh đúng intent và product ở nhiều ticket, nhưng có ít nhất hai mẫu chỉ đạt `ft_score = 0.75`. Hai lỗi định tính đáng chú ý:

| # | Ticket rút gọn | Điểm FT | Dự đoán FT rút gọn | Nhận xét |
|---|---|---:|---|---|
| 1 | Bình giữ nhiệt, chưa thấy tiền | 0.75 | `intent = hoan_tien`, `urgency = trung_binh`, `product = bình giữ nhiệt` | Gần đúng nhưng thiếu/không hoàn chỉnh một trường trong output bị cắt |
| 2 | Nồi chiên không dầu, thiếu phụ kiện | 0.75 | `intent = san_pham_loi`, `urgency = trung_binh`, `product = nồi chiên không dầu` | Nhận diện intent và product tốt nhưng output chưa trọn vẹn |
| 3 | Chuột không dây, muốn trả lại | 1.00 | `intent = doi_tra`, `urgency = cao`, `product = chuột không dây` | FT xử lý tốt case đổi trả |
| 4 | Đèn bàn LED, vỡ khi nhận, gấp | 1.00 | `intent = san_pham_loi`, `urgency = cao`, `product = đèn bàn LED` | FT bắt đúng tín hiệu khẩn cấp |

Mẫu chung ở các ca chưa đạt tối đa là model đã học được khung triage chính nhưng đôi khi output bị cắt hoặc chưa hoàn thiện đủ tất cả trường. Điều này khớp với nhận xét định lượng: format tổng thể trên NB5 đạt 1.0000, nhưng target từng trường chưa tuyệt đối. Với bài toán cần JSON triage ổn định, cần kiểm tra thêm max new tokens, stop condition và hậu xử lý JSON trước khi deploy.

---

## 7. Kết luận và điều học được

Tôi chưa nên deploy trực tiếp bản fine-tune này. Lý do là mặc dù LoRA fine-tune cải thiện target accuracy từ 0.6875 lên 0.9375 so với base model đã được prompt tốt, cổng hồi quy vẫn fail vì regression giảm 0.125. Trong bối cảnh thực tế, một model CSKH không chỉ cần phân loại đúng ticket mà còn không được làm hỏng các năng lực chung như trả lời hướng dẫn phổ thông hoặc duy trì hành vi an toàn. Vì vậy, kết quả tốt trên target task là chưa đủ.

Đòn bẩy quan trọng nhất trong lab này không chỉ là fine-tune, mà là thiết kế đánh giá công bằng. Baseline prompt tối ưu đã mạnh hơn prompt naive rất nhiều, nên nếu bỏ qua baseline này thì tôi sẽ phóng đại tác dụng của fine-tune. Learning rate cũng là yếu tố rất nhạy: `wrong_lr` chỉ đổi một con số nhưng làm target và format rơi về 0.0000. QLoRA cho thấy trade-off rõ giữa VRAM và chất lượng. Mask proof cũng là điều kiện bắt buộc: nếu loss không chỉ nằm ở phần assistant thì toàn bộ kết quả train sẽ thiếu cơ sở.

Ba điều tôi học được:

1. Fine-tune chỉ đáng tin khi so với base model được prompt tử tế, không phải so với prompt yếu.
2. Train loss thấp hơn không tự động đồng nghĩa với model tốt hơn trên mục tiêu triển khai; cần target, format, regression và latency.
3. LoRA rất nhạy với learning rate và vị trí adapter; cấu hình sai có thể làm model gần như không học được gì dù pipeline vẫn chạy thành công.

Nếu có thêm 2 giờ, tôi sẽ chạy lại với eval đầy đủ thay vì `EVAL_LIMIT = 8`, thêm replay data 1-5% để giảm regression, rồi thử lại NB5. Sau đó tôi sẽ kiểm tra thêm các mẫu qualitative bị điểm 0.75 để xem lỗi đến từ nhãn, decode length, stop token hay năng lực phân loại thật sự.

---

## 8. Phụ lục

| Artefact | Vai trò |
|---|---|
| `results/results/mask_proof.json` | Chứng minh loss chỉ tính trên assistant answer |
| `results/results/template_check.json` | Kiểm tra chat template và reasoning trace |
| `results/results/token_stats.json` | Thống kê token length và đề xuất `max_length` |
| `results/results/baselines_frozen.json` | Baseline trước khi train |
| `results/results/runs.csv` | Metadata các run LoRA/QLoRA |
| `results/results/autopsy.json` | Kết quả đối chứng cấu hình sai |
| `results/results/verdict.json` | Phán quyết cuối cùng |

Các bonus như NB6 merge/hot-swap, dataset riêng, sweep rank hoặc HuggingFace Hub chưa được thực hiện trong lần chạy này.
