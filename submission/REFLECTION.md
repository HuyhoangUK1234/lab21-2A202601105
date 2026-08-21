# Reflection - Lab 21

**1. Điều gì làm bạn ngạc nhiên nhất?**

Điều làm tôi ngạc nhiên nhất là base model với prompt tối ưu đã mạnh hơn rất nhiều so với prompt naive. Trước khi chạy, tôi nghĩ fine-tune sẽ là phần tạo khác biệt lớn nhất, nhưng kết quả cho thấy prompt tốt đã kéo target từ 0.0000 lên 0.6875 và format từ 0.0000 lên 1.0000. Fine-tune tiếp tục tăng target lên 0.9375, nhưng lại làm regression giảm từ 0.7500 xuống 0.6250. Vì vậy kết quả thú vị nhất không phải là model fine-tune có cải thiện hay không, mà là nó cải thiện đúng task trong khi vẫn có thể làm hỏng năng lực chung.

**2. Bạn mất nhiều thời gian nhất ở đâu? Nó có phải chỗ bạn dự đoán không?**

Tôi mất nhiều thời gian nhất ở phần chạy pipeline trên Colab và xử lý artefact sau khi runtime thay đổi. Đây không hẳn là chỗ tôi dự đoán ban đầu, vì tôi nghĩ phần khó nhất sẽ là training LoRA. Thực tế, training chạy tương đối tự động, còn phần cần cẩn thận là đảm bảo repo đúng, thư mục đúng, kết quả không bị mất sau khi Colab reset và các file `results/` được lưu lại để nộp. Ngoài ra, việc đọc verdict cũng cần chú ý vì nếu chỉ nhìn target accuracy thì rất dễ kết luận quá sớm rằng fine-tune đã thành công hoàn toàn.

**3. Trước lab này bạn tin điều gì về fine-tuning mà giờ bạn không còn tin?**

Trước lab này tôi có xu hướng nghĩ rằng nếu fine-tune làm điểm task chính tăng mạnh thì có thể xem là thành công. Sau lab, tôi không còn tin cách đánh giá đó nữa. Một bản fine-tune có thể thắng trên target nhưng vẫn fail vì regression, như lần chạy này: target tăng 0.2500 so với base model được prompt tốt, nhưng regression giảm 0.1250, vượt quá ngưỡng cho phép. Tôi cũng không còn nghĩ train loss thấp là bằng chứng đủ tốt. `attn_only` có loss thấp hơn `correct`, nhưng điều quan trọng vẫn là đo đúng target, format, regression và latency.

**4. Bạn dùng AI assistant vào việc gì trong lab? Chỗ nào nó sai?**

Tôi dùng AI assistant để đọc README, lập kế hoạch chạy Colab, hướng dẫn sửa lỗi repo/path, giải thích kết quả và hỗ trợ viết báo cáo tiếng Việt. Phần hữu ích nhất là assistant giúp hệ thống hóa lại các artefact như `verdict.json`, `runs.csv`, `baselines_frozen.json` và biến chúng thành nhận xét có cấu trúc. Chỗ dễ sai là khi hướng dẫn thao tác Git/Colab nếu tên repo cá nhân khác tên repo mà notebook hard-code; lúc đó cần kiểm tra lại đường dẫn thực tế thay vì chỉ làm theo hướng dẫn chung. Vì vậy tôi thấy AI assistant hữu ích để tăng tốc, nhưng kết quả cuối vẫn cần đối chiếu với file thật trong `results/`.

**5. Nếu ngày mai phải fine-tune cho một khách hàng thật, bước đầu tiên bạn làm là gì?**

Bước đầu tiên tôi sẽ làm không phải là train ngay, mà là thiết kế bộ đánh giá công bằng trước. Tôi sẽ tạo ít nhất ba mốc: base model với prompt đơn giản, base model với prompt được tối ưu nghiêm túc, và model fine-tune. Ngoài metric cho task chính, tôi sẽ thêm regression set để kiểm tra model có làm hỏng năng lực chung hoặc hành vi quan trọng không. Sau đó tôi mới quyết định có cần fine-tune hay chỉ cần prompt/RAG/rule-based validation. Lab này cho tôi thấy fine-tune chỉ nên deploy khi nó thắng baseline mạnh và không vượt ngưỡng regression.
