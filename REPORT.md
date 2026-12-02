# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603339
Link fork GitHub: https://github.com/phucnt31/K5-L2B-03339-NguyenThienPhuc-Lab-Day18-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (CPU)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả chạy `python scripts/lab.py labels`:
- Tập `test_real` (24 ảnh): tổng **110 `car`, 32 `person`**; so với nhãn gán sẵn: **giữ nguyên 141, chỉnh 0, thêm 1, xóa 2**.
- Tập `real_train` (30 ảnh): tổng **142 `car`, 12 `person`**; so với nhãn gán sẵn: **giữ nguyên 152, chỉnh 0, thêm 2, xóa 25**.

**Lỗi gán nhãn thường gặp ở nhãn gán sẵn (YOLO26x):**
- **Gán thừa nắp ca-pô xe gắn camera:** Model liên tục nhận diện nhầm phần đầu xe chứa camera ở mép dưới khung hình thành 1–2 box `car` chồng lên nhau (chiếm phần lớn trong 25 box bị xóa ở tập train, ví dụ trong `r050.jpg`, `r054.jpg`, `r064.jpg`).
- **Gán thừa mảnh cắt sát mép ảnh:** Một số box chỉ bao lấy phần rìa rất hẹp ở mép trái khung hình (ví dụ ở `r026.jpg` và `r027.jpg`) nên đã bị xóa.
- **Bỏ sót vật nhỏ, bị che hoặc trong bóng râm:** Cần thêm thủ công `person` bị che một phần cạnh nhóm người ở `r011.jpg`, `person` trên vỉa hè ở `r058.jpg`, và `car` đỗ dưới bóng cây bên phải ở `r064.jpg`.

**Trường hợp khó quyết định:**
- Trong `r063.jpg`, giữa làn đường có một thùng rơ-moóc (trailer) dạng khung trống không thấy rõ đầu xe kéo; đối chiếu quy tắc chỉ giữ ô tô con, SUV, bán tải, van và xe tải nên đã quyết định xóa nhãn `car` gán sẵn cho vật thể này. Ngoài ra ở `r011.jpg`, các người đi bộ đứng gần người đang đi xe đạp trên vỉa hè cũng cần đối chiếu kỹ để chỉ gán `person` cho người đi bộ và bỏ qua người đang đi xe đạp.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 50.7 | 64.4 | 37.0 | 82.8 |
| synth_only | 35.6 | 44.5 | 26.8 | 99.8 |

Khi chỉ train trên ảnh mô phỏng (`synth_only`), model đạt **99,8 AP50** trên `test_synth` nhưng tụt xuống **35,6 AP50** trên `test_real`, tạo ra **domain gap 64,2 điểm AP50** (recall trên ảnh thật chỉ đạt 28,2%, thấp hơn nhiều so với 53,5% của `real_only`).

**Phân tích lỗi bỏ sót trong `results/synth_only_misses.jpg`:**
- Trong `r011.jpg`, `synth_only` chỉ phát hiện được một ô tô trắng ở làn giữa nhưng bỏ sót hoàn toàn chiếc xe tải hộp lớn (Penske) ở làn bên trái cùng nhóm người đi bộ dưới bóng cây trên vỉa hè bên phải.
- Trong `r019.jpg`, model bỏ sót cả hai ô tô màu trắng đỗ sát lề phải ở cự ly gần (góc nhìn xiên và bị cắt một phần bởi mép khung hình) và ba người đi bộ ở vỉa hè bên trái; tương tự ở `r028.jpg`, nhiều người đi bộ và các xe bị che khuất hoặc ở xa cũng không được phát hiện.

**Khác biệt giữa ảnh thật và ảnh mô phỏng:**
- Ảnh mô phỏng CARLA (như các mẫu trong `results/synth_only_batch.jpg`) có bề mặt mượt kiểu đồ họa 3D, nhiều khung cảnh ban đêm hoặc sương mù, đường thoáng và ít vật thể tách rời rõ rệt trên nền đường trống. Ngược lại, ảnh thật chụp ban ngày ngoài phố có ánh sáng tương phản mạnh, bóng râm loang lổ dưới tán cây, hậu cảnh đô thị nhiều chi tiết, cùng nhiều xe đỗ san sát, bị che khuất một phần hoặc cắt góc ở rìa ảnh. Vì không gặp các đặc trưng ánh sáng, góc khuất và kiểu xe tải/xe đỗ gần như vậy trong tập mô phỏng, `synth_only` dễ bỏ sót khi kiểm thử trên ảnh thật.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

- **Lượt 1 (`thu1`, `30+200+0`):**
  - *Giả thuyết:* Bổ sung 200 ảnh mô phỏng (lấy ngẫu nhiên theo `seed=0` từ 448 ảnh trong `data/synth.csv`) cùng 30 ảnh thật sẽ cung cấp thêm mẫu xe và người để vượt baseline `real_only` (`50,7`).
  - *Thay đổi:* `real: 1`, `synth.count: 200`, `augment: {}`, `offline: {}`.
  - *Kết quả:* AP50 thật đạt **53,2** (`car: 65,2`, `person: 41,2`, Recall `54,9`, Precision `75,7`).
  - *Quyết định cho lượt sau:* Ảnh mô phỏng chiếm tỉ lệ quá lớn (200/230) dễ lấn át đặc trưng ảnh thật, nên thử giảm số ảnh mô phỏng xuống 100.

- **Lượt 2 (`thu2`, `30+100+0`):**
  - *Giả thuyết:* Giảm số ảnh synthetic từ 200 xuống 100 (lấy ngẫu nhiên theo `seed=0`) giúp tăng trọng số tương đối của 30 ảnh thật trong mỗi epoch, cải thiện khả năng tổng quát hóa trên ảnh thật.
  - *Thay đổi:* Giảm `synth.count` từ `200` xuống `100`.
  - *Kết quả:* AP50 thật tăng từ `53,2` lên **58,0** (`car: 65,5`, `person: 50,5`, Recall `53,5`, Precision `74,5`).
  - *Quyết định cho lượt sau:* Giữ mốc `30+100` làm nền và thử thêm một phép augmentation đơn giản (`fliplr`) để tăng đa dạng hướng nhìn.

- **Lượt 3 (`thu3`, `30+100+0`, augmentation đơn giản):**
  - *Giả thuyết:* Lật ngang ảnh ngẫu nhiên (`fliplr: 0.5`) giúp tăng gấp đôi biến thể hướng di chuyển và vị trí trái/phải của xe và người mà không làm sai lệch màu sắc hay hình dạng.
  - *Thay đổi:* Từ `thu2`, chỉ bật `augment.fliplr: 0.5` (giữ `100` ảnh synthetic ngẫu nhiên).
  - *Kết quả:* AP50 thật tăng lên **61,0** (`car: 68,7`, `person: 53,4`, Recall `54,9`, Precision `83,0`). Quan sát `results/thu3_batch.jpg` cho thấy ảnh lật ngang vẫn giữ các box `car`/`person` ôm sát vật thể, nhưng phần lớn ảnh synthetic trong batch là cảnh đêm tối hoặc xe buýt lớn không có nhãn `car`.
  - *Quyết định cho lượt sau:* Giữ `fliplr: 0.5` và thử lọc bỏ ảnh đêm cùng ảnh không có ô tô.

- **Lượt 4 (`thu4`, `30+100+0`, lọc synthetic):**
  - *Giả thuyết:* Vì `test_real` chụp ban ngày và cần phát hiện ô tô, việc lọc `night: 0` và `min_car: 1` (lấy 100 từ 116 ảnh thỏa điều kiện trong `data/synth.csv`) sẽ giảm nhiễu từ ảnh đêm và ảnh chỉ có xe buýt.
  - *Thay đổi:* Từ `thu3`, thêm lọc `synth.night: 0`, `synth.min_car: 1` (vẫn lấy `100` ảnh).
  - *Kết quả:* AP50 thật đạt **59,9** (`person` tăng lên `54,9`, nhưng `car` giảm từ `68,7` xuống `64,9`). Khi kiểm tra `results/thu4_batch.jpg` (ví dụ `train-s-04-0004.jpg`, `train-s-03-0027.jpg`), nhiều ảnh vẫn có xe buýt trắng rất lớn chiếm giữa khung hình và chỉ ló một phần nhỏ ô tô phía sau, làm model bối rối với lớp `car`.
  - *Quyết định cho lượt sau:* Bỏ bộ lọc `night=0, min_car=1` để giữ lại độ đa dạng của 100 ảnh synthetic như `thu3`, chuyển sang thử augmentation nâng cao `mosaic`.

- **Lượt 5 (`thu5`, `30+100+0`, augmentation nâng cao online):**
  - *Giả thuyết:* Bật `mosaic: 0.7` ghép 4 ảnh (trộn lẫn ảnh thật và mô phỏng) sẽ tạo thêm nhiều vật thể cỡ nhỏ và bối cảnh pha trộn, giúp cải thiện nhận diện xe/người ở xa và thu hẹp domain gap.
  - *Thay đổi:* Từ `thu3`, giữ `100` ảnh synthetic và `fliplr: 0.5`, bật thêm `augment.mosaic: 0.7`.
  - *Kết quả:* AP50 thật nhảy vọt lên **67,3** (`car: 69,4`, `person: 65,2`, Recall `57,7`, Precision `83,7`). Kiểm tra `results/thu5_batch.jpg` (`train-s-03-0009.jpg`, `r046.jpg`) xác nhận 4 mảnh ghép giữ nguyên độ chính xác của box; `results/thu5_misses.jpg` cho thấy model nhận thêm người sang đường ở `r024.jpg` và trên vỉa hè `r011.jpg`.
  - *Quyết định cho lượt sau:* Thử bổ sung thêm augmentation nâng cao `offline` (chuyển phong cách FDA và dán thêm vật thể nhỏ) trên nền `thu5`.

- **Lượt 6 (`thu6`, `30+100+100`, augmentation nâng cao offline):**
  - *Giả thuyết:* Tạo thêm 1 bản sao cho 100 ảnh synthetic bằng `style: "fda"` (mượn phân bố màu từ `real_train`) kết hợp `paste_car: 3`, `paste_person: 2` sẽ làm ảnh mô phỏng giống ảnh thật hơn và tăng mật độ vật thể nhỏ.
  - *Thay đổi:* Từ `thu5`, thêm `offline` (`copies: 1`, `apply_to: "synth"`, `style: "fda"`, `paste_car: 3`, `paste_person: 2`), tổng 230 ảnh train.
  - *Kết quả:* AP50 thật đạt **66,9**: `person` tăng lên mức cao nhất **69,1**, nhưng `car` giảm xuống **64,8**. Soi cặp trước/sau trong `results/thu6_augmented.jpg` và `results/thu6_batch.jpg` cho thấy FDA áp lên ảnh đêm/sương mù sinh quầng sáng gắt bất thường và một số ô tô dán thêm bị đè lên thân xe buýt không có nhãn (`train-s-03-0020_c1.jpg`).
  - *Quyết định cho lượt sau:* Bỏ `offline` FDA/dán vật thể, quay lại `thu5` và thử tăng tỉ lệ lặp ảnh thật (`real: 3`) với `iterations: 600`.

- **Lượt 7 (`thu7`, `90+100+0`, cân bằng tỉ lệ ảnh thật):**
  - *Giả thuyết:* Lặp ảnh thật 3 lần (`real: 3`, 90 lượt ảnh thật trộn 100 ảnh synthetic) cùng `iterations: 600` sẽ cân bằng tỉ lệ thật–mô phỏng gần 1:1 và giúp model học kỹ đặc trưng ảnh thật hơn.
  - *Thay đổi:* Từ `thu5`, tăng `real` từ `1` lên `3` và `iterations` từ `400` lên `600`.
  - *Kết quả:* AP50 thật đạt **63,2** (`car: 66,2`, `person: 60,3`; Recall cao nhất đạt `59,2` nhưng Precision giảm xuống `80,0`). Kiểm tra `results/thu7_batch.jpg` (`r061.jpg`, `r057.jpg`, `r052.jpg`) cho thấy batch giàu ảnh thật hơn, nhưng việc lặp lại cùng 30 ảnh thật nhiều lần khiến model hơi overfit tập `real_train` và không vượt được `thu5`.
  - *Quyết định cuối:* Chọn **`thu5`** làm cấu hình tối ưu vì đạt AP50 thật cao nhất (**67,3**), cân bằng tốt cả `car` (`69,4`) lẫn `person` (`65,2`).

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 50.7 | 64.4 | 37.0 | 53.5 | 69.7 | 82.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 35.6 | 44.5 | 26.8 | 28.2 | 88.9 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 67.3 | 69.4 | 65.2 | 57.7 | 83.7 | 99.8 |
| thu6 | 30+100+100 | 400 | 480 | 10 | 66.9 | 64.8 | 69.1 | 54.9 | 80.4 | 99.8 |
| thu7 | 90+100+0 | 600 | 480 | 10 | 63.2 | 66.2 | 60.3 | 59.2 | 80.0 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 61.0 | 68.7 | 53.4 | 54.9 | 83.0 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 59.9 | 64.9 | 54.9 | 52.1 | 78.7 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 58.0 | 65.5 | 50.5 | 53.5 | 74.5 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.2 | 65.2 | 41.2 | 54.9 | 75.7 | 99.8 |

**Cấu hình đã chọn:** **`thu5`** (`real: 1`, `synth.count: 100`, `augment.fliplr: 0.5`, `augment.mosaic: 0.7`, `iterations: 400`, `imgsz: 480`, `freeze: 10`, không sửa `scripts/augment.py`). So với baseline `real_only` (`50,7` AP50), **`thu5` đạt `67,3` AP50 — tăng +16,6 điểm AP50 trên ảnh thật** (`car` tăng +5,0 điểm từ `64,4` lên `69,4`; `person` tăng +28,2 điểm từ `37,0` lên `65,2`), trong khi Precision tăng từ `69,7` lên `83,7`. Kết quả cho thấy việc trộn lượng ảnh mô phỏng vừa phải (`100` ảnh cùng `30` ảnh thật) kết hợp `fliplr` và `mosaic` mang lại hiệu quả cao nhất để thu hẹp domain gap mà không làm mất đặc trưng ảnh thật.

**Giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật:** Tập `test_real` chỉ gồm 24 ảnh (110 nhãn `car` và 32 nhãn `person`), nên khi lặp đi lặp lại việc đánh giá và chọn siêu tham số tốt nhất trên duy nhất 24 ảnh này, quá trình lựa chọn dễ bị khớp quá mức vào đặc trưng riêng của tập kiểm thử (selection overfitting) và chịu phương sai cao đối với các thay đổi nhỏ vài điểm AP50 (đặc biệt ở lớp `person` ít mẫu). Vì vậy, mức cải thiện +16,6 AP50 trên `test_real` có thể chênh lệch khi đánh giá trên một tập ảnh thật độc lập khác.
