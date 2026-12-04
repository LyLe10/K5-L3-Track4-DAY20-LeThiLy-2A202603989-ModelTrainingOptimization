# Lê Thị Ly · 2A202603989 · Lab N20

## 1. Bài toán và dữ liệu

Bài toán là phát hiện người, phương tiện và trang bị bảo hộ (PPE) trong ảnh công trường/kho để hỗ trợ người giám sát an toàn; bỏ sót vi phạm có thể khiến người giám sát không nhận được cảnh báo cần thiết. Dữ liệu là `construction-ppe` từ bộ dữ liệu mẫu Ultralytics qua `check_det_dataset("construction-ppe.yaml")`, theo [README](README.md) và [mã chuẩn bị dữ liệu](tools/prepare_data.py), với license **CC BY 4.0**. Log chuẩn bị dữ liệu tại **cell 8** của [notebook thí nghiệm](notebooks/day20_experiments.ipynb) xác nhận **1.000 groups / 1.000 ảnh → 600 train / 200 val / 200 test** (60/20/20); console baseline **cell 12** xác nhận 600 train / 200 val, console test **cell 55** xác nhận 200 ảnh test. Các JSON đánh giá ghi nhận **12 lớp có nhãn**. Hồ sơ vẫn thiếu manifest/danh sách ảnh của từng split để đối chiếu độc lập thành phần dữ liệu.

Quy trình tái lập dùng seed chia dữ liệu 0, nhóm theo tên ảnh khi không truyền `--group`, kiểm tên ảnh trùng giữa các split; không có bằng chứng về việc nhóm theo video/buổi chụp hay kiểm ảnh gần trùng nên chưa thể khẳng định đã loại mọi rò rỉ theo nguồn. Cả 7 `run.json` ghi cùng fingerprint train `a5e17942fea2d927cad5dd51c72702e28987a849f4e41148cc712328d93430bd` và val `448b00e18e819e01b2626aa166db19a91ca584aab685abd53b710810aeb2f8e6`, hỗ trợ việc dùng cùng dữ liệu giữa các run. **Metric chính là mAP50-95**, phản ánh chất lượng phát hiện và định vị trên nhiều mức IoU; **metric phụ là recall**, để theo dõi bỏ sót. Precision và mAP50 được dùng bổ sung khi đọc baseline, hiệu chỉnh ngưỡng và test.

## 2. Baseline

Baseline dùng pretrained **YOLO26n (`yolo26n.pt`)**, 12 epochs, `imgsz=416`, batch 16, seed 0/1, lịch LR linear, warmup 3 epochs, `lrf=0.01`; GPU **Tesla T4**, `device=0`. [run.json](runs/base_s0/run.json) và [args.yaml](runs/base_s0/args.yaml) ghi optimizer **AdamW**, `lr0=0.002`, không dùng `optimizer=auto`. Console baseline chính thức **12 epochs tại cell 12** của [notebook thí nghiệm](notebooks/day20_experiments.ipynb) xác nhận **AdamW(lr=0.002, momentum=0.937)**: 114 tham số nhóm weight với decay 0, 126 nhóm weight với **weight decay 0.0005**, 126 nhóm bias với decay 0. Notebook cells 19–20 ghi việc lưu riêng run 30 epochs bị gián đoạn và khôi phục baseline 12 epochs; run gián đoạn không được dùng trong các số liệu báo cáo. **Cell 15** hiển thị LR theo epoch, khớp [results.csv](runs/base_s0/results.csv): `lr/pg0` ở epoch 1 là 0.000649123, cao nhất trong các điểm cuối epoch là **0.00165535** ở epoch 3, rồi về **0.000185** ở epoch 12. Vì warmup chồng lên lịch linear, LR đo được không phải một hằng số 0.002; `pg1` giống `pg0`, còn `pg2` là 0.068193 ở epoch 1 do warmup riêng cho nhóm bias (`warmup_bias_lr=0.1`).

Theo [eval_val.json của base_s0](runs/base_s0/eval_val.json), checkpoint `weights/best.pt` đạt mAP50-95 **0.377473**, mAP50 **0.583063**, precision **0.843587**, recall **0.529837**; `base_s1` đạt mAP50-95 **0.386098**, recall **0.548760**. Thời gian `run.json.minutes` lần lượt **3.09** và **2.04 phút/run**. Riêng base_s0, console **cell 12** ghi **0.045 h ≈ 162 s**, còn CSV hiển thị tại **cell 15** kết thúc ở **161.031 s**. Console tổng kết vòng train với độ chính xác làm tròn theo giờ, CSV ghi thời gian tích lũy đến cuối epoch; `run.json` đo phạm vi ngoài bao quanh lời gọi huấn luyện trong `tools/train.py`, nên **3.09 phút** còn bao gồm chi phí khởi tạo và hoàn tất lời gọi. Ba số có phạm vi/độ chính xác khác nhau, không phải phép đo năng lượng hay thời gian suy luận. Môi trường lưu trong các run: Python **3.13.16**, PyTorch **2.14.1+cu130**, Ultralytics **8.4.226**, Linux x86_64. Lệnh baseline (chỉ ghi để tái lập, không thực thi trong lần hoàn thiện báo cáo này):

```bash
python tools/train.py --name base_s0 --schedule linear model=yolo26n.pt data=data/construction-ppe/data.yaml epochs=12 imgsz=416 batch=16 optimizer=AdamW lr0=0.002 device=0 seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --device 0 --preview
```

## 3. Chẩn đoán

![Đường cong baseline seed 0](figures/baseline_curves.png)

[Đường cong baseline](figures/baseline_curves.png) và CSV cho thấy train box loss giảm **1.96484 → 1.51312**, val box loss giảm **2.58990 → 1.44587**, val mAP50-95 theo epoch tăng **0.03250 → 0.37755** trong 12 epochs. Val loss gần như đi ngang ở epoch 6–8 rồi giảm tiếp; train loss tăng nhẹ ở epoch 8, nhưng chưa thấy val loss tăng kéo dài trong khi train loss tiếp tục giảm, nên chưa có dấu hiệu overfit rõ trong cửa sổ này. mAP vẫn tăng ở các epoch cuối, gợi ý có thể chưa hội tụ hoàn toàn; chưa đủ cơ sở kết luận chắc chắn underfit hoặc LR quá cao. Sự cải thiện đồng thời của loss và mAP không gợi ý pipeline hỏng rõ rệt, nhưng không chứng minh nhãn và toàn bộ pipeline đều đúng; số cuối CSV 0.37755 cũng khác nhẹ số đánh giá lại checkpoint 0.377473, nên bảng thí nghiệm dùng JSON đánh giá.

Ba hình validation dưới đây so nhãn bên trái với dự đoán baseline bên phải; nhận xét là định tính từ hình, chưa có thống kê FN/FP theo lớp, IoU ghép cặp hoặc ngưỡng tạo ảnh để đếm lỗi chính xác:

1. **Kho nhiều xe nâng:** nhãn `no_helmet` xuất hiện ở nhiều vị trí trong [ảnh kho](figures/error_01_warehouse.png), trong khi phần dự đoán có `Person`, `forklift`, `vest` nhưng không thấy nhãn `no_helmet` tương ứng. Model có thể nhận được đối tượng lớn nhưng bỏ sót chi tiết vi phạm trên đầu người; các nhãn chồng nhau hạn chế khả năng kiểm từng hộp.
2. **Vật nhỏ ngoài công trường:** [ảnh vật nhỏ](figures/error_02_small_objects.png) có người ở xa, nhãn `boots`, `no_gloves`; dự đoán có một số nhãn chỉ khoảng 0.3 và không thấy `no_gloves` tương ứng. Đây là ví dụ gợi ý khó khăn với chi tiết nhỏ và nền phức tạp; không thể chỉ từ ảnh này quy mọi lỗi cho kích thước.
3. **Kho thiếu sáng:** trong [ảnh thiếu sáng](figures/error_03_low_light.png), phần dự đoán chỉ hiện một `Person 0.5` và một `forklift 0.7`, ít hộp hơn nhãn; không thấy các nhãn `no_helmet`, và một xe nâng phía xa không có hộp dự đoán tương ứng. Ánh sáng yếu, khoảng cách và che khuất là các nguyên nhân khả dĩ, chưa được tách riêng bằng đo lường.

![Lỗi validation tại kho](figures/error_01_warehouse.png)
![Lỗi validation với vật nhỏ](figures/error_02_small_objects.png)
![Lỗi validation trong kho thiếu sáng](figures/error_03_low_light.png)

Từ đó, giả thuyết kiểm được là tăng độ phân giải giúp giữ chi tiết PPE nhỏ; tăng biến thiên độ sáng giúp thích nghi ảnh tối; đổi lịch LR hoặc giảm LR giúp tối ưu ổn định hơn trong ngân sách 12 epochs. Các giả thuyết này được thử riêng, không xem ảnh lỗi là bằng chứng rằng nguyên nhân đã được xác nhận.

## 4. Thí nghiệm

Mọi số dưới đây lấy từ `eval_val.json` của từng run, thời gian từ `run.json.minutes`; metric ở thang 0–1, làm tròn 6 chữ số. Mỗi kỹ thuật seed 0 chỉ đổi **một yếu tố** so với `base_s0`: lịch LR, độ phân giải, `hsv_v`, hoặc `lr0`; seed 1 chỉ dùng để xác nhận baseline và res. Đối chiếu `args.yaml` cho thấy các tham số khác giữ nguyên (ngoài tên/đường dẫn run và seed); riêng lịch WSD được ghi trong `run.json` và triển khai bằng callback trong `tools/train.py`.

| Run | Thay đổi so với baseline cùng seed | Giả thuyết kiểm | mAP50-95 val (chính) | Recall val (phụ) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | Không | Mốc seed 0 | 0.377473 | 0.529837 | 3.09 | Mốc đối chiếu |
| base_s1 | Không; seed 1 | Dao động theo seed | 0.386098 | 0.548760 | 2.04 | Mốc ghép cặp seed 1 |
| wsd_s0 | Linear → WSD, decay 0.2 | Giữ LR cao lâu hơn có giúp học? | 0.371543 | 0.532029 | 3.03 | mAP giảm, recall tăng nhẹ |
| res_s0 | `imgsz` 416 → 640 | Giữ chi tiết đối tượng nhỏ | 0.468374 | 0.615205 | 3.69 | Tăng cả hai metric |
| res_s1 | `imgsz` 416 → 640 | Xác nhận ở seed 1 | 0.475279 | 0.643711 | 2.04 | Tăng cả hai metric |
| hsv_s0 | `hsv_v` 0.4 → 0.6 | Tăng chịu biến thiên độ sáng | 0.381067 | 0.531257 | 3.13 | Tăng rất nhỏ ở một seed |
| lr_s0 | `lr0` 0.002 → 0.001 | LR nhỏ giúp tối ưu ổn định hơn | 0.371698 | 0.519188 | 3.06 | Giảm cả hai metric |

Bằng chứng cho từng dòng: [base_s0](runs/base_s0/eval_val.json), [base_s1](runs/base_s1/eval_val.json), [wsd_s0](runs/wsd_s0/eval_val.json), [res_s0](runs/res_s0/eval_val.json), [res_s1](runs/res_s1/eval_val.json), [hsv_s0](runs/hsv_s0/eval_val.json), [lr_s0](runs/lr_s0/eval_val.json); mỗi thư mục tương ứng có `results.csv`, `args.yaml`, `run.json`.

![So sánh bốn kỹ thuật ở seed 0](figures/optimization_comparison.png)

Ở seed 0, WSD có ΔmAP **−0.005930**, Δrecall **+0.002192** so với baseline, nên không đạt mục tiêu chính; CSV xác nhận `lr/pg0=0.002` ở epoch 4–10 và 0.00048775 ở epoch 12. Giữ LR cao lâu hơn có thể cần ngân sách khác, nhưng hồ sơ này chưa chứng minh nguyên nhân thất bại. Tăng độ phân giải cho ΔmAP **+0.090901**, Δrecall **+0.085369**, phù hợp giả thuyết về vật nhỏ; chưa có AP theo kích thước hay đối chiếu ảnh lỗi sau cải tiến để khẳng định nhóm nào tạo ra mức tăng. HSV cho ΔmAP **+0.003594**, Δrecall **+0.001420**, quá ít bằng chứng để khẳng định giải quyết ảnh tối; giảm LR cho ΔmAP **−0.005775**, Δrecall **−0.010648**, có thể học chậm trong 12 epochs, nhưng chưa có chạy dài hơn để kiểm. Run giảm LR vẫn dùng AdamW, với `lr/pg0` cao nhất cuối epoch **0.000827675** và cuối run **0.0000925**; không có đổi optimizer đi kèm. WSD, HSV và giảm LR chỉ có seed 0, nên chưa biết độ ổn định của chúng qua seed.

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: res

So sánh ghép cặp lấy **res − base**, cùng seed, cùng split và cùng ngân sách 12 epochs; nguồn là [so sánh mAP50-95](runs/compare_base_vs_res_val_map50_95.json) và [so sánh recall](runs/compare_base_vs_res_val_recall.json). Recall ở đây là giá trị `b.mr` do evaluator thư viện trả về khi chưa khóa ngưỡng (`inputs.threshold=null`), **không phải recall tại một confidence chung 0.4004 hoặc 0.25**; đây là giới hạn khi so sánh điểm vận hành giữa các model.

| Metric trên val | Seed 0: base → res | Δ seed 0 | Seed 1: base → res | Δ seed 1 | Mean Δ | Min–max Δ |
|---|---|---:|---|---:|---:|---|
| mAP50-95 | 0.377473 → 0.468374 | +0.09090 | 0.386098 → 0.475279 | +0.08918 | +0.09004 | [+0.08918, +0.09090] |
| Recall | 0.529837 → 0.615205 | +0.08537 | 0.548760 → 0.643711 | +0.09495 | +0.09016 | [+0.08537, +0.09495] |

Để mô tả cả mức điểm và dao động giữa hai seed, các mean/min/max dưới đây được tính trực tiếp từ giá trị đầy đủ trong bốn `eval_val.json` ([base_s0](runs/base_s0/eval_val.json), [base_s1](runs/base_s1/eval_val.json), [res_s0](runs/res_s0/eval_val.json), [res_s1](runs/res_s1/eval_val.json)), rồi mới làm tròn:

| Metric | Base: mean [min, max] | Res: mean [min, max] |
|---|---|---|
| mAP50-95 | 0.381786 [0.377473, 0.386098] | 0.471827 [0.468374, 0.475279] |
| Recall | 0.539298 [0.529837, 0.548760] | 0.629458 [0.615205, 0.643711] |
| Precision (bổ sung) | 0.829864 [0.816141, 0.843587] | 0.797373 [0.788210, 0.806535] |
| mAP50 (bổ sung) | 0.588488 [0.583063, 0.593914] | 0.688835 [0.680458, 0.697212] |

Precision trung bình giảm **0.829864 → 0.797373** (Δ **-0.032491**, khoảng **−3.249 điểm phần trăm**), trong khi mAP50 trung bình tăng **0.588488 → 0.688835** (Δ **+0.100347**). Precision giảm ở cả hai seed, cho thấy đánh đổi precision khi mAP/recall cải thiện. Đây là P/R tại điểm thư viện chọn riêng cho từng model (`threshold=null`), chưa phải so sánh báo nhầm tại cùng confidence hoặc số FP tuyệt đối. **mAP50-95 vẫn là metric chính, recall là metric phụ**; precision và mAP50 chỉ bổ sung cách đọc kết quả, không thay đổi tiêu chí chọn cấu hình hay kết luận thống kê.

![So sánh baseline và res với hai seed](figures/paired_comparison.png)
![Đường cong bốn run ghép cặp](figures/paired_curves.png)

Cả hai khoảng hiệu đều nằm trên 0, mô tả hướng cải thiện nhất quán trong **hai cặp đã quan sát**; tăng trung bình tương ứng khoảng **9.004 điểm phần trăm mAP50-95** và **9.016 điểm phần trăm recall**. Các JSON có `ci95=null`, `p_signflip=0.5` cho cả hai metric; với hai cặp, p nhỏ nhất của phép kiểm này là 0.5, nên **không kết luận có ý nghĩa thống kê** và không gọi min–max là khoảng tin cậy. Hai seed và việc thử nhiều cấu hình trên cùng val vẫn có thể làm ước lượng lạc quan.

Chốt kỹ thuật `res` vì thắng baseline ở cả hai metric trên cả hai seed validation, đồng thời vượt các kỹ thuật seed 0 theo metric chính. Trong hai run res, chọn **`res_s1/weights/best.pt` chỉ từ validation**: mAP50-95 **0.475279 > 0.468374**, recall **0.643711 > 0.615205** của `res_s0`; test không tham gia chọn kỹ thuật, seed, checkpoint hay ngưỡng. Hồ sơ có các số val làm căn cứ lựa chọn, nhưng không có nhật ký thời gian riêng ghi toàn bộ quyết định chọn model.

## 6. Ngưỡng

Chọn **Max-F1 trên validation của res_s1**: `tools/calibrate.py` đọc đường precision/recall trung bình theo lớp trong `eval_val.json`, tối đa hóa **F1 = 2PR/(P+R)** trên các điểm confidence lưu sẵn với `conf ≥ 0.05`. Đây là lựa chọn cân bằng precision–recall cho bài lab, chưa phải quy tắc an toàn được xác nhận cho triển khai. [threshold.json](runs/res_s1/threshold.json) ghi `rule=f1`, `target=null`, ngưỡng chốt chính xác **0.4004**; `target_met=true` không có nghĩa đã đạt một mục tiêu recall an toàn.

| Điểm vận hành trên val | Confidence | Precision | Recall |
|---|---:|---:|---:|
| Max-F1 được chọn | 0.4004 | 0.8651 | 0.6138 |
| Điểm lưu gần mặc định thư viện 0.25 nhất | 0.2503 | 0.7560 | 0.6634 |

![Hiệu chỉnh ngưỡng bằng validation](figures/threshold_calibration.png)

Tăng ngưỡng từ điểm gần 0.25 lên 0.4004 làm precision tăng **0.1091** nhưng recall giảm **0.0496** (10.91 và 4.96 điểm phần trăm): bớt báo nhầm nhưng tăng nguy cơ bỏ sót. Điểm mặc định trong JSON là **0.2503**, không phải một phép đo chính xác tại 0.2500; đường cong đã được lấy thưa và làm tròn, nên Max-F1 là cực đại trên lưới lưu, không khẳng định cực đại liên tục. Recall **0.6138** tại ngưỡng chốt khác **0.643711** trong bảng val vì cách chọn điểm vận hành khác nhau. Với người giám sát ưu tiên tránh bỏ sót, nên cân nhắc ngưỡng thấp hơn hoặc quy tắc recall mục tiêu trên val ở một nghiên cứu tiếp theo; kết quả cuối của bài này vẫn dùng ngưỡng đã khóa **0.4004**, không đổi sau khi xem test.

## 7. Test (một lần)

Model cuối là **res_s1**, YOLO26n, `imgsz=640`, checkpoint `runs/res_s1/weights/best.pt`, confidence **0.4004** chọn trên validation. [Notebook thí nghiệm](notebooks/day20_experiments.ipynb), **cell 52**, lưu ngưỡng Max-F1 và P/R validation; **cell 54** ghi **FINAL CONFIGURATION FREEZE CHECK PASS**, kiểm checkpoint/hash, ngưỡng 0.4004, chưa có `eval_test.json` và chưa có lượt test trong log trước bước đo tại cell 55. **Cells 55–56** lưu console và JSON test: **200 ảnh, 2.997 instances (đối tượng có nhãn), 12 lớp có nhãn**. **Cell 58** và [TEST_LOG.txt](runs/TEST_LOG.txt) có đúng **1 lần** bắt đầu đánh giá: `2026-12-04 11:13:51`, run `res_s1`, `threshold=0.4004` (log không ghi múi giờ). Các cell này hỗ trợ thứ tự khóa cấu hình rồi test, nhưng không thay thế nhật ký thời gian đầy đủ cho mọi quyết định chọn model. Báo cáo này chỉ đọc bằng chứng lưu sẵn; không chạy lại test, không truy cập dữ liệu test và không hiệu chỉnh lại ngưỡng.

Theo [eval_test.json](runs/res_s1/eval_test.json): **mAP50-95 = 0.492170**, **mAP50 = 0.704824**, **precision = 0.868006**, **recall = 0.632021**, 12 lớp có nhãn. Ngưỡng trong JSON và log khớp `threshold.json`; hash checkpoint `5af9982df711c142037481165b5b9bbdf3ce4245c04a9ee100b29a62a26ee7cd` trùng giữa `eval_val.json` và `eval_test.json` của res_s1. Theo [mã evaluator](tools/evaluate.py), mAP dùng toàn bộ thứ hạng dự đoán với sàn confidence 0.001; P/R test được nội suy từ đường cong tại ngưỡng đã khóa, không lọc toàn bộ AP bằng 0.4004. Dòng `all` của thư viện ở **cell 55** ghi P/R **0.838 / 0.646** tại điểm vận hành thư viện chọn; dòng `test:` cuối console và JSON ở **cell 56** mới là P/R **0.868006 / 0.632021** tại ngưỡng khóa 0.4004 dùng trong báo cáo.

mAP50-95 test cao hơn val của res_s1 khoảng **0.016892**; tại ngưỡng chốt, P/R test cũng cao hơn P/R val đã hiệu chỉnh khoảng **0.002906 / 0.018221**. Không có khoảng tin cậy, phân tích độ khó hay phân bố lớp của hai split, nên chỉ mô tả chênh lệch quan sát được, chưa xác định nguyên nhân và không suy ra test tổng quát tốt hơn. Console **cell 55** lưu tốc độ theo ảnh: **preprocessing 0.6 ms/ảnh**, **inference 3.1 ms/ảnh**, **postprocessing 1.1 ms/ảnh** (loss 0.0 ms/ảnh); tổng ba công đoạn được báo là **4.8 ms/ảnh** trên T4 ở `imgsz=640`. Đây là thời gian các công đoạn evaluator báo, không phải độ trễ đầu-cuối của ứng dụng; không dùng để kết luận nhanh hơn baseline. Thời gian progress **1.8 s** không phải toàn bộ lời gọi đánh giá; **wall time đầy đủ của lần đánh giá test vẫn chưa có**.

## 8. Hạn chế và bước tiếp

Chỉ có **hai seed** cho base/res, và chỉ một seed cho ba kỹ thuật còn lại; **12 epochs** chưa cho biết kết quả sau hội tụ hay thứ hạng khi tăng ngân sách. Split đã được log xác nhận tại notebook cells 8, 12 và 55 chỉ có 200 ảnh val và 200 ảnh test, lại dùng val nhiều lần để chọn kỹ thuật, seed, checkpoint và ngưỡng, nên có rủi ro chọn quá khớp validation. Không có manifest split, thống kê lớp/kích thước, kiểm ảnh gần trùng theo nguồn hoặc thống kê FN/FP; ba hình lỗi có chữ/hộp chồng nhau, chỉ hỗ trợ chẩn đoán định tính và chưa chứng minh res sửa được từng lỗi. Bỏ sót vẫn là vấn đề: recall val tại ngưỡng chốt chỉ **0.6138**, test **0.632021**; đây là trung bình theo lớp, không nên đổi trực tiếp thành số đối tượng bị bỏ sót của toàn bộ dữ liệu.

Tăng cạnh ảnh **416 → 640** làm số pixel của ảnh vuông danh nghĩa tăng khoảng **2.37 lần**, kéo theo nhu cầu tính toán/bộ nhớ lớn hơn, nhưng không phải phép đo FLOPs hay VRAM. Seed 0 có thời gian `run.json` **3.09 → 3.69 phút** (+0.60 phút, khoảng 19.4%); seed 1 lại cùng ghi **2.04 phút** cho base/res, nên không thể kết luận một tỷ lệ tăng thời gian ổn định. Cột `time` cuối CSV lần lượt base_s0 **161.031 s**, res_s0 **200.123 s**, base_s1 **79.2899 s**, res_s1 **102.146 s**; chúng khác `run.json.minutes` vì phạm vi đo khác nhau, và chưa có profiling để giải thích đầy đủ biến thiên giữa phiên. Console **cell 55** đã có preprocessing **0.6**, inference **3.1**, postprocessing **1.1 ms/ảnh**, tổng **4.8 ms/ảnh** cho test res_s1; số này không phải độ trễ ứng dụng và chưa có đối chiếu tốc độ baseline trong cùng điều kiện để kết luận speedup. Notebook cells 0 và 5 ghi T4 và dung lượng VRAM runtime, nhưng chưa có profiling VRAM đỉnh thống nhất giữa các cấu hình. Wall time đầy đủ của đánh giá test và tổng thời gian GPU bao gồm chuẩn bị dữ liệu, đánh giá, hiệu chỉnh vẫn chưa có; tổng thời gian huấn luyện ghi trong 7 `run.json` là **20.08 phút**, không đại diện toàn bộ chi phí.

Nếu có thêm 20 giờ GPU, ưu tiên ít nhất 5 cặp seed base/res, tăng epochs với tiêu chí dừng chọn trước trên val, rồi đo thời gian/VRAM/suy luận ở 416 và 640 trong điều kiện thống nhất; các kỹ thuật chưa thành công cần được xác nhận trước khi loại bỏ. Với 500 ảnh có nhãn bổ sung, ưu tiên vật PPE nhỏ, ảnh tối và trường hợp bỏ sót, ghi nguồn để chia theo camera/buổi chụp và giữ một tập đánh giá độc lập cho nghiên cứu mới. Đây là đề xuất, chưa có kết quả thực nghiệm bổ sung.

**Nhật ký AI:** ChatGPT hỗ trợ lập kế hoạch, phân tích và các checkpoint của quá trình làm bài; sinh viên thực thi thí nghiệm và cung cấp bằng chứng runtime; Codex hỗ trợ đối chiếu hồ sơ, audit notebook tải từ Colab, dọn output ảnh trùng đã có trong `figures/` sau khi sao lưu ngoài repo, và sửa báo cáo dựa trên notebook/`runs/`. Việc dọn notebook giữ nguyên 69 cell, source, execution count và output văn bản; các bước audit, dọn output và sửa báo cáo không chạy cell, train, evaluate, calibrate hoặc truy cập dữ liệu. Các diễn giải về nguyên nhân lỗi là giả thuyết dựa trên bằng chứng hiện có; không khẳng định sinh viên đã độc lập kiểm chứng mọi diễn giải do AI tạo ra.

## 9. Cách chạy lại

Các lệnh dưới đây là công thức tái lập từ mã trong repo trên **một bản sao thí nghiệm sạch**, không phải lệnh đã chạy trong bước viết báo cáo. Cần môi trường tương thích với phiên bản runtime ở mục 2 và GPU T4; [requirements.txt](requirements.txt) khóa Ultralytics 8.4.226 nhưng chỉ đặt cận dưới cho nhiều dependency, nên tự nó chưa đảm bảo tái tạo đúng môi trường. Metadata Git ghi `e077e8a-dirty` ở các run seed 0, `no-git` ở base_s1/res_s1; eval_test lại ghi `e077e8a-dirty`, vì vậy chưa thể xác nhận cùng một snapshot mã nguồn sạch xuyên suốt các phiên. Hồ sơ không nộp dữ liệu/trọng số, chưa có toàn bộ log cài đặt, manifest split hoặc audit ảnh gần trùng theo nguồn; log chuẩn bị dữ liệu đã có trong notebook cell 8. Không đảm bảo tái tạo đúng từng byte hoặc đúng toàn bộ hình chỉ từ các lệnh dưới đây.

[Notebook thí nghiệm đã audit](notebooks/day20_experiments.ipynb) lưu code và bằng chứng console; **mọi chỉ số cell trong báo cáo tính từ 0**. Code tạo hình có tại **cell 14** (baseline curves), **cell 33** (so sánh năm run seed 0), **cell 46** (paired bars), **cell 48** (paired curves), **cell 51** (calibration), **cells 60–61** (hiển thị batch validation và cắt ba ca lỗi), **cells 62–63** (copy/đặt tên và liệt kê tám hình). Cell 61 cắt từ `val_batch1_labels.jpg`/`val_batch1_pred.jpg` theo lưới 4×4, các ô `(row, col)=(0,3), (1,3), (3,3)`, lưu 180 dpi. Payload ảnh trùng của cell 61 đã được bỏ để giảm dung lượng; ba hình tương ứng vẫn giữ trong `figures/`, còn batch đầy đủ ở cells 18 và 60 được giữ. Các cell tạo hình là mã tham khảo, không được thực thi trong lần sửa báo cáo này; việc tái tạo cần các ảnh preview validation gốc, dữ liệu/trọng số phù hợp và môi trường tương thích.

```bash
# Chỉ dành cho môi trường tái lập mới; không chạy trong lần chỉnh báo cáo này.
# Chuẩn bị Python/PyTorch CUDA phù hợp môi trường ghi trong run.json trước.
python -m pip install -r requirements.txt
python tools/prepare_data.py --source construction-ppe --seed 0 --split 0.6 0.2 0.2 --max-side 960

# Hai seed ghép cặp; mỗi lời gọi bắt đầu từ cùng pretrained yolo26n.pt.
for seed in 0 1; do
  python tools/train.py --name "base_s${seed}" --schedule linear model=yolo26n.pt data=data/construction-ppe/data.yaml epochs=12 imgsz=416 batch=16 optimizer=AdamW lr0=0.002 device=0 seed="$seed"
  python tools/train.py --name "res_s${seed}" --schedule linear model=yolo26n.pt data=data/construction-ppe/data.yaml epochs=12 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 device=0 seed="$seed"
done

# Mỗi thử nghiệm chỉ thay một yếu tố so với base_s0.
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 model=yolo26n.pt data=data/construction-ppe/data.yaml epochs=12 imgsz=416 batch=16 optimizer=AdamW lr0=0.002 device=0 seed=0
python tools/train.py --name hsv_s0 --schedule linear model=yolo26n.pt data=data/construction-ppe/data.yaml epochs=12 imgsz=416 batch=16 optimizer=AdamW lr0=0.002 device=0 seed=0 hsv_v=0.6
python tools/train.py --name lr_s0 --schedule linear model=yolo26n.pt data=data/construction-ppe/data.yaml epochs=12 imgsz=416 batch=16 optimizer=AdamW lr0=0.001 device=0 seed=0

python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --device 0 --preview
for run in base_s1 wsd_s0 res_s0 res_s1 hsv_s0 lr_s0; do
  python tools/evaluate.py "runs/$run" --data data/construction-ppe/data.yaml --device 0
done
python tools/compare.py --a 'runs/base_s*' --b 'runs/res_s*' --metric map50_95
python tools/compare.py --a 'runs/base_s*' --b 'runs/res_s*' --metric recall
python tools/plots.py runs/base_s0
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/res_s0 runs/hsv_s0 runs/lr_s0 --bars --out runs/val_bars.png
python tools/plots.py runs/base_s0 runs/base_s1 runs/res_s0 runs/res_s1 --bars --out runs/paired_bars.png
python tools/plots.py runs/base_s0 runs/base_s1 runs/res_s0 runs/res_s1 --out runs/paired_curves.png
python tools/calibrate.py runs/res_s1 --rule f1
```

Cell 8 lưu lời gọi lịch sử `python tools/prepare_data.py --source construction-ppe` và log split 600/200/200; lệnh mở rộng phía trên ghi tường minh các giá trị mặc định của quy trình tái lập theo mã, không phải bản chép nguyên văn lời gọi lịch sử; đường dẫn tuyệt đối trong YAML có thể làm hash YAML khác giữa máy, cần giữ đúng nội dung split. Tên run đã tồn tại sẽ bị script train từ chối; giữ nguyên hồ sơ đã nộp và chỉ tái lập trong bản sao sạch. Lệnh cho bước test cuối được lưu dưới dạng chú thích để đối chiếu quy trình, **không thực thi lại trên bộ test của bài đã nộp**, kể cả với `--reuse` vì chế độ đó vẫn kiểm nội dung split:

```bash
# Lệnh mô tả bước test cuối, KHÔNG chạy lại:
# python tools/evaluate.py runs/res_s1 --data data/construction-ppe/data.yaml --device 0 --split test --final --reuse

# Kiểm cấu trúc hồ sơ và định dạng diff, không truy cập dữ liệu test:
python3 verify.py
git diff --check
```
