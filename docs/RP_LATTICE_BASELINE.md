# Baseline "lưới + rpRefine" so với RP-BIT* — `rp_lattice_v1`

Baseline này trả lời câu hỏi reviewer nhiều khả năng sẽ đặt ra: tìm kiếm trên lưới rồi làm mượt có đủ không, cần BIT*
để làm gì? Kế hoạch được người dùng duyệt ngày 28/11/2026. Tài liệu mô tả planner, lập luận đúng đắn, cách chạy,
kết quả dev trên bản đồ **đã thấy**, bản kế hoạch held-out trên Kaggle và kết quả của lượt đó: `lattice_safe_l33` ra
kết cục **C (chưa kết luận)**, `lattice_c4_l33` ra **A** (mục 8).

Trong tài liệu này, RP-BIT* là nhánh `a5_rpbit_l33_w4000` (`docs/A5_RP_BITSTAR.md`). Planner mới không sửa RP-BIT*,
A4 hay SEM-RRT*.

## 1. Lý do

Nghiệm khởi tạo C4 của RP-BIT* là A* trên tâm ô SEM rồi `rpRefine` (`docs/A5_RP_BITSTAR.md` mục 2.4). Trên các held-out
trước, nó đã rất gần nghiệm cuối:

| Held-out | Nghiệm khởi tạo không an toàn | Đường cuối là nghiệm khởi tạo | BIT* cải thiện nghiệm khởi tạo (TB / max) |
|---|---|---|---|
| 20 s (6.11) | 5/250 (`ridge_pass`) | 47/250 | 0,048% / 0,59% |
| 10 s (6.14) | 15/250 (`ridge_pass` 10, `mixed_obstacles` 5) | 39/250 | 0,066% / 0,70% |

Nếu chỉ chạy lưới cộng `rpRefine` mà nhanh hơn và gần như tốt bằng, câu chuyện của paper phải đổi. Thí nghiệm này đo
điều đó trên seed mới, với luật đọc kết quả được chốt trước.

## 2. Planner `rp_lattice`

Mã: `src/RpLattice.cpp`, `include/terrain25d/RpLattice.hpp`, worker `apps/RpLatticeWorker.inc`. Không dùng BIT* và
không dùng số ngẫu nhiên.

1. **Đồng hồ** bắt đầu trước khi dựng `SafetyPolicy(map, field, 40, 35)`, như A5.
2. **Potential tới đích:** `RiskPotential(field, 40, λ, goal)`, cùng cách dựng như trong `RpObjective`. Không dựng
   potential từ start, `RiskBoxMin` hay BIT*.
3. **A\*** trên tâm các ô SEM mở, 8-liên thông, chi phí bước và dẫn hướng như C4 (`rpLatticePath`, chép từ
   `rpA5SeedPath`; file A5 không đổi).
4. **Gộp bước** bằng `rpRefine` chỉ-cắt-ngắn, rồi **tinh chỉnh** bằng `rpRefine` đầy đủ, tùy chọn mặc định.
5. **Kiểm** mọi cạnh bằng `SafetyPolicy`. Nếu đạt và còn trong trần thời gian thì công bố **một** đường (nguồn
   `rp_lattice_refined`). Nếu không thì báo trạng thái: `no_lattice_path`, `lattice_path_undefined`, `lattice_unsafe`
   hoặc `time_budget`.

Hai biến thể (khóa `variant`):

| Biến thể | Bước lưới | Trần mở rộng | Ý nghĩa |
|---|---|---|---|
| `c4` | không kiểm an toàn | 60 000 (`RP_A5_SEED_EXPANSIONS`) | đúng giai đoạn lưới của RP-BIT*, chạy riêng |
| `safe` | mỗi bước có cải thiện chi phí, cùng hai đoạn nối start/goal, phải qua toàn bộ `SafetyPolicy` | số ô (không có trần giả tạo) | baseline lưới mạnh nhất cùng miền an toàn |

Ở `safe`, phép kiểm bước dùng `rpA5RejectionReason`. Hàm này cho đúng lý do từ chối của
`SafetyPolicy::rejectionReason`; chỉ phép tính độ dốc chi tiết được bỏ qua ở các cạnh mà kiểm tra nhanh độ dốc (C2) kết luận chắc chắn đạt. Bước
không an toàn coi như không tồn tại trong đồ thị. Trần thời gian được kiểm sau mỗi 1 000 lần mở rộng.

## 3. Vì sao đúng

- **`c4` trùng RP-BIT*.** A* là bản chép của `rpA5SeedPath`, chỉ thêm hai tham số mà `c4` không dùng. Potential dựng
  với cùng đối số, các lần gọi `rpRefine` và phép kiểm cuối giống khối nghiệm khởi tạo của `runRpBitA5`. Test kiểm điều này
  từng bit (mục 4); gate của Kaggle kiểm lại trên bản đồ cổng.
- **Đường công bố luôn an toàn.** Mọi đường công bố đều qua `SafetyPolicy` chính xác, kiểm toán canonical khi ghi, và
  validator Python độc lập trên mọi snapshot. Validator nhận kind mới qua nhánh riêng (`planner_class` =
  `rp_lattice_c4` hoặc `rp_lattice_safe`, `bitstar` = false).
- **Validator có kiểm tra riêng cho lưới** (`tools/rp_bit_validation.py::_lattice_checks`): biến thể yêu cầu và biến
  thể chạy phải khớp; có 0 hoặc 1 sự kiện công bố, đúng nguồn, khớp với `lattice_status`; `c4` không kiểm bước nào và
  có trần 60 000.
- **Thất bại là kết quả, không phải lỗi.** Không có đường an toàn thì planner trả `NO_SOLUTION`. Lượt đó tính vào PSR,
  không tính là lỗi correctness.

## 4. Mã nguồn và kiểm thử

- **File mới:** `include/terrain25d/RpLattice.hpp`, `src/RpLattice.cpp`, `apps/RpLatticeWorker.inc`,
  `cmake/RpLatticeTargets.cmake`, `tests/integration/rp_lattice_tests.cpp`, `tests/test_rp_lattice_worker.py`,
  `tools/analyze_rp_bit_lattice.py`, `kaggle_a4_rpbit/lattice.py`, `configs/a4_rpbitstar_v1_lattice_dev.json`,
  `configs/a4_rpbitstar_v1_lattice_kaggle.json`.
- **Sửa file đã có:**
  - `apps/terrain_benchmark.cpp` và `CMakeLists.txt`: mỗi file thêm 1 include, `terrain_benchmark.cpp` thêm 1 dòng
    dispatch;
  - `tools/rp_bit_protocol.py`: kind `rp_lattice` và request không có khóa BIT*;
  - `tools/run_rp_bit.py`: kind mới nhận container nhị phân của trường rủi ro, như A5;
  - `tools/rp_bit_validation.py`, `tools/sem_exposure_validation.py`;
  - `tests/test_rp_bit_tooling.py`;
  - `kaggle_a4_rpbit/{fairtime,package_notebook,test_bundle}.py`.
- **Không đổi:** `src/RpBitA5.cpp`, `src/RpBit.cpp`, mọi file trong lock của A4.
- **`rp_lattice_core` (C++):**
  - `c4` trùng từng bit với `rpA5SeedPath` và với công bố nghiệm khởi tạo của `runRpBitA5` (đường, J, số lần mở rộng,
    trạng thái) trên 6 truy vấn: 4 đã công bố và 2 `lattice_unsafe`;
  - với tường mà trường SEM không biết, `c4` cho `lattice_unsafe`, còn `safe` đi vòng;
  - trên con dốc khoảng 40° mà trường SEM để mở, `safe` không băng qua (`no_lattice_path`), và đi dọc chân dốc có dùng
    cả hai đường kiểm độ dốc;
  - trường bị chia cắt; trần mở rộng; trần thời gian dừng đúng ở 1 000 lần mở rộng.
- **`rp_lattice_worker` (Python + worker thật):** 26 ca.
  - 7 lượt thật qua validator nghiêm ngặt; `c4` trùng từng byte với nghiệm khởi tạo của worker A5 trên cùng truy vấn.
  - `safe` cho cùng đường khi đổi planner seed và khi đổi giữa file văn bản và container nhị phân.
  - 7 bản ghi bị sửa tay đều bị bắt; 12 request sai đều bị từ chối.

## 5. Cách chạy

```powershell
cmake --build build-lattice --parallel 3
ctest --test-dir build-lattice -L rp_bit --output-on-failure -j 1
python -B tools/run_rp_bit.py run --phase dev_lattice --config configs/a4_rpbitstar_v1_lattice_dev.json `
  --output results/<thư mục> --worker build-lattice/terrain_benchmark.exe `
  --bridge build-lattice/libterrain_compare_c.dll --full-validation
python -B tools/analyze_rp_bit.py --input results/<thư mục>/dev_lattice --output reports/<thư mục>/dev_lattice
python -B tools/analyze_rp_bit_lattice.py --input results/<thư mục>/dev_lattice --report reports/<thư mục>/dev_lattice `
  --output reports/<thư mục>/dev_lattice
```

`build-lattice` là thư mục build riêng, để `build-a5` giữ nguyên các binary của các lượt A5 trước.

## 6. Kết quả dev trên bản đồ đã thấy (28/11/2026)

**Đây là dữ liệu phát triển, không phải bằng chứng.** Dev gồm 15 bản đồ đã thấy (5 họ × seed 41001–41003) × planner
seed 416001–416005 = 75 slot, với 4 nhánh: `sem_native`, RP-BIT*, `lattice_c4_l33`, `lattice_safe_l33`. Tổng 300 lượt,
chạy trên Windows, 1 làn trên lõi 2, validate nghiêm ngặt trên 4 lõi. Binary build từ `build-lattice`.

- **Kết quả:** `results/a4_rpbit_lattice_dev_20261128/dev_lattice`.
- **Báo cáo:** `reports/a4_rpbit_lattice_dev_20261128/dev_lattice`, gồm `REPORT.md` và `LATTICE_VERDICT.md`.
- **Smoke** (`smoke_lattice_dev`): 28 lượt, 27 thành công, 0 lỗi correctness. Lượt hỏng duy nhất là SEM trên
  `nodata_thin_obstacle` ở trần 2 s, như các smoke trước.

**Dev 300/300 lượt thành công, 0 lỗi correctness.**

| Nhánh | PSR | Solve TB (s) | Trung vị (s) | Trước solve TB (s) | SEM / nhánh | 10 kiểm tra so với SEM |
|---|---|---|---|---|---|---|
| `sem_native` | 75/75 | 2,739 | 2,030 | 0,125 | — | — |
| RP-BIT* | 75/75 | 0,441 | 0,415 | 0,105 | 6,21 | 10/10 |
| `lattice_c4_l33` | 75/75 | 0,075 | 0,076 | 0,105 | 36,6 | 10/10 |
| `lattice_safe_l33` | 75/75 | 0,081 | 0,082 | 0,105 | 33,6 | 10/10 |

**So RP-BIT* với hai nhánh lưới:**
- Trên dev, hai nhánh lưới cho cùng đường cuối ở 75/75 slot. Không bản đồ dev nào có vật cản mà trường SEM không biết
  nằm trên đường lưới.
- **PSR:** 75/75 cả ba nhánh, ΔPSR = 0.
- **J₃₀:** d = −0,133%, khoảng [−0,197%, −0,072%], tức RP-BIT* tốt hơn lưới 0,133%. RP-BIT* không kém lưới ở slot
  nào. Có 23/75 slot RP-BIT* tốt hơn quá 0,1%; slot tốt nhất là 0,457%.
- **Time:** lưới nhanh hơn RP-BIT* ở 75/75 cặp. T(lưới) − T(RP-BIT*) có cận trên −0,31 s; lưới nhanh hơn khoảng 5,4–5,9
  lần.
- **Kết cục theo luật ở mục 7:** C cho cả hai nhánh. Cận trên của d không xuống dưới −0,1%, nên không phải A; cận dưới
  không lên tới −0,1%, nên không phải B.

**Thời gian trung bình của nhánh lưới (s):**

| Nhánh | Policy | Potential | Envelope | A* | rpRefine |
|---|---|---|---|---|---|
| `c4` | 0,002 | 0,023 | — | 0,006 | 0,043 |
| `safe` | 0,002 | 0,023 | 0,002 | 0,012 | 0,042 |

`safe` kiểm trung bình 17 848 bước mỗi lượt. Số lần mở rộng trung bình là 8 798 cho `c4` và 8 755 cho `safe`, dưới
trần 60 000 của `c4`.

**Hồi quy:**
- Đường cuối của `sem_native` và RP-BIT* trùng từng byte với dev lần 3 của A5 (`results/a4_rpbit_a5_dev_r3_20261121`)
  ở 75/75 slot mỗi nhánh.
- `lattice_c4_l33` trùng nghiệm khởi tạo của RP-BIT* (cùng trạng thái, cùng từng byte đường) ở 75/75 slot.
- RP-BIT* cải thiện nghiệm khởi tạo ở 69/75 lượt: trung bình 0,127%, trung vị 0,034%, nhiều nhất 0,571%, tính theo J₃₃ đã
  công bố. Trên held-out 20 s con số này là 0,048%, nên d trên held-out có thể gần 0 hơn dev.

Không điều kiện dừng nào của kế hoạch xảy ra: không có lỗi correctness, hồi quy không lệch, `lattice_safe` không chạm
trần thời gian. Vì vậy thí nghiệm chuyển sang chốt kế hoạch (mục 7).

## 7. Chốt kế hoạch held-out trên Kaggle (28/11/2026; đã chạy, kết quả ở mục 8)

- **Bản kế hoạch:** `logs/a4_rpbit_lattice_20261128/registration.json` (sha256 `c7679539…`), viết bằng
  `write_registration.py` trong cùng thư mục. Bản kế hoạch ghi hash của cấu hình, từng pha và 32 file nguồn: 26 file mà
  held-out A5 20 s đã khóa (5 file đã sửa cho baseline này) và 6 file của baseline.
- **Cấu hình:** `configs/a4_rpbitstar_v1_lattice_kaggle.json` (sha256 `a3b2cf78…`).
- **Bộ điều khiển:** `kaggle_a4_rpbit/lattice.py`; từ chối chạy nếu một hash lệch.
- **Quyết định của người dùng** (hộp thoại ngày 28/11/2026, đều chọn phương án khuyến nghị): hai nhánh lưới; có SEM-RRT*
  trong cùng lượt; luật đọc kết quả chốt trước; commit riêng bản kế hoạch A5 so với SEM + PUTN trước (`f268177`).
  Người dùng duyệt kế hoạch viết sẵn, trong đó có hai biên do Claude thêm (mục "Luật đọc kết quả").

| Mục | Nội dung |
|---|---|
| Nhánh | `sem_native`, `a5_rpbit_l33_w4000` (RP-BIT*, chính), `lattice_c4_l33`, `lattice_safe_l33`. SEM và RP-BIT* giữ y như `docs/A5_RP_BITSTAR.md` 6.10; nhánh lưới dùng λ = 33 |
| Đầu vào | 5 họ × seed bản đồ 151001–151010 × planner seed 1516001–1516005 = 250 slot; chưa dùng ở đâu trước đó |
| Pha | `smoke_lattice` 28, `gate_lattice` 20 (seed 51001, 20 s), `heldout_lattice` 1 000 lượt |
| Thực thi | Kaggle, 1 làn trên CPU 0, mỗi lúc một lượt; validate trên 4 lõi; 36 nhóm CTest (34 của 6.10, thêm `rp_lattice_core`, `rp_lattice_worker`) |
| Chấm | `tools/analyze_rp_bit.py` và `tools/analyze_rp_bit_lattice.py` |

**Cổng:** như các held-out trước, thêm một kiểm tra. Trên mọi slot của hai cổng, `lattice_c4_l33` phải kết thúc đúng
như giai đoạn nghiệm khởi tạo của RP-BIT*: cùng trạng thái, và khi có công bố thì cùng từng byte đường. Thất bại của SEM
hay của một nhánh lưới là kết quả, không phải cổng hỏng; RP-BIT* thì phải thành công ở mọi lượt cổng.

**Tiêu chí 1:** đủ verdict, 0 lỗi correctness, RP-BIT* và cả hai nhánh lưới được validate nghiêm ngặt trên mọi
snapshot.

**Luật đọc kết quả.** Với mỗi nhánh lưới L, ghép theo 250 slot, bootstrap bản đồ → seed (20 000 lần, seed 61016),
cận một phía 95%:
- ΔPSR = PSR(RP-BIT*) − PSR(L), tính trên mọi slot;
- d = (ΣJ₃₀(RP-BIT*) − ΣJ₃₀(L)) / ΣJ₃₀(L), tính trên các slot mà cả hai có đường an toàn.

| Kết cục | Điều kiện |
|---|---|
| **A** — BIT* có ích | cận dưới ΔPSR > 0, **hoặc** cận trên d < −0,1% |
| **B** — L không kém | cận trên ΔPSR ≤ 1 điểm %, **và** cận dưới d ≥ −0,1% |
| **C** — chưa kết luận | còn lại (xét A trước B) |

Hai biên 0,1% và 1 điểm % là phần Claude thêm khi viết kế hoạch. Nếu bỏ biên, kết cục A gần như chắc chắn xảy ra với
`c4` chỉ do cách dựng, vì RP-BIT* không bao giờ công bố đường kém hơn nghiệm khởi tạo của chính nó.

**Hướng viết paper do `lattice_safe_l33` quyết định:**

| Kết cục của `lattice_safe_l33` | Hướng paper |
|---|---|
| A | Giữ câu chuyện hiện tại |
| B, và lưới nhanh hơn (cận trên của T(L) − T(RP-BIT*) < 0) | Đổi trọng tâm: risk potential và `rpRefine` là đóng góp chính; BIT* là lớp anytime, tối ưu tiệm cận |
| B, và lưới không nhanh hơn | Giữ câu chuyện, kèm claim "cùng chất lượng với planner lưới có kiểm an toàn, nhưng nhanh hơn" |
| C | Giữ câu chuyện; báo cáo phép so là chưa kết luận |

Kết cục của `lattice_c4_l33` chỉ để báo cáo: nó cho biết BIT* thêm được gì so với nghiệm khởi tạo của chính nó.

**Các bản kế hoạch đã dùng.** Bốn held-out A5 (6.10, 6.12, 6.13, 6.16) đã chạy từ payload riêng của chúng. Sau đó, các file
nguồn mà chúng khóa được sửa cho baseline này. Hash nguồn của từng bản kế hoạch trùng blob tại commit của nó (`245f712`,
`8a02b01`, `b432f0c`, `f268177`); bản kế hoạch mới ghi kết quả kiểm tra này. Bộ điều khiển đánh dấu bốn bản kế hoạch đó là
`spent`: chỉ kiểm cấu hình và pha của chúng, và không bao giờ chạy lại.

**Chạy thử trên Windows** (không phải bằng chứng; chi tiết trong `seen_before_registration.txt`):
- Smoke 27/28 và cổng 20/20 thành công, 0 lỗi correctness. Cả hai cổng đạt, kể cả kiểm tra `c4` = nghiệm khởi tạo (7/7 và
  5/5). SEM Python và C++ trùng 10/10.
- Trên 5 bản đồ cổng: d = −0,024%, kết cục B; mới chỉ có 5 slot.

**Dự đoán ghi trước:**
- Tiêu chí 1 đạt. `c4` trùng nghiệm khởi tạo ở mọi slot, nên thất bại đúng nơi nghiệm khởi tạo từng thất bại trên các held-out
  trước: khoảng 2–6% số slot, ở `ridge_pass` và `mixed_obstacles`. ΔPSR của `c4` vì thế khoảng 2–6 điểm %, tập trung
  ở ít bản đồ, nên kết cục C hoặc A.
- `lattice_safe_l33` có PSR khoảng 250/250. d nằm trong khoảng −0,05% đến −0,13%, nên kết cục B nếu held-out giống các
  held-out trước, C nếu giống dev. Lưới nhanh hơn RP-BIT* khoảng 5 lần, nên nếu ra B thì nghĩa là đổi trọng tâm paper.
- Phiên Kaggle khoảng 2–3 giờ.

## 8. Kết quả held-out trên Kaggle (28/11/2026)

**Lượt chạy và kiểm chứng.**
- Kernel `notebookdeb7b210eb`, Xeon 2,2 GHz, một phiên khoảng 2,45 giờ (19:04–21:31 UTC ngày 27/11). Thu thập chia hai
  đoạn trong cùng phiên.
- Cổng trên Linux: 36/36 nhóm CTest. `smoke_lattice` thành công 27/28 (lượt hỏng là SEM-RRT* trên
  `nodata_thin_obstacle`, trần 2 s), `gate_lattice` 20/20, 0 lỗi correctness. `c4` trùng nghiệm khởi tạo của RP-BIT* ở 7/7 và
  5/5 slot; SEM Python và C++ trùng từng bit 10/10.
- Held-out: đủ 1 000/1 000 verdict, 0 lỗi correctness, 983 lượt thành công. Mỗi lượt bắt đầu đúng một lần trên CPU 0,
  không lúc nào hai lượt chạy cùng nhau. RP-BIT* và cả hai nhánh lưới được validate nghiêm ngặt, 250 lượt mỗi nhánh.
- Biên bản chạy ghi lúc 19:32:51 UTC, trước lượt held-out đầu tiên (19:36:12). Bản kế hoạch, cấu hình và cả 32 file
  nguồn trùng blob của commit `f9e84aa`. Hash của các pha và binary Linux trùng ở mọi chỗ ghi.
- Báo cáo dựng lại trên máy cục bộ bằng công cụ của chính commit `f9e84aa` trùng báo cáo Kaggle ở mọi giá trị, chỉ khác
  đường dẫn thư mục. Phải dùng đúng commit này vì `rp_bit_protocol.py` đã được sửa sau đó cho S6.
- Biên nhận: `logs/a4_rpbit_lattice_20261128/heldout_receipt.json`. Verdict và báo cáo ở
  `results/a4_rpbit_lattice_kaggle_20261128/` và `reports/a4_rpbit_lattice_kaggle_20261128/heldout_lattice/` (gồm
  `TABLE2_STYLE.md`). Chúng chỉ có trên máy. Kho trial thô 2,53 GB nằm trong
  `C:\Users\Long\Downloads\notebookdeb7b210eb_output`.

**Kết quả theo luật đã chốt** (RP-BIT* trừ lưới; trong ngoặc là cận một phía 95%). Tiêu chí 1 **đạt**.

| Nhánh lưới | PSR RP-BIT* / lưới | ΔPSR (điểm %) | Cặp | d (J₃₀ gộp) | Kết cục |
|---|---|---|---:|---|---|
| `lattice_c4_l33` | 250/250 / 235/250 | +6,0 [+2,0; +12,0] | 235 | −0,050% [−0,064%; −0,037%] | **A** |
| `lattice_safe_l33` | 250/250 / 250/250 | 0 [0; 0] | 250 | −0,068% [−0,129%; −0,031%] | **C** |

**Hướng paper: `keep_inconclusive`**, do `lattice_safe_l33` quyết định. Theo luật đã chốt, giữ câu chuyện hiện tại và
báo cáo phép so với lưới là **chưa kết luận**.

- **`lattice_safe_l33` là C.** J₃₀ gộp của RP-BIT* thấp hơn 0,068%, nhưng cận trên (−0,031%) không đủ cho A, còn cận
  dưới (−0,129%) vượt biên −0,1% của B. RP-BIT* tốt hơn ở 210/250 slot, bằng ở 29 và kém ở 11. Chênh lệch vượt 0,1% ở 35
  slot nghiêng về RP-BIT* và 1 slot nghiêng về lưới.
- **`ridge_pass_151007` phân tán mạnh.** So với lưới, J₃₀ của RP-BIT* tốt hơn khoảng 1% ở bốn planner seed, nhưng kém
  1,79% ở seed 1516004. Đây là chênh lệch lớn nhất theo mỗi chiều. Bản đồ này được giữ nguyên trong mọi phép tính.
- **`lattice_c4_l33` là A chỉ nhờ PSR.** Điều kiện d của A không đạt: cận trên −0,037% không dưới −0,1%. Nhánh này hỏng
  15/250 lượt vì đường lưới không an toàn, đúng ở mọi planner seed của `ridge_pass_151007`, `ridge_pass_151010` và
  `mixed_obstacles_151005`. Nó trùng nghiệm khởi tạo của RP-BIT* ở 250/250 slot; BIT* cải thiện nghiệm khởi tạo trung bình 0,055%.

**Thời gian** (chỉ mô tả, không quyết định kết cục). Lưới nhanh hơn RP-BIT* ở **mọi cặp**, và cận trên của
T(lưới) − T(RP-BIT*) đều âm. Tỉ số là RP-BIT* / lưới:

| Nhánh lưới | Cặp | Time RP-BIT* / lưới (s) | Tỉ số trung bình | Tỉ số trung vị | TB nhân theo cặp |
|---|---:|---|---:|---:|---:|
| `lattice_c4_l33` | 235 | 0,782 / 0,152 | 5,14 | 4,77 | 4,99 |
| `lattice_safe_l33` | 250 | 0,798 / 0,169 | **4,71** | **4,39** | 4,55 |

Khi nói "khoảng 4,4 lần" là nói tỉ số trung vị. Bản kế hoạch S6 ghi 4,39 cạnh hai thời gian trung bình 0,169 s và 0,798 s;
tỉ số của hai trung bình đó là 4,71. Bản kế hoạch đó đã khóa nên không sửa.

So với `lattice_safe_l33`, từng họ (RP-BIT* trừ lưới; tỉ số Time là RP-BIT* / lưới):

| Họ | d (J₃₀) | APL | PRI | Tỉ số Time |
|---|---:|---:|---:|---:|
| traversable_hill | −0,004% | 0,00% | −0,01% | 4,50 |
| ridge_pass | −0,092% | −1,92% | +3,14% | 3,13 |
| rolling_terrain | −0,052% | +0,76% | −1,09% | 5,19 |
| narrow_passage | −0,103% | +0,09% | 0,00% | 5,59 |
| mixed_obstacles | −0,036% | +0,56% | −0,53% | 5,28 |

Ở `ridge_pass`, RP-BIT* đi ngắn hơn nhưng PRI cao hơn lưới 3,14%. Vì vậy **không được nói RP-BIT* tốt hơn lưới ở mọi
chỉ số**.

**So với SEM-RRT*** (chỉ mô tả ở lượt này): SEM / RP-BIT* = 4,678 / 0,800 = 5,85 trên 248 cặp, RP-BIT* nhanh hơn ở
248/248 cặp và đạt 10/10 kiểm tra của mục 5.3. SEM không an toàn ở 2/250 lượt (`mixed_obstacles_151006`) và chạm trần 20 s
ở 1 lượt.

**Bảng theo kiểu Table II của bài SEM-RRT*** (trung bình ± độ lệch chuẩn trên các đường hợp lệ của từng nhánh, không
ghép cặp; bản đủ theo họ ở `TABLE2_STYLE.md`):

| Phương pháp (250 lượt) | PSR ↑ | APL [m] ↓ | PRI ↓ | STI ↓ | Time [ms] ↓ |
|---|---:|---:|---:|---:|---:|
| SEM-RRT* | 99,2% (248/250) | 40,15 ± 8,28 | 3,87 ± 2,87 | 0,075 ± 0,076 | 4678 ± 3403 |
| RP-BIT* | **100%** (250/250) | 39,89 ± 8,27 | 3,87 ± 2,86 | 0,003 ± 0,009 | 798 ± 298 |
| `lattice_c4_l33` | 94% (235/250) | 39,57 ± 7,98 | 3,61 ± 2,47 | 0,003 ± 0,009 | 152 ± 29 |
| `lattice_safe_l33` | **100%** (250/250) | 39,92 ± 8,18 | 3,84 ± 2,74 | 0,003 ± 0,009 | 169 ± 34 |

APL, PRI và Time thấp của `lattice_c4_l33` **không so trực tiếp được**: nhánh này bỏ ba bản đồ mà nó không giải được.

**So với dự đoán ghi trước** (mục 7):
- Đúng: tiêu chí 1 đạt, `lattice_safe_l33` có PSR 250/250, d nằm trong khoảng −0,05% đến −0,13%, `c4` hỏng 6% ở
  `ridge_pass` và `mixed_obstacles`, và phiên mất 2–3 giờ. Hai kết cục C và A đều nằm trong các khả năng đã nêu.
- Lưới nhanh hơn 4,4–4,7 lần, gần mức "khoảng 5 lần" đã dự đoán.

**Giới hạn.** Kết quả này chỉ so RP-BIT* với hai planner lưới do dự án tự dựng, trên địa hình tổng hợp. Kết cục C không
chứng minh hai phương pháp tương đương, cũng không chứng minh RP-BIT* tốt hơn. Dù thế nào, paper cũng không được viết
RP-BIT* "nhanh nhất".
