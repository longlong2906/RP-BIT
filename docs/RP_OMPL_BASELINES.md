# RP-BIT* so với planner OMPL cùng J₃₃ và SEM-RRT* + rpRefine — `rp_ompl_v1` (S6)

Thí nghiệm này trả lời hai câu hỏi mà reviewer nhiều khả năng sẽ đặt ra trước khi đọc kết quả của RP-BIT*:

1. Các planner chuẩn, cùng tối ưu J₃₃ trong cùng miền an toàn, có nhanh bằng RP-BIT* không?
2. Phần hơn SEM-RRT* đến từ bộ tìm kiếm, hay chỉ từ `rpRefine`?

Kế hoạch được người dùng duyệt ngày 29/11/2026. Tài liệu mô tả planner, phần dùng chung, lập luận đúng đắn, cách chạy,
luật chấm, kết quả dev trên bản đồ **đã thấy**, bản kế hoạch held-out trên Kaggle và kết quả của lượt đó: cả chín so
sánh đạt W, tức `joint_claim` (mục 9).

RP-BIT* là nhánh `a5_rpbit_l33_w4000` (`docs/A5_RP_BITSTAR.md`). Thí nghiệm không sửa RP-BIT*, A4, SEM-RRT*, baseline
lưới hay mã nguồn OMPL.

## 1. Các nhánh

12 nhánh, mỗi slot chạy đủ 12:

| Nhóm | Nhánh | Vai trò |
|---|---|---|
| Chính | `a5_rpbit_l33_w4000` | RP-BIT* |
| OMPL gốc | `ompl_bit_l33`, `ompl_abit_l33`, `ompl_ait_l33`, `ompl_irrt_l33` | chấm |
| OMPL + refine | như trên, thêm hậu tố `_refine` | chấm |
| SEM-RRT* + refine | `sem_refine_l33` (kind `sem_refine`, `docs/A4_RP_BITSTAR.md` mục 6.9) | chấm |
| Mốc | `sem_native` (C++, tự dừng), `lattice_safe_l33` (`docs/RP_LATTICE_BASELINE.md`) | chỉ mô tả |

Ba nhánh mốc và chính có cấu hình trùng với held-out lưới (S5). `sem_refine_l33` trùng với dev factorial.

**Vì sao không có EIT\*.** Trong OMPL 1.7.0, EIT* chấp nhận một cạnh bằng các phép kiểm trạng thái rời rạc
(`EITstar::isValidAtResolution`), và không bao giờ gọi `checkMotion`. Miền an toàn của dự án là miền quét: SEM, footprint
và độ dốc phải đạt trên **toàn bộ** đoạn. Nếu không sửa thuật toán, EIT* không bảo đảm điều này. Người dùng chọn thay EIT*
bằng ABIT*. BIT*, ABIT*, AIT* và Informed RRT* đều gọi `checkMotion` trước khi nhận một cạnh vào cây.

## 2. Planner `rp_ompl`

Mã: `src/RpOmpl.cpp`, `include/terrain25d/RpOmpl.hpp`, worker `apps/RpOmplWorker.inc`. Một kind cho cả bốn planner; request
chỉ có `{planner, refine, window_samples}`.

### 2.1 Phần dùng chung với RP-BIT\*

| Thành phần | Cách dùng |
|---|---|
| J = L_H + 33 · E/40 | `RpObjective`, cùng bộ tích phân cạnh một lượt |
| Miền an toàn | `SafetyPolicy(map, field, 40, 35)`, kiểm trên mọi cạnh qua `checkMotion` |
| C2 | kiểm tra nhanh độ dốc (`RpA5SlopeEnvelope` + `rpA5RejectionReason`): cùng kết luận, chỉ bỏ phép tính độ dốc chi tiết ở các cạnh chắc chắn đạt |
| `rpRefine` và C3 (nhánh `_refine`) | tùy chọn mặc định; refine nghiệm đầu, rồi chỉ khi chi phí gốc giảm ≥ 0,1% so với lần refine trước, và luôn refine trước khi cửa sổ có thể đóng |
| Trường rủi ro | container nhị phân, như A5 |
| Đồng hồ | bắt đầu trước khi dựng `SafetyPolicy`; mọi phần dựng và refine đều nằm trong đồng hồ |

Dùng chung C2 và C3 làm baseline **mạnh hơn**, nên chênh lệch thời gian còn lại phản ánh phần tìm kiếm của RP-BIT*: risk
potential và bộ lấy mẫu dựa trên nó, C1 và C4.

### 2.2 Phần baseline không dùng

- **Risk potential:** tắt (`potential = false`). Cận dưới là khoảng cách thẳng 3D, đúng cho J vì λ ≥ 0 và rủi ro ≥ 0.
- **Bộ lấy mẫu:** `TerrainInformedSampler`, tức loại mẫu theo cận 3D trên ellipse **hoặc trên atlas các ô SEM an toàn**.
  Cách này mạnh hơn bộ lấy mẫu mặc định của OMPL; bài báo phải nêu điều đó.
- **C1 và C4:** không có.

Objective được bọc để đếm số lần lấy mẫu. Lớp bọc chuyển tiếp J, cận của cạnh và cả `costToGo`. Nếu thiếu `costToGo`,
bộ lấy mẫu cũng như phép cắt tỉa của AIT* và Informed RRT* sẽ yếu đi.

### 2.3 Tham số

Đều là mặc định của OMPL hoặc cấu hình đã có trong repo, chọn **trước** khi chạy dev và không tinh chỉnh. Worker ghi lại
tham số OMPL báo sau `setup()`.

| Planner | Cấu hình |
|---|---|
| BIT* | batch 100, rewire 1,1, k-nearest, pruning, không JIT, không đổi batch |
| ABIT* | như BIT*; hệ số phóng đại đầu 10⁶, tỉ lệ phóng đại 10, tỉ lệ cắt ngắn 5 |
| AIT* | batch 100, rewire 1,0, k-nearest, pruning, một đích, không theo dõi nghiệm gần đúng |
| Informed RRT* | range tự động, goal bias 0,05, rewire 1,1, k-nearest, delayed collision checking, informed sampling, tree pruning; không pruned measure, sample rejection hay new-state rejection |

Hai bản vá OMPL có từ trước vẫn giữ nguyên: `patches/ompl-1.7.0-aitstar-paper-formulas.patch` và
`patches/ompl-1.7.0-rrtstar-admissible-terrain-heuristic.patch`. Kaggle áp chúng qua `tools/build_dependencies.py`. Ở phiên
S5, hai bước này thoát 0 và hash của cả ba file đã vá trùng với bản trên máy.

### 2.4 Luật dừng

Dừng khi J đã công bố không giảm ít nhất 0,1% sau **4 000 mẫu đã tìm kiếm**, khi J chạm cận dưới, hoặc khi hết 20 s. Mẫu
được đếm theo đơn vị 100:

| Planner | Một đơn vị |
|---|---|
| BIT*, ABIT* | một batch 100 mẫu yêu cầu (`numBatches()`), như A4 và A5 |
| AIT* | một batch 100 mẫu hợp lệ |
| Informed RRT* | 100 vòng lặp |

Với planner chia batch, batch mới nhất đã rút mẫu nhưng chưa tìm kiếm xong nên chưa được tính, như A5. Một mẫu không phải là
lượng việc như nhau ở mọi planner; vì thế báo cáo cả thời gian, số mẫu và số lần kiểm cạnh. SEM-RRT* dùng 4 000 vòng lặp
và cùng ngưỡng 0,1%.

- **Cận dưới.** AIT* và Informed RRT* không tự dừng khi nghiệm đã đạt cận dưới. Lúc đó không còn mẫu nào để rút. Vì vậy
  phép kiểm xét cả nghiệm đang chờ refine. Bản viết đầu tiên chỉ xét J đã công bố nên AIT* + refine chạy đến hết giờ ở
  ca thử; test bắt được lỗi này trước khi chạy dev.
- **Trần thời gian.** OMPL có thể vượt trần một chút. Không đường nào được công bố sau 20 s. Nếu `rpRefine` xong sau trần,
  nghiệm gốc tìm thấy trước trần được công bố, như A4 và A5.

## 3. Vì sao đúng

- **Mọi cạnh được kiểm bằng `checkMotion`.** Test có hai ca: mọi trạng thái hợp lệ nhưng mọi chuyển động bị từ chối thì
  không planner nào tìm được đường; với tường dày 0, mọi planner phải đi vòng. Kiểm trạng thái rời rạc không thấy được
  bức tường đó.
- **Đường công bố luôn an toàn.** Worker tính lại J và kiểm mọi cạnh bằng `SafetyPolicy` chính xác; sai thì dừng với lỗi,
  không lọc im lặng. Khi ghi kết quả có kiểm toán canonical, rồi validator Python độc lập kiểm lại.
- **Cận và chi phí được kiểm lúc chạy.** Trên mỗi nghiệm thật, worker kiểm cận g, h và cận của từng cạnh không vượt chi
  phí thật, và kiểm chi phí planner báo bằng J của đường. Một vi phạm là lỗi correctness.
- **C2 không đổi phép tìm kiếm.** Với lượng việc cố định, bật hay tắt C2 cho cùng đường, cùng số vòng lặp, cùng số mẫu và
  cùng số lần kiểm cạnh ở cả bốn planner.
- **Validator đối chiếu luật dừng.** `tools/rp_bit_validation.py::_ompl_checks` kiểm cấu hình yêu cầu, cấu hình thực tế,
  lớp OMPL đã chạy, nguồn sự kiện, số đường công bố, và tính lại luật dừng từ nhật ký đơn vị. Lý do dừng ngoài danh sách
  là lỗi.
- **Tiến trình hỏng khác với không tìm được đường.** Cổng của thí nghiệm này hỏng nếu có lượt nào crash, hết giờ giám
  sát, thiếu `worker.json`, hoặc replay thiếu nguồn. Planner hoàn tất mà không có đường vẫn là một kết quả, tính vào PSR.

### AIT\* chậm không phải do adapter

Trên bản đồ thử 8 m × 8 m, AIT* mất khoảng 16 s, còn BIT* khoảng 0,6 s. Một chương trình tạm ngoài repo (29/11/2026,
Windows) kiểm tra nguyên nhân với khoảng 4 800 lần kiểm trạng thái:

| Phép thử | BIT* | AIT* |
|---|---|---|
| J₃₃, `RpObjective` trực tiếp, **không qua adapter** | 1,24 s; 4,3 triệu lần tính cận | 15,90 s; 165,8 triệu |
| Chiều dài thuần của OMPL, đường thẳng bị chặn, trường 32 | 0,53 s; 1,8 triệu | 4,00 s; 81,1 triệu |
| Chiều dài thuần của OMPL, đường thẳng bị chặn, trường 33 | 0,13 s; 1,0 triệu | 3,32 s; 67,0 triệu |

Ở phép thử đầu, AIT* có **đúng** số lần tính chi phí cạnh (688 455) và số lần kiểm cạnh (63 939) như khi chạy qua
adapter. Với chiều dài thuần, không có J của dự án, AIT* vẫn chậm hơn BIT* 8–25 lần. Phần lớn thời gian là tính cận trong
phép tìm kiếm của AIT*, nên tham số của AIT* được giữ nguyên. Đây là ba phép thử nhỏ, không phải kết luận chung về AIT*.

### ABIT\* và Informed RRT\* chậm cũng không phải do adapter

Trên dev (mục 7), ABIT* gốc chạm trần ở 43/75 lượt, trong khi BIT* chỉ chạm trần ở 1/75. Một chương trình tạm ngoài repo
(29/11/2026, Windows, cùng bản đồ thử, cùng seed, đúng 45 batch) so bản chạy trực tiếp với bản qua adapter:

| Planner | Cách chạy | Thời gian | Vòng lặp | Tính chi phí cạnh | Kiểm cạnh |
|---|---|---:|---:|---:|---:|
| BIT* | J₃₃ trực tiếp, không qua adapter | 1,16 s | 237 393 | 74 904 | 51 776 |
| BIT* | qua adapter, C2 tắt / bật | 1,16 / 1,02 s | 237 393 | 74 904 | 51 776 |
| ABIT* | J₃₃ trực tiếp, không qua adapter | 4,06 s | 2 367 494 | 740 615 | 60 798 |
| ABIT* | qua adapter, C2 tắt / bật | 4,24 / 3,76 s | 2 367 494 | 740 615 | 60 798 |

Ba bộ đếm trùng nhau ở cả hai cách chạy, nên ABIT* chậm không phải do adapter. Trong cùng số batch, ABIT* làm khoảng 10 lần
số vòng lặp và số lần tính chi phí cạnh của BIT*. Với chiều dài thuần của OMPL (đường thẳng bị chặn, hai trường), thời
gian của ABIT* chỉ bằng 0,7–1,5 lần BIT*. Ở mỗi batch, ABIT* tìm hai lượt (lượt đầu phóng đại 10⁶), có bật cascading
rewiring, và OMPL không lưu lại chi phí cạnh đã tính. Phép thử không tách riêng ảnh hưởng của từng yếu tố. Tham số của
ABIT* được giữ nguyên.

Informed RRT* gốc chạm trần ở 8/75 lượt. Nhánh này không được chạy trực tiếp để so, nhưng hai số liệu phù hợp với mã OMPL:
- Công thức k-nearest của OMPL (k = 35,9 · ln n) cho trung bình khoảng 286 láng giềng mỗi vòng lặp. Đo được 261 lần tính
  chi phí cạnh mỗi vòng ở lượt hội tụ và 265 ở lượt chạm trần.
- Bộ lấy mẫu không thất bại lần nào ở cả 600 lượt OMPL.

## 4. Mã nguồn và kiểm thử

- **File mới:** `include/terrain25d/RpOmpl.hpp`, `src/RpOmpl.cpp`, `apps/RpOmplWorker.inc`, `cmake/RpOmplTargets.cmake`,
  `tests/integration/rp_ompl_tests.cpp`, `tests/test_rp_ompl_worker.py`, `tools/analyze_rp_bit_ompl.py`,
  `kaggle_a4_rpbit/ompl.py`, `configs/a4_rpbitstar_v1_ompl_dev.json`, `configs/a4_rpbitstar_v1_ompl_kaggle.json`.
- **Sửa file đã có:**
  - `apps/terrain_benchmark.cpp` (1 include, 1 dòng dispatch) và `CMakeLists.txt` (1 include);
  - `tools/rp_bit_protocol.py`, `tools/run_rp_bit.py`, `tools/rp_bit_validation.py`, `tools/sem_exposure_validation.py`;
  - `tests/test_rp_bit_tooling.py`;
  - `kaggle_a4_rpbit/{bootstrap,fairtime,package_notebook,test_bundle}.py`.
- **Không đổi:** `src/RpBit.cpp`, `src/RpBitA5.cpp`, `src/RpLattice.cpp`, `src/OmplIntegration.cpp`, worker replay, OMPL.
- **`rp_ompl_core` (C++):** 8 cấu hình với luật dừng tính lại từ nhật ký, hai ca kiểm cạnh ở mục 3, C2 bật/tắt, trần
  thời gian, cận dưới, start = goal, đầu mút sai, tùy chọn sai, và objective bọc trùng `RpObjective`.
- **`rp_ompl_worker` (Python + worker thật):** 38 ca, gồm 12 lượt thật qua validator nghiêm ngặt, 14 bản ghi bị sửa tay
  đều bị bắt và 12 request sai đều bị từ chối. Tham số OMPL đọc lại được kiểm bằng giá trị ở mục 2.3.
- **Tooling:** 16 ca cho cấu hình, validator và luật W / L / U, gồm crash, thiếu verdict, lượt chạm trần và block bị tách
  qua hai phiên.

## 5. Cách chạy

```powershell
cmake -S . -B build-ompl -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=C:/mingw64/bin/g++.exe `
  -DCMAKE_PREFIX_PATH=D:/BIT_2.5D/.deps/install -DPython3_EXECUTABLE=C:/Users/Long/anaconda3/python.exe
cmake --build build-ompl --parallel 3
ctest --test-dir build-ompl -L rp_bit --output-on-failure -j 1
python -B tools/run_rp_bit.py run --phase dev_ompl --config configs/a4_rpbitstar_v1_ompl_dev.json `
  --output results/<thư mục> --worker build-ompl/terrain_benchmark.exe `
  --bridge build-ompl/libterrain_compare_c.dll --full-validation
python -B tools/analyze_rp_bit.py --input results/<thư mục>/dev_ompl --output reports/<thư mục>/dev_ompl
python -B tools/analyze_rp_bit_ompl.py --input results/<thư mục>/dev_ompl --report reports/<thư mục>/dev_ompl `
  --output reports/<thư mục>/dev_ompl
```

`build-ompl` là thư mục build riêng; `build-a5` và `build-lattice` giữ nguyên binary của các lượt trước.

## 6. Luật chấm (viết trước held-out)

**Tiêu chí 1 — toàn vẹn.** Phải đạt hết thì mới được dùng kết quả cho claim:
- đủ 1 800 verdict, 0 lỗi correctness (gồm mọi vi phạm cận và chi phí), mọi tiến trình hoàn tất, mọi replay có nguồn;
- mọi cổng đạt (bộ điều khiển chấm trước held-out);
- `a5_rpbit_l33_w4000`, `sem_refine_l33` và `lattice_safe_l33` được validate nghiêm ngặt trên held-out.

Các nhánh OMPL trên held-out được validate nhanh: đường cuối và đường ở các mốc thời gian. Mọi snapshot của chúng chỉ
được validate nghiêm ngặt trên dev và ở hai cổng. Bài báo phải nêu giới hạn này.

**Chín so sánh được chấm:** RP-BIT* với 4 nhánh OMPL gốc, 4 nhánh OMPL + refine và `sem_refine_l33`. Ghép theo 150
slot, bootstrap bản đồ → seed (20 000 lần, seed 61016), cận một phía 95%:
- ΔPSR = PSR(RP-BIT*) − PSR(L), trên mọi slot;
- d = (ΣJ₃₀(RP-BIT*) − ΣJ₃₀(L)) / ΣJ₃₀(L), trên các cặp cùng an toàn;
- ΔT = thời gian giải trung bình của RP-BIT* trừ của L, trên cùng các cặp đó.

| Kết cục | Điều kiện (xét W trước L) |
|---|---|
| **W** — RP-BIT* dừng sớm hơn, chất lượng không kém | cận dưới ΔPSR ≥ −1 điểm %, cận trên d ≤ +0,1%, cận trên ΔT < 0 |
| **L** — baseline dừng sớm hơn, chất lượng không kém | cận trên ΔPSR ≤ +1 điểm %, cận dưới d ≥ −0,1%, cận dưới ΔT > 0 |
| **U** — đánh đổi hoặc chưa rõ | còn lại, kể cả khi không có cặp nào cùng an toàn |

Lượt chạm trần giữ nguyên thời gian đo được. "Dừng sớm hơn" chỉ nghĩa là kết thúc sớm hơn **theo luật dừng và trần đã
chốt**; bài báo không gọi thời gian của một lượt chạm trần là thời gian hội tụ.

| Kết quả | Claim được phép |
|---|---|
| Cả 9 so sánh đạt W (`joint_claim`) | "Nhanh hơn mọi baseline lấy mẫu trong S6, chất lượng không kém", theo luật dừng và trần trên |
| Có U, không có L (`individual_w_only`) | Chỉ nêu từng so sánh W, ghi rõ cận chưa hiệu chỉnh đa so sánh, và báo cáo mọi so sánh U |
| Có bất kỳ L nào (`no_general_speed_claim`) | Không có claim tốc độ tổng quát; nêu baseline nhanh hơn và xem lại đóng góp với người dùng |

Claim chung cần cả chín so sánh cùng đạt W (kiểm định giao–hợp), nên không cần hiệu chỉnh. Dù kết quả thế nào, **không
viết "nhanh nhất"**: ở S5, `lattice_safe_l33` nhanh hơn RP-BIT* khoảng 4,4 lần. PUTN không thuộc S6; S4 được báo cáo
riêng, kể cả tiêu chí APL không đạt.

**Chỉ mô tả, không chấm:** so với SEM-RRT* gốc và `lattice_safe_l33` (không chấm lại luật của S5); từng planner gốc so với
bản + refine; J theo thời gian; số lượt chạm trần; số mẫu và số lần kiểm cạnh; tỉ số thời gian theo trung bình, trung vị
và trung bình nhân; J₃₃ cuối; thời gian trước solve; và CPU của từng phiên cùng các block bị tách qua hai phiên.

**Hai lưu ý về `sem_refine_l33`:**
- Một bước refine xong sau trần 20 s không được công bố, nên lượt đó có thể kết thúc kém hơn SEM-RRT* gốc. Báo cáo đếm
  các lượt có bước sau trần.
- Phần trước solve gồm cả dữ liệu SEM-RRT* đã nạp và dữ liệu replay nạp lại. Vì vậy chỉ thời gian giải được chấm.

## 7. Kết quả dev trên bản đồ đã thấy (29/11/2026)

**Không phải bằng chứng cho held-out:** bản đồ đã được dùng khi phát triển RP-BIT*, và thời gian đo trên Windows. Pha
`dev_ompl` gồm bản đồ 41001–41003 × planner seed 416001–416005 × 5 họ × 12 nhánh = **900 lượt**, mọi nhánh được validate
nghiêm ngặt.

- **Kết quả chung:** 900/900 lượt thành công, 0 lỗi correctness, 0 vi phạm cận hay chi phí, mọi tiến trình hoàn tất, 0 đường
  công bố sau trần. `smoke_ompl_dev`: 83/84 thành công, 0 lỗi correctness; lượt hỏng là SEM-RRT* trên
  `nodata_thin_obstacle` (`missing_sem_support`, trần 2 s).
- **Không ảnh hưởng đến nhánh cũ:** đường cuối của `sem_native`, `a5_rpbit_l33_w4000` và `lattice_safe_l33` trùng **từng
  byte** với dev S5 (`results/a4_rpbit_lattice_dev_20261128`) ở 75/75 slot mỗi nhánh.
- **Dựng bài toán thừa** (`problem_s`): trung vị khoảng 0,24 ms, tối đa 2,4 ms, không đáng kể.

Mọi nhánh có PSR 75/75. d = (ΣJ₃₀(RP-BIT*) − ΣJ₃₀(L)) / ΣJ₃₀(L), với cận một phía 95% trong ngoặc; d < 0 nghĩa là RP-BIT*
tốt hơn. RP-BIT* mất trung bình **0,430 s** và nhanh hơn ở 75/75 cặp của cả chín so sánh. Cột "Chạm trần" đếm các lượt dừng
vì `TIME_BUDGET`.

| Baseline L | Time TB (s) | Time L / RP-BIT* | d | Chạm trần | Kết cục trên dev |
|---|---:|---:|---|---:|---|
| `ompl_bit_l33` | 5,462 | 12,7 | −0,336% [−0,392, −0,287] | 1 | W |
| `ompl_abit_l33` | 16,362 | 38,1 | −0,357% [−0,434, −0,293] | 43 | W |
| `ompl_ait_l33` | 19,923 | 46,4 | −0,720% [−0,960, −0,511] | 74 | W |
| `ompl_irrt_l33` | 14,942 | 34,8 | −0,168% [−0,212, −0,128] | 8 | W |
| `ompl_bit_l33_refine` | 1,751 | 4,1 | +0,014% [−0,005, +0,046] | 0 | W |
| `ompl_abit_l33_refine` | 6,405 | 14,9 | +0,011% [−0,009, +0,044] | 2 | W |
| `ompl_ait_l33_refine` | 15,968 | 37,2 | +0,010% [−0,010, +0,038] | 33 | W |
| `ompl_irrt_l33_refine` | 9,914 | 23,1 | +0,016% [−0,001, +0,045] | 0 | W |
| `sem_refine_l33` | 2,905 | 6,8 | +0,010% [−0,020, +0,044] | 0 | W |

Cột "Time L / RP-BIT*" là tỉ số của hai thời gian trung bình. Nhánh chỉ mô tả:
- `sem_native`: 2,731 s, d = −0,650%;
- `lattice_safe_l33`: 0,085 s, nhanh hơn RP-BIT* khoảng 5 lần ở mọi cặp, d = −0,133%.

**Đọc kết quả:**
- **Chất lượng:** khi có `rpRefine`, baseline có J₃₀ **ngang RP-BIT\***, và nhỉnh hơn khoảng 0,01–0,02% theo ước lượng
  điểm. Điều này đúng với cả bốn planner OMPL và SEM-RRT*. Không có refine, J₃₀ của các planner OMPL kém RP-BIT* 0,17–0,72%.
- **Thời gian:** trên dev, khác biệt còn lại so với các nhánh có refine là RP-BIT* dừng sớm hơn. Cặp gần nhất là
  `ompl_bit_l33_refine`, chậm hơn khoảng 4 lần.
- **Lượt chạm trần:** 161/600 lượt OMPL. Thời gian của các lượt này bị chặn ở trần, không phải thời gian hội tụ.
- **Vượt trần:** 12 lượt AIT* (10 gốc, 2 refine) vượt 20 s hơn 10 ms, nhiều nhất 111 ms; không đường nào được công bố sau
  trần.

Không tham số nào của baseline hay RP-BIT* bị đổi sau khi xem dev.

**Ước tính phiên Kaggle.** Dùng thời gian giải trên dev nhân 1,75–2 (chặn ở trần), cộng chi phí mỗi lượt và thời gian
validate đo ở S5 hoặc trên dev. Riêng máy Kaggle chỉ chậm hơn 1,2–1,6 lần (đo trên các lượt cổng giống nhau của S5); phần
còn lại là chênh lệch giữa bản đồ dev và held-out. Với 150 slot, ước tính từ cổng `gate_ompl` trên máy này cho khoảng
6,8 giờ thu thập:

| | 150 slot | 100 slot |
|---|---:|---:|
| Thu thập | 6,3–6,8 giờ | 4,2–4,5 giờ |
| Cả phiên | khoảng 10–11 giờ | khoảng 7–8 giờ |
| Cả phiên, nếu mọi lượt OMPL chạm trần | 12,6 giờ | 8,8 giờ |

Mức này vượt mốc 8 giờ của kế hoạch và trần 9 giờ của controller. Trước khi chốt kế hoạch, người dùng được hỏi và chọn **giữ 150
slot, chia hai phiên** (29/11/2026), thay vì giảm còn 2 planner seed. Thu thập dự kiến kết thúc sau 7,7–8,2 giờ, sát mốc
ngừng nhận lượt mới (8h15), nên vài slot cuối có thể chạy ở phiên 2.

## 8. Chốt kế hoạch held-out trên Kaggle (29/11/2026; đã chạy, kết quả ở mục 9)

- **Bản kế hoạch:** `logs/a4_rpbit_ompl_20261129/registration.json` (sha256 `f43ed512…`), viết bằng `write_registration.py`
  trong cùng thư mục, khi chưa có lượt held-out nào. Bản kế hoạch khóa 46 file nguồn: 32 file của S5 (6 file đã sửa cho thí
  nghiệm này) và 14 file của planner OMPL, worker replay, hai bản vá OMPL cùng script áp vá.
- **Cấu hình:** `configs/a4_rpbitstar_v1_ompl_kaggle.json` (sha256 `13a8e7d1…`).
- **Bộ điều khiển:** `kaggle_a4_rpbit/ompl.py`; từ chối chạy nếu một hash lệch.

| Mục | Nội dung |
|---|---|
| Đầu vào | 5 họ × seed bản đồ 161001–161010 × planner seed 1616001–1616003 = 150 slot |
| Pha | `smoke_ompl` 84, `gate_ompl` 60 (seed 51001, 20 s), `heldout_ompl` 1 800 lượt |
| Thực thi | Kaggle, 1 làn trên CPU 0, mỗi lúc một lượt; validate trên 4 lõi; 41 nhóm CTest |
| Cổng | đủ verdict, 0 lỗi correctness, RP-BIT* thành công ở mọi lượt, mọi tiến trình hoàn tất; SEM Python/C++ trùng bit 10/10 |
| Chấm | `tools/analyze_rp_bit.py` và `tools/analyze_rp_bit_ompl.py`, theo mục 6 |

**Hai phiên.** Một phiên ngừng nhận lượt mới ở 8h15 và dừng mọi bước ở 8h45. Phiên sau khôi phục đúng runtime của phiên
trước, không chạy lại lượt đã bắt đầu và giữ các verdict đã ghi. Vì controller kiểm thư viện hệ thống và môi trường Python,
phiên 2 cần cùng Environment Kaggle. Báo cáo ghi CPU của từng phiên và các block bị tách; mọi cặp của chúng đều được giữ.

**Các bản kế hoạch đã dùng.** Năm held-out A5 và lưới (S1–S5) được đánh dấu `spent`. Mọi hash nguồn mà chúng khóa đều trùng blob
tại commit tương ứng (`245f712`, `8a02b01`, `b432f0c`, `f268177`, `f9e84aa`). So với S5, chỉ 6 file nêu ở mục 4 thay đổi.

**Chạy thử trên Windows** (không phải bằng chứng; chi tiết trong `seen_before_registration.txt`):
- Smoke 83/84 và cổng 60/60 thành công, 0 lỗi correctness. Cả hai cổng đạt; SEM Python và C++ trùng 10/10.
- Diễn tập hai phiên trên `smoke_ompl`: runner dừng nhận lượt giữa chừng, lần sau bị tắt khi đang validate, rồi chạy tiếp.
  Không lượt nào bị chạy lại, các verdict đã ghi giữ nguyên và phần thiếu được validate đủ. Diễn tập chạy trên Windows, nên
  **chưa kiểm** cách controller dừng tiến trình và xuất dữ liệu trên Kaggle.

**Seed mới.** `scan_seeds.py` tìm bằng ripgrep trong nội dung của 451 145 file và trong mọi tên file, thư mục. Nó bỏ qua
`.git`, `.deps`, thư mục build và cache Python, và không giải nén các file nén. Nó chạy sau một bài tự kiểm tra có kết quả
biết trước. Ngoài các file của S6, các số này chỉ xuất hiện trong mã SHA-256, một bộ đếm và phần giây của mốc giờ. Năm thư
mục báo cáo A3 (28–30/9/2026) không đọc được; chúng có trước mọi dải seed RP-BIT*. Kết quả đầy đủ nằm trong
`seed_novelty_scan.txt`.

**Dự đoán ghi trước** (sau dev, trước held-out):
- Tiêu chí 1 đạt; PSR của mọi nhánh gần nhau và không quyết định kết cục.
- Bốn nhánh OMPL gốc: W. d khoảng −0,15% đến −0,4% với BIT*, ABIT* và Informed RRT*, khoảng −0,6% đến −1,2% với AIT*.
- Nhánh OMPL có refine và `sem_refine_l33`: J₃₀ ngang RP-BIT* trong khoảng 0,05%. W là kết cục dễ xảy ra nhất ở từng so
  sánh, nên nhiều khả năng đạt `joint_claim`. Rủi ro chính là U: một vài slot mà RP-BIT* chọn đường kém hơn có thể đẩy cận
  trên của d vượt +0,1%. Không dự đoán kết cục L.
- RP-BIT* khoảng 0,75–0,9 s. Thời gian trung bình của baseline so với RP-BIT*: BIT* khoảng 11–12 lần (bản refine 4),
  ABIT* 22–25 (14), AIT* 23–27 (23–26), Informed RRT* 23–27 (22), `sem_refine_l33` 5–7. `lattice_safe_l33` chỉ mất
  khoảng 0,2 lần thời gian của RP-BIT*, tức RP-BIT* **chậm hơn** lưới, như ở S5.
- Nhiều lượt AIT*, ABIT* và Informed RRT* sẽ chạm trần. Ở các nhánh đó, tỉ số thời gian chỉ là cận dưới so với thời gian
  đến khi hội tụ.
- Cả thí nghiệm khoảng 10–11 giờ, chia hai phiên.

## 9. Kết quả held-out trên Kaggle (29–30/11/2026)

**Lượt chạy và kiểm chứng.**
- Kernel `notebooka041f3f556`, hai phiên trên cùng loại CPU Xeon 2,2 GHz, 8,82 giờ và 2,33 giờ theo log:
  - **Phiên 1** dựng, kiểm thử, chạy cổng và thu thập **đủ 1 800 lượt** (6,84 giờ, xong sau 8,16 giờ). Phiên dừng ở
    `PAUSED_TIME` khi đang validate nhanh, đúng kế hoạch, với 614 verdict.
  - **Phiên 2** chỉ validate và lập báo cáo, trên ảnh Docker đã ghim `7de5e149…`, và kết thúc ở `DONE`. Notebook chỉ khác
    bản giao ở dòng `PREVIOUS_OUTPUT`.
- Cổng trên Linux: 41/41 nhóm CTest. `smoke_ompl` thành công 83/84 (lượt hỏng là SEM-RRT* trên `nodata_thin_obstacle`,
  trần 2 s), `gate_ompl` 60/60, 0 lỗi correctness. SEM Python và C++ trùng từng bit 10/10.
- Held-out: đủ 1 800/1 800 verdict, 0 lỗi correctness, 1 799 lượt thành công. Mỗi lượt bắt đầu đúng một lần trên CPU 0 và
  thoát 0; không lúc nào hai lượt chạy cùng nhau. RP-BIT*, `sem_refine_l33` và `lattice_safe_l33` được validate nghiêm
  ngặt, 150 lượt mỗi nhánh. Các nhánh OMPL chỉ được validate nhanh (mục 6).
- **Phiên 2 không đổi dữ liệu thô.** Băm từng file trong hai kho `campaign.tar.gz` cho thấy cả 143 812 mục của
  `heldout_ompl/trials` và 614 verdict cũ trùng từng byte; phiên 2 không có thư mục thu thập nào. Nó chỉ thêm 1 186 verdict
  nhanh, 450 verdict nghiêm ngặt, log và báo cáo. Trong bốn file bị thay, ba file ghi trạng thái, phần cứng và tài nguyên;
  `manifest.json` chỉ thêm một mục vào `sessions`. Biên bản chạy, các cổng và `linux_runtime.tar` trùng ở hai phiên. Không
  block nào bị tách (0/150).
- Biên bản chạy ghi lúc 17:09:26 UTC ngày 29/11, trước lượt held-out đầu tiên (17:12:46). Bản kế hoạch, cấu hình và
  cả 46 file nguồn trùng blob của commit `0a6eadd`. Hash của các pha và binary Linux trùng ở mọi chỗ ghi.
- Báo cáo dựng lại trên máy cục bộ bằng công cụ của commit `0a6eadd` trùng báo cáo Kaggle ở mọi giá trị, chỉ khác đường
  dẫn thư mục. Một chương trình riêng, không dùng mã dự án, ra cùng chín kết cục: giá trị điểm trùng, các cận chỉ lệch do
  nhiễu bootstrap. Cả 43 kiểm tra dữ liệu đều đạt.
- Biên nhận: `logs/a4_rpbit_ompl_20261129/heldout_receipt.json`. Verdict và báo cáo ở
  `results/a4_rpbit_ompl_kaggle_20261129/` và `reports/a4_rpbit_ompl_kaggle_20261129/heldout_ompl/` (gồm
  `TABLE2_STYLE.md`). Chúng chỉ có trên máy. Kho trial thô 3,07 GB nằm trong
  `C:\Users\Long\Downloads\notebooka041f3f556_session2_output`; dữ liệu phiên 1 nằm cạnh đó, trong
  `notebooka041f3f556_output`.

**Kết quả theo luật đã chốt** (RP-BIT* trừ baseline; trong ngoặc là cận một phía 95%). Tiêu chí 1 **đạt** và cả chín
so sánh là **W**, nên kết quả là **`joint_claim`**: RP-BIT* dừng sớm hơn mọi baseline lấy mẫu trong S6, chất lượng không
kém, theo luật dừng và trần 20 s đã chốt.

RP-BIT* mất trung bình **0,831 s** (trung vị 0,781, tối đa 2,135). RP-BIT* và cả chín baseline đều đạt PSR 150/150, nên
ΔPSR = 0. RP-BIT* dừng sớm hơn ở 150/150 cặp của mọi so sánh. Cột "Chạm trần" đếm các lượt dừng vì `TIME_BUDGET`.

| Baseline L | d (J₃₀) | Time L (s) | Time L / RP-BIT*: TB; trung vị; TB nhân | ΔT (s) | Chạm trần | Kết cục |
|---|---|---:|---|---|---:|---|
| `ompl_bit_l33` | −0,374% [−0,429; −0,326] | 10,252 | 12,34; 11,90; 10,93 | −9,422 [−10,479; −8,365] | 21 | **W** |
| `ompl_abit_l33` | −0,430% [−0,506; −0,363] | 19,421 | 23,38; 25,61; 24,34 | −18,591 [−18,901; −18,236] | 134 | **W** |
| `ompl_ait_l33` | −0,687% [−0,825; −0,566] | 20,011 | 24,09; 25,61; 25,23 | −19,180 [−19,237; −19,121] | 150 | **W** |
| `ompl_irrt_l33` | −0,262% [−0,329; −0,210] | 20,002 | 24,08; 25,61; 25,22 | −19,172 [−19,228; −19,113] | 150 | **W** |
| `ompl_bit_l33_refine` | −0,002% [−0,013; +0,006] | 3,664 | **4,41; 4,39; 4,25** | −2,833 [−3,147; −2,535] | 0 | **W** |
| `ompl_abit_l33_refine` | −0,000% [−0,007; +0,006] | 14,309 | 17,23; 19,58; 16,79 | −13,478 [−14,528; −12,410] | 22 | **W** |
| `ompl_ait_l33_refine` | −0,004% [−0,010; +0,002] | 20,005 | 24,09; 25,61; 25,23 | −19,175 [−19,231; −19,116] | 149 | **W** |
| `ompl_irrt_l33_refine` | +0,002% [−0,003; +0,008] | 19,923 | 23,99; 25,61; 25,12 | −19,092 [−19,165; −19,015] | 127 | **W** |
| `sem_refine_l33` | +0,004% [−0,005; +0,010] | 5,624 | 6,77; 4,93; 5,51 | −4,794 [−5,679; −3,966] | 2 | **W** |

**Đây là tỉ số thời gian dừng, không phải thời gian đạt cùng chất lượng.** Bảng dưới so J₃₀ ở **cùng mốc thời gian** T:
d(T) = ΣJ₃₀(RP-BIT* lúc T) / ΣJ₃₀(L lúc T) − 1, đơn vị %, trên các slot mà cả hai đã có đường an toàn lúc T. Số slot ghi
trong ngoặc khi ít hơn 150. Mọi ô khớp `report.json`; luật không chấm bảng này.

| T (s) | `sem_refine_l33` | `ompl_bit_l33_refine` | `ompl_abit_l33_refine` | `ompl_ait_l33_refine` | `ompl_irrt_l33_refine` |
|---:|---:|---:|---:|---:|---:|
| 0,25 | −0,867 (136) | −0,833 (136) | −0,484 (136) | −0,770 (136) | −10,629 (2) |
| 0,5 | −0,526 | −0,159 | −0,211 | −0,521 | −1,228 (139) |
| 1 | −0,013 | −0,036 | −0,086 | −0,350 | −0,926 (146) |
| 2 | −0,004 | −0,019 | −0,023 | −0,154 | −0,137 |
| 5 | +0,001 | −0,002 | −0,012 | −0,046 | −0,028 |
| 10 | +0,003 | −0,002 | −0,003 | −0,022 | −0,013 |
| 20 | +0,004 | −0,002 | −0,000 | −0,004 | +0,002 |

- **RP-BIT\* có đường đầu tiên muộn hơn bốn trong năm nhánh này.** Thời điểm trung bình do worker ghi là 0,221 s, so với
  0,016 s ở `sem_refine_l33`, 0,13–0,14 s ở BIT*, ABIT* và AIT* + refine, và 0,376 s ở Informed RRT* + refine. Ở 0,25 s,
  RP-BIT* mới có đường an toàn ở 136/150 slot, còn bốn nhánh đầu trong bảng đã có ở cả 150.
- **Khoảng cách chất lượng thu hẹp nhanh.** Ở 1 s, RP-BIT* chỉ tốt hơn `sem_refine_l33` 0,013% và `ompl_bit_l33_refine`
  0,036%. Từ 5 s, chênh lệch với hai nhánh này không quá 0,004%. Khi nêu tỉ số 4,41 hoặc 6,77 lần, paper phải nói rõ đó
  là thời gian **dừng** theo luật đã chốt.

**Đọc kết quả:**
- **Có refine thì chất lượng ngang nhau.** Với năm nhánh có refine, |d| ≤ 0,004% và cận trên lớn nhất là +0,010%, nên ưu
  thế của RP-BIT* chỉ là dừng sớm hơn. RP-BIT* kém hơn quá 0,1% ở đúng một slot, và cùng một slot với cả năm nhánh:
  `ridge_pass_161005`, planner seed 1616003 (kém 0,11–0,13%).
- **So với planner OMPL gốc,** J₃₀ của RP-BIT* thấp hơn 0,26–0,69%.
- **Nhiều lượt OMPL chạm trần (753/1 200).** Với nhánh có lượt chạm trần, tỉ số thời gian chỉ là cận dưới so với thời gian
  đến khi hội tụ.
- **Vượt trần:** 28 lượt OMPL vượt 20 s hơn 10 ms (18 AIT*, 9 AIT* + refine, 1 ABIT* + refine), nhiều nhất 157 ms. Không
  đường OMPL nào được công bố sau trần. Lượt ABIT* + refine đó (`rolling_terrain_161009`, seed 1616003) kết thúc ở 20,081 s
  với lý do `CONVERGED_NO_IMPROVEMENT`. Vì vậy `OMPL_VERDICT.md`, vốn đếm các lượt từ 20 s trở lên, ghi 23 thay vì 22.
- **`sem_refine_l33`** có 2 lượt mà một bước refine xong sau trần (kết thúc ở 20,651 s và 20,771 s). Bước đó không được
  công bố, và J₃₀ cuối của cả hai lượt vẫn thấp hơn SEM-RRT* gốc.
- **Tính cả phần trước solve,** `ompl_bit_l33_refine` mất 3,921 s và RP-BIT* mất 1,080 s, tức 3,63 lần. Phần trước solve
  của `sem_refine_l33` gồm hai lần nạp dữ liệu, nên không so trực tiếp được (mục 6).

**Ảnh hưởng của `rpRefine`** (chỉ mô tả). Ở **mọi** cặp, bản có refine có J₃₀ thấp hơn bản gốc, ít nhất 0,044%. Tính gộp,
J₃₀ giảm 0,264–0,683% ở các planner OMPL và 0,622% ở SEM-RRT*. BIT* dừng sớm hơn nhiều (10,252 → 3,664 s), ABIT* cũng sớm
hơn (19,421 → 14,309 s). AIT* và Informed RRT* phần lớn vẫn chạm trần. SEM-RRT* chậm hơn một chút (5,179 → 5,624 s).

**So với SEM-RRT*** (chỉ mô tả):
- SEM / RP-BIT* = 5,179 / 0,832 = 6,22 trên 149 cặp (trung vị 4,51; TB nhân 4,94). RP-BIT* nhanh hơn ở 149/149 cặp và
  d = −0,618% [−0,712; −0,529].
- RP-BIT* đạt 9/10 kiểm tra của mục 5.3. Mục không đạt là mục tiêu ΔPRI < 0 (+0,0003, gần như bằng nhau).
- SEM-RRT* không an toàn ở 1/150 lượt (`mixed_obstacles_161001`, seed 1616003, `missing_sem_support`) và chạm trần 2 lượt.
  Ở slot hỏng, `sem_refine_l33` vẫn thành công vì replay loại 17 đường SEM không an toàn và chỉ công bố đường an toàn. Đây
  là hiệu ứng chọn lọc đã khai báo (`docs/A4_RP_BITSTAR.md` mục 6.9).

**So với lưới** (chỉ mô tả, không chấm lại luật của S5):
- `lattice_safe_l33` **nhanh hơn RP-BIT\*** ở 150/150 cặp: 0,164 s so với 0,831 s. Tỉ số RP-BIT* / lưới là 5,08 theo trung
  bình, 4,75 theo trung vị và 4,92 theo TB nhân.
- J₃₀ của RP-BIT* thấp hơn 0,117% [−0,167; −0,074]. Nó thấp hơn quá 0,1% ở 39 slot và không kém quá 0,03% ở slot nào.
- Ở `ridge_pass`, RP-BIT* đi ngắn hơn 1,30% nhưng PRI cao hơn 2,16%.
- Vì vậy **không viết RP-BIT\* "nhanh nhất"**, cũng không viết RP-BIT* tốt hơn lưới ở mọi chỉ số.

**Bảng theo kiểu Table II của bài SEM-RRT*** (trung bình ± độ lệch chuẩn trên các đường hợp lệ của từng nhánh, không
ghép cặp; chữ đậm là giá trị tốt nhất trước khi làm tròn; bản đủ theo họ ở `TABLE2_STYLE.md`):

| Phương pháp (150 lượt) | PSR ↑ | APL [m] ↓ | PRI ↓ | STI ↓ | Time [ms] ↓ |
|---|---:|---:|---:|---:|---:|
| SEM-RRT* | 99,3% (149/150) | 37,35 ± 3,93 | 3,93 ± 2,33 | 0,082 ± 0,080 | 5179 ± 4354 |
| `sem_refine_l33` | **100%** (150/150) | **37,10 ± 3,92** | 3,95 ± 2,34 | 0,004 ± 0,010 | 5624 ± 4483 |
| RP-BIT* | **100%** (150/150) | 37,12 ± 3,93 | 3,94 ± 2,33 | 0,002 ± 0,008 | 831 ± 269 |
| `lattice_safe_l33` | **100%** (150/150) | 37,17 ± 3,97 | **3,92 ± 2,28** | **0,001 ± 0,005** | **164 ± 28** |
| `ompl_bit_l33` | **100%** (150/150) | 37,28 ± 3,95 | 3,94 ± 2,34 | 0,011 ± 0,019 | 10252 ± 5455 |
| `ompl_abit_l33` | **100%** (150/150) | 37,28 ± 3,96 | 3,94 ± 2,33 | 0,014 ± 0,020 | 19421 ± 1871 |
| `ompl_ait_l33` | **100%** (150/150) | 37,40 ± 4,04 | 3,94 ± 2,31 | 0,015 ± 0,023 | 20011 ± 32 |
| `ompl_irrt_l33` | **100%** (150/150) | 37,22 ± 3,97 | 3,94 ± 2,32 | 0,014 ± 0,019 | 20002 ± 1 |
| `ompl_bit_l33_refine` | **100%** (150/150) | 37,13 ± 3,90 | 3,94 ± 2,34 | 0,003 ± 0,009 | 3664 ± 1659 |
| `ompl_abit_l33_refine` | **100%** (150/150) | 37,13 ± 3,93 | 3,94 ± 2,33 | 0,003 ± 0,009 | 14309 ± 4764 |
| `ompl_ait_l33_refine` | **100%** (150/150) | 37,13 ± 3,92 | 3,94 ± 2,33 | 0,004 ± 0,011 | 20005 ± 21 |
| `ompl_irrt_l33_refine` | **100%** (150/150) | 37,15 ± 3,95 | 3,94 ± 2,33 | 0,004 ± 0,010 | 19923 ± 252 |

Dòng SEM-RRT* chỉ tính trên 149 đường hợp lệ, nên APL, PRI, STI và Time của nó **không so trực tiếp được** với các dòng
khác.

**So với dự đoán ghi trước** (mục 8 và bản kế hoạch):
- **Đúng:** tiêu chí 1 đạt và cả chín kết cục là W. RP-BIT* có PSR 150/150 và mất 0,831 s (dự đoán 0,75–0,9 s). Các nhánh
  có refine ngang RP-BIT* trong khoảng 0,05%. d của BIT*, Informed RRT* và AIT* gốc nằm trong khoảng đã nêu. Tỉ số thời
  gian của ABIT* gốc, AIT* (cả hai bản), Informed RRT* gốc, `sem_refine_l33` và lưới cũng vậy.
- **Lệch:** d của ABIT* gốc là −0,430% (dự đoán −0,15% đến −0,4%). Bốn tỉ số thời gian cao hơn dự đoán: BIT* 12,3 (11–12),
  BIT* + refine 4,4 (4), ABIT* + refine 17,2 (14) và Informed RRT* + refine 24,0 (22).
- **Nhiều lượt chạm trần hơn dự đoán:** Informed RRT* + refine 85% (5–20%), AIT* + refine 99% (khoảng 80%), ABIT* gốc 89%
  (khoảng 80%), ABIT* + refine 15% (5–10%) và BIT* gốc 14% (khoảng 10%).
- **Thời gian:** hai phiên mất 11,15 giờ (dự đoán 10–11), trong đó thu thập 6,84 giờ (6,3–6,8). Mọi block đều chạy xong ở
  phiên 1.

**Giới hạn.** Kết quả nói về thời gian dừng theo luật và trần đã chốt, trên địa hình tổng hợp và một loại CPU Kaggle.
Baseline dùng tham số mặc định hoặc cấu hình có sẵn và không được tinh chỉnh. Các nhánh OMPL dùng bộ lấy mẫu mạnh hơn mặc
định của OMPL, chung C2 với RP-BIT* và chung C3 ở bản refine (mục 2); trên held-out chúng chỉ được validate nhanh. PUTN
không thuộc S6; S4 được báo cáo riêng, kể cả tiêu chí APL không đạt.
