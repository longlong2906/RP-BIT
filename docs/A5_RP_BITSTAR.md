# A5 / RP-BIT* nhanh — `a5_rpbitstar_v1`

A5 là A4 (`docs/A4_RP_BITSTAR.md`) được làm nhanh hơn mà không đổi hàm mục tiêu, các cận dưới, sampler, miền an
toàn hay bước tinh chỉnh. Tài liệu này mô tả bốn cơ chế thêm vào, lập luận đúng đắn, cách chạy và kết quả trên các
bản đồ dev **đã thấy**. Kế hoạch được duyệt ngày 21/11/2026. Thiết kế của C3 và C4 đã đổi sau probe 1 (mục 6.2);
người dùng chấp nhận thay đổi đó cùng ngày. Held-out trên Kaggle được chốt kế hoạch ngày 22/11/2026 (mục 6.10) và đã chạy:
nhánh chính đạt cả bốn tiêu chí, SEM / A5 = 6,20 (mục 6.11). Held-out thứ hai, trần 10 s, chỉ A5 và SEM-RRT*,
cũng đạt cả ba tiêu chí đã chốt: SEM / A5 = 5,33 (mục 6.14). Ablation giai thừa 2⁴ (kế hoạch ở mục 6.13) đã chạy:
cả bốn cơ chế đều giảm Time mà không làm kém chất lượng; phần Shapley của C1, C2, C3, C4 là 46%, 34%, 13% và 7%
(mục 6.15). Held-out so A5 với SEM-RRT* và PUTN ở trần 20 s (kế hoạch ở mục 6.16) **không đạt**: 2a chỉ đạt 8/10 vì A5
đi đường dài hơn SEM-RRT* (APL gộp +1,72%, cận trên +4,13%), dù tiêu chí 1 và 3 đạt (mục 6.17). Held-out tắt risk
potential (kế hoạch ở mục 6.18) cho kết cục H ở cả ba so sánh: tắt potential thì RP-BIT* dừng muộn hơn 1,56–1,94 lần và
cấu hình nền muộn hơn 3,06 lần, chất lượng không kém. Bảng J ở cùng mốc thời gian không khớp, nên chỉ được viết "dừng
sớm hơn" (mục 6.19).

## 1. Mục tiêu và những gì giữ nguyên

- **Lý do.** A4 chỉ nhanh hơn SEM-RRT* bản C++ tự dừng 1,5–1,9 lần. A4 công bố nghiệm đầu sau khoảng 0,11 s nhưng
  tự dừng sau khoảng 1,4 s: phần lớn thời gian là chờ luật dừng 20 batch.
- **Giữ nguyên, dùng lại qua API công khai của A4:** J với λ = 33, `RpEdgeIntegrator`, hai `RiskPotential` và các cận
  ĝ/ĥ/ĉ, `RpInformedSampler`, `SafetyPolicy`, `rpRefine` với tham số mặc định, ε = 10⁻³, gốc đồng hồ (trước khi dựng
  safety policy, potential và planner), kiểm tra cận tại mọi incumbent thật, kiểm toán canonical khi ghi.
- **Lõi vẫn là `ompl::geometric::BITstar` thật**, không patch, cùng cấu hình: k-nearest, JIT tắt, pruning bật,
  rewire 1,1, batch đầu 100 mẫu.
- Không file nào của A4 bị sửa. Với mọi cờ tắt, `batch_min` = 200 và `window_samples` = 200·M, một lượt A5 trùng
  từng bit với lượt A4 (có test).

## 2. Bốn cơ chế, mỗi cơ chế một cờ

### 2.1 C1 — cửa sổ hội tụ đếm theo mẫu, batch lớn dần (`batch_growth`)

A4 dừng khi J đã công bố không giảm ít nhất ε qua M batch 200 mẫu; M = 20 là 4 000 mẫu. Mỗi batch BIT* khởi động
lại hàng đợi và duyệt lại cây, nên 20 batch nhỏ tốn hơn nhiều so với vài batch lớn.

A5 giữ tiêu chí đó nhưng đếm theo mẫu. Tại mỗi ranh giới batch, sau khi đã có đường công bố:

- nếu J đã công bố thấp hơn mốc × (1 − ε): đặt mốc mới, số mẫu cũ về 0;
- nếu không: cộng số mẫu của batch vừa xử lý xong vào số mẫu cũ; khi số mẫu cũ ≥ W (`window_samples`) thì dừng với
  lý do `CONVERGED_NO_IMPROVEMENT`.

Cỡ batch kế tiếp = max(`batch_min`, số mẫu cũ + số mẫu của batch đang mở), không vượt phần còn lại của cửa sổ. Với
`batch_min` = 500 và W = 4 000, cửa sổ kiểm chứng gồm 4 batch 500 → 500 → 1 000 → 2 000 thay vì 20 batch. Tắt
`batch_growth` thì mọi batch có `batch_min` mẫu.

- W = 4 000 đúng bằng cửa sổ của A4 với M = 20 và của SEM-RRT* tự dừng (4 000 vòng lặp, mỗi vòng một mẫu).
- Trước nghiệm đầu, batch vẫn là 100 mẫu như A4. BIT* chuyển sang `batch_min` tại incumbent đầu tiên, hoặc ngay từ
  đầu nếu nghiệm khởi tạo (2.4) được công bố.
- Khi A5 nhìn thấy một ranh giới, BIT* đã rút xong batch mới. Cỡ đặt tại ranh giới vì vậy áp dụng cho batch sau đó,
  và lúc dừng BIT* đã rút thêm một batch `batch_min` mẫu chưa xử lý.

### 2.2 C2 — kiểm tra nhanh độ dốc (`fast_validity`)

`SafetyPolicy::rejectionReason` kiểm tra theo thứ tự: ô SEM (support, risk ≤ 40) → hình học footprint → độ dốc
quét lớn nhất ≤ 35° (`Terrain::maximumSweptSlope`, duyệt mọi tam giác trong capsule). Phép cuối đắt nhất.

Bảng độ dốc lớn nhất (`RpA5SlopeEnvelope`) được dựng một lần, khoảng 2 ms trên bản đồ dev:

1. Với mỗi ô địa hình, lấy gradient lớn hơn trong hai tam giác SW-SE-NE và SW-NE-NW (cùng cách chia với
   `maximumSweptSlope`). Ô có nút thiếu độ cao nhận +∞.
2. Lấy max trong cửa sổ ±reach ô theo mỗi trục, reach = ⌈bán kính footprint / cỡ ô⌉ + 2.

Một cạnh **chắc chắn đạt điều kiện độ dốc** khi tại mọi điểm lấy cách nhau nửa ô trên cạnh, giá trị trong bảng của ô
chứa điểm đó ≤ tan(35°)·(1 − 10⁻⁹). Khi đó mọi tam giác trong capsule đều thoải hơn trần, phép tính chi tiết chắc chắn
đạt, nên được bỏ qua. Với các cạnh khác, kiểm tra nhanh chưa kết luận được, nên gọi phép tính chi tiết như cũ.

- **Vì sao reach đủ.** Tam giác cách một điểm p của cạnh không quá bán kính thì nằm trong ô lệch tối đa
  ⌈bán kính / cỡ ô⌉ chỉ số so với ô chứa p. Điểm p cách điểm lấy mẫu gần nhất không quá 1/4 ô, nên lệch thêm tối đa
  1 chỉ số.
- **Vì sao thiếu dữ liệu không lọt.** `Terrain` coi một ô là có dữ liệu khi cả bốn nút hữu hạn. Một nút thiếu độ cao
  làm cả bốn ô quanh nó nhận +∞ trong bảng, nên không cạnh nào chạm ô đó được coi là chắc chắn đạt.
- Thứ tự kiểm tra và lý do từ chối giữ nguyên. **Quyết định hợp lệ trùng từng cạnh với `SafetyPolicy`.**
- Chỉ validator của BIT* được thay. `rpRefine` và bước kiểm tra trước khi công bố vẫn dùng `SafetyPolicy` chính xác.

### 2.3 C3 — tinh chỉnh có chọn lọc (`lazy_refine`) — thiết kế đổi sau probe 1

A4 gọi `rpRefine` tại mọi ranh giới batch có incumbent mới. Ở A5, incumbent mới của BIT* chỉ được tinh chỉnh và
công bố khi một trong ba điều sau đúng:

- chưa có đường nào được công bố;
- chi phí thô của nó thấp hơn ít nhất ε so với chi phí thô thấp nhất trong các incumbent đã tinh chỉnh;
- cửa sổ sẽ đầy ngay tại ranh giới này.

Trường hợp khác incumbent chờ (bộ đếm `refine_deferred`). Nhờ điều thứ ba, lượt chạy không bao giờ dừng trên một
incumbent chưa tinh chỉnh; nếu lần tinh chỉnh đó hạ J ít nhất ε thì cửa sổ chạy lại. Với ε = 0, tinh chỉnh có chọn lọc
trùng từng bit với tinh chỉnh ở mọi ranh giới (có test).

### 2.4 C4 — nghiệm khởi tạo từ lưới và cận lấy mẫu theo J đã công bố (`seed`) — thiết kế đổi sau probe 1

Trước khi BIT* chạy:

1. **A\* trên tâm các ô SEM mở**, 8-liên thông; bước chéo chỉ được đi khi hai ô kề cạnh cũng mở. Chi phí một bước =
   độ dài 3D × (1 + λ/40 × trung bình risk của hai ô). Dẫn hướng bằng potential-tới-đích của A4 chia κ; đây chỉ là
   dẫn hướng, không tuyên bố tối ưu. Tối đa 60 000 lần mở rộng.
2. **Gộp và tinh chỉnh:** `rpRefine` chỉ-cắt-ngắn để gộp các bước lưới, rồi `rpRefine` đầy đủ.
3. **Kiểm tra và công bố:** mọi cạnh qua `SafetyPolicy`; đạt thì công bố với nguồn `a5_lattice_seed_refined`, batch 0.
4. **BIT\* chạy như cũ** trên cùng đối tượng planner và cùng cấu hình. Sampler informed nhận thêm một cận trên là J
   đã công bố: không rút mẫu nào có ĝ + ĥ ≥ J đã công bố.

BIT* **không** nhận trạng thái nào của nghiệm khởi tạo. Nó vẫn tự tìm nghiệm của mình; incumbent của nó chỉ được công bố
khi sau tinh chỉnh thấp hơn J đã công bố.

Mọi thất bại (`no_lattice_path`, `lattice_path_undefined`, `seed_unsafe`) đều dẫn tới không có nghiệm khởi tạo và khởi
động như A4.

### 2.5 Vì sao vẫn đúng

- Các cận ĝ, ĥ, ĉ không đổi. Worker vẫn kiểm chúng tại mọi incumbent thật; khác 0 vi phạm là lỗi correctness.
- C1 chỉ đổi cách chia batch và cách đếm cửa sổ. C3 chỉ đổi thời điểm gọi `rpRefine`.
- C2 không đổi quyết định hợp lệ nào (lập luận ở 2.2, kiểm bằng `==` trên 80 000 cạnh ngẫu nhiên).
- C4: mọi đường tốt hơn J đã công bố chỉ đi qua các điểm có ĝ + ĥ nhỏ hơn J đó, nên cận lấy mẫu chặt hơn không loại
  nghiệm tốt hơn nào. Nghiệm khởi tạo phải qua `SafetyPolicy` như mọi đường khác.
- Mọi đường công bố vẫn qua `SafetyPolicy` chính xác, kiểm toán canonical lúc ghi và validator Python độc lập trên
  mọi snapshot.
- Validator có thêm ba kiểm tra cho A5: tùy chọn worker báo phải trùng request; luật dừng và lịch batch được dựng
  lại từ `batch_log`; sự kiện nghiệm khởi tạo chỉ được đứng đầu và chỉ khi bật `seed`.

## 3. Tham số và các nhánh

| Tham số | Nhánh chính `a5_rpbit_l33_w4000` | Ghi chú |
|---|---|---|
| λ, ε | 33, 10⁻³ | như A4 đã khóa |
| `window_samples` (W) | 4 000 | bằng cửa sổ của A4 M = 20 và của SEM-RRT* tự dừng |
| `batch_min` | 500 | cỡ batch sau nghiệm đầu; A4 dùng 200 |
| `batch_growth`, `fast_validity`, `lazy_refine`, `seed` | bật cả bốn | mỗi request phải ghi rõ cả bốn cờ |
| trần mở rộng của A* tìm nghiệm khởi tạo | 60 000 | hằng số `RP_A5_SEED_EXPANSIONS` |
| tham số `rpRefine` | mặc định của A4 | không đổi |

Các nhánh của `configs/a4_rpbitstar_v1_a5_dev.json`:

| Nhánh | Nội dung |
|---|---|
| `sem_native` | SEM-RRT* C++, tự dừng 0,1% / 4 000 vòng lặp, trần 20 s |
| `a4_rpbit_l33_m20` | A4 chính đã khóa (M = 20) |
| `a4_rpbit_l33` | A4 với M = 5, tức cửa sổ 1 000 mẫu |
| `a5_rpbit_l33_w4000` | **A5 chính:** C1 + C2 + C3 + C4, W = 4 000 |
| `a5_rpbit_l33_w1000` | A5 đầy đủ, W = 1 000 (thăm dò; SEM không có nhánh đối xứng) |
| `a5_rpbit_l33_w4000_noseed` | C1 + C2 + C3 |
| `a5_rpbit_l33_w4000_eager` | C1 + C2 |
| `a5_rpbit_l33_w4000_batchonly` | C1 |

## 4. Mã nguồn và kiểm thử

- **Mới:** `include/terrain25d/RpBitA5.hpp`, `src/RpBitA5.cpp`, `apps/RpBitA5Worker.inc`,
  `cmake/RpBitA5Targets.cmake`, `tests/integration/rp_bit_a5_tests.cpp`, `tests/test_rp_bit_a5_worker.py`,
  `configs/a4_rpbitstar_v1_a5_dev.json`, `tools/rp_bit_a5_field.py` (container nhị phân của trường rủi ro, mục 6.8).
- **Sửa tối thiểu:**
  - `apps/terrain_benchmark.cpp`: 1 dòng include và 1 dòng dispatch theo khóa `rp_bit_a5`;
  - `CMakeLists.txt`: 1 dòng include;
  - `tools/rp_bit_protocol.py`: kind `rp_bit_a5`, kiểm tra khóa, nhánh `request_for`;
  - `tools/rp_bit_validation.py`: `_a5_checks`, thêm kind vào `events_j_sem`;
  - `tools/run_sem_exposure.py`: tham số tùy chọn `field_exchange` của `_collect_trial`; mặc định không đổi;
  - `tools/run_rp_bit.py`: chọn container nhị phân cho kind `rp_bit_a5`, mọi kind khác giữ file văn bản;
  - `tests/test_rp_bit_tooling.py`: `A5ConfigTests`.
- **Sửa mã dùng chung, theo yêu cầu của người dùng (mục 6.9), có hiệu lực với mọi pipeline:**
  - `src/Terrain.cpp`: `Terrain::load` đọc file nhanh hơn; tập file được chấp nhận và giá trị đọc ra không đổi;
  - `tools/native_paper_worker.py` và `tools/run_sem_exposure.py`: khởi động tiến trình nằm ngoài đồng hồ trước solve;
  - `tests/unit/terrain_tests.cpp`: nhóm `G_LOAD` cho `Terrain::load`.
- **Không đổi** (hash trùng `logs/a4_rpbit_20261116/lock_manifest.json`, kiểm ngày 21/11/2026): `src/RpBit.cpp`,
  `include/terrain25d/RpBit.hpp`, `apps/RpBitWorker.inc`, `cmake/RpBitTargets.cmake`,
  `tests/integration/rp_bit_tests.cpp`, `tests/test_rp_bit_worker.py`, `configs/a4_rpbitstar_v1.json` và hai binary
  trong `build-a4-rpbit`.
- **`rp_bit_a5_core` (C++):**
  - lịch batch: 500/500/1 000/2 000 với W = 4 000; tổng đúng bằng W với nhiều cặp (W, `batch_min`); tắt tăng batch
    cho đúng 20 batch 200 mẫu;
  - mọi cờ tắt: công bố, số vòng lặp, số batch và lý do dừng trùng `runRpBit` của A4, kể cả khi tắt tinh chỉnh và
    khi dừng bằng cửa sổ 600 mẫu so với 3 batch của A4;
  - C2: 80 000 cạnh và điểm ngẫu nhiên trên fixture có dốc khoảng 40°, lỗ NoData và vật cản, lý do từ chối trùng
    `SafetyPolicy::rejectionReason`; bật hay tắt C2 cho cùng công bố, số vòng lặp và bộ đếm;
  - C3: tái lập được; không dừng trên incumbent chưa tinh chỉnh; ε = 0 trùng từng bit với tinh chỉnh ở mọi ranh giới;
  - C4: nghiệm khởi tạo là công bố đầu tiên và tất định; tường chặn mà trường SEM không biết cho `seed_unsafe` rồi khởi
    động như A4; trường bị chia cắt cho `no_lattice_path`; trần mở rộng có hiệu lực;
  - lượt đầy đủ trên fixture dốc; tổ hợp tùy chọn sai và truy vấn sai bị từ chối;
  - container nhị phân của trường rủi ro cho đúng từng bit các ô của file văn bản; file cụt, thừa byte, support khác
    0/1, lưới rỗng và risk trên ô không có support đều bị từ chối.
- **`rp_bit_a5_worker` (Python + worker thật):** 13 lượt thật qua validator nghiêm ngặt trên mọi snapshot, trong đó
  một lượt đọc trường rủi ro từ container nhị phân và phải cho đúng các byte đường đi của lượt đọc file văn bản; 9 bản
  ghi bị sửa tay phải bị scorer báo đúng lỗi; 21 request sai phải bị từ chối với mã 2.

## 5. Cách chạy

```powershell
cmake --build build-a5 --parallel 3
ctest --test-dir build-a5 -L rp_bit --output-on-failure -j 1
ctest --test-dir build-a5 -L "sem_cpp|sem_exposure|pri_segment|pri_pathsearch|safe_length" --output-on-failure -j 1
python -B tools/run_rp_bit.py run --phase dev_a5 --config configs/a4_rpbitstar_v1_a5_dev.json `
  --output results/<thư mục> --worker build-a5/terrain_benchmark.exe `
  --bridge build-a5/libterrain_compare_c.dll --full-validation
python -B tools/analyze_rp_bit.py --input results/<thư mục>/dev_a5 --output reports/<thư mục>
```

Chạy `ctest` từ PowerShell. Trong Git Bash, `safe_length_unit` và `safe_length_oracle` nạp nhầm DLL runtime của Git
và báo lỗi giả (đã gặp ngày 21/11/2026; hai test đó đạt khi chạy lại từ PowerShell).

## 6. Kết quả: dev ngày 21/11/2026 trên bản đồ đã thấy (6.1–6.9), held-out Kaggle ngày 22–23/11/2026 (6.11, 6.14, 6.15, 6.17) và 02/12/2026 (6.19)

Mọi số do oracle Python độc lập tính lại từ bản đồ và point cloud gốc. SEM-RRT* là bản C++ của dự án, tự dừng theo
đúng luật của A4. Time là thời gian solve tới lúc tự dừng; với A4 và A5 nó gồm dựng potential, BIT* và tinh chỉnh.
Phần trước đồng hồ solve (nạp dữ liệu, dựng trường SEM) báo riêng: ở lượt dev đầu A4 và A5 khoảng 0,51 s, SEM khoảng
0,41 s; sau mục 6.8 và 6.9, A5 còn 0,10 s và SEM còn 0,12 s.
Dev dùng 15 bản đồ **đã thấy** (5 họ × seed 41001–41003) × 5 planner seed = 75 slot. Đây là dữ liệu phát triển,
**không phải bằng chứng tổng quát hóa**.

### 6.1 Smoke (7 fixture, 2 s, validator nghiêm ngặt trên mọi snapshot)

Hai lượt: `results/a4_rpbit_a5_smoke_20261121` (thiết kế trước probe 1) và
`results/a4_rpbit_a5_smoke_final_20261121` (binary cuối `688eac33…`). Mỗi lượt 56 trial, 55 thành công, 0 lỗi
correctness. Mọi nhánh A4 và A5 đạt 7/7. Lượt không thành công duy nhất là `sem_native` trên
`nodata_thin_obstacle`, lỗi đã biết của baseline.

### 6.2 Probe 1 và thay đổi thiết kế của C3, C4

Probe = 15 bản đồ dev × planner seed 416001 × 8 nhánh = 120 lượt. Probe 1
(`results/a4_rpbit_a5_probe1_20261121`, binary `19cdc2c0…`, 120/120 thành công, 0 lỗi correctness) chạy thiết kế
ghi trong kế hoạch:

- C3 cũ: bơm các điểm của đường đã tinh chỉnh ngược vào BIT* qua sampler, để BIT* nối lại và hạ cận của nó;
- C4 cũ: nghiệm khởi tạo được bơm vào batch đầu của BIT* theo cùng đường đó.

| Nhánh (probe 1) | Time (s) | SEM / nhánh | J₃₀ so với A4 | Slot kém A4 quá 0,1% (tệ nhất) |
|---|---:|---:|---:|---:|
| SEM-RRT* | 2,260 | 1 | +0,67% | — |
| A4 chính | 1,463 | 1,54 | — | — |
| C1 | 0,694 | 3,26 | +0,002% | 0/15 |
| C1 + C2 | 0,444 | 5,09 | +0,002% | 0/15 |
| C1 + C2 + C3 cũ | 0,450 | 5,02 | +0,326% | 3/15 (+2,17%) |
| Đầy đủ (C3, C4 cũ), W = 4 000 | 0,435 | 5,20 | +0,055% | 2/15 (+0,38%) |
| Đầy đủ (C3, C4 cũ), W = 1 000 | 0,187 | 12,10 | +0,103% | 4/15 (+0,45%) |

Phản hồi vào BIT* không rút ngắn thời gian (0,444 → 0,450 s) mà làm J kém đi. Nó bị gỡ khỏi mã và thay bằng thiết
kế ở mục 2.3 và 2.4. Cần đọc kết quả bên dưới kèm ba điều sau:

- Thay đổi này được làm **sau khi xem số liệu probe 1**, trên chính các bản đồ dev.
- Phương án lùi ghi trong kế hoạch là tắt C3 và C4 ở nhánh chính, không phải thiết kế lại.
- Người dùng chấp nhận thiết kế mới và giữ nhánh đầy đủ làm nhánh chính ngày 21/11/2026, trước khi chạy dev.

Mã của thiết kế cũ không còn trong cây nguồn; chỉ còn thư mục kết quả probe 1.

### 6.3 Probe 2 (thiết kế hiện tại, binary cuối)

`results/a4_rpbit_a5_probe2_20261121`: 120/120 thành công, 0 lỗi correctness.

| Nhánh (probe 2) | Time (s) | SEM / nhánh | J₃₀ so với A4 | Slot kém A4 quá 0,1% (tệ nhất) |
|---|---:|---:|---:|---:|
| SEM-RRT* | 2,258 | 1 | +0,67% | — |
| A4 chính | 1,449 | 1,56 | — | — |
| C1 | 0,684 | 3,30 | +0,002% | 0/15 |
| C1 + C2 | 0,436 | 5,18 | +0,002% | 0/15 |
| C1 + C2 + C3 | 0,428 | 5,27 | +0,002% | 0/15 |
| **A5 chính**, W = 4 000 | 0,427 | 5,29 | −0,001% | 0/15 |
| A5 đầy đủ, W = 1 000 | 0,201 | 11,24 | +0,092% | 4/15 (+0,28%) |

Kế hoạch ước tính 7–10 lần cho nhánh chính; probe đo được 5,3 lần. Người dùng được báo điều này và vẫn duyệt chạy
dev đầy đủ.

### 6.4 Dev đầy đủ (75 slot × 8 nhánh = 600 lượt)

`results/a4_rpbit_a5_dev_20261121/dev_a5`, một phiên: thu thập 1 283 s trên lõi 2, validate 793 s trên 4 lõi.
600/600 verdict nghiêm ngặt, 600 thành công, 0 lỗi correctness; mọi lượt của 8 nhánh dừng do hội tụ. Báo cáo:
`reports/a4_rpbit_a5_dev_20261121/REPORT.md`, `report.json` và `a5_diagnostics.json`.

| Nhánh | PSR | APL (m) | PRI | Góc gấp trên 75 đường | Time (s) | SEM / nhánh | Cặp nhanh hơn SEM | J₃₀ | J₃₀ so với A4 [cận trên 95%] | Slot kém A4 quá 0,1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SEM-RRT* (`sem_native`) | 75/75 | 36,563 | 3,9558 | 229 | 2,626 | 1 | — | 152,376 | +0,67% | — |
| A4 chính (`a4_rpbit_l33_m20`) | 75/75 | 36,315 | 3,9426 | 1 | 1,379 | 1,90 | 54/75 | 151,357 | — | — |
| A4, M = 5 (`a4_rpbit_l33`) | 75/75 | 36,293 | 3,9487 | 5 | 0,448 | 5,87 | 74/75 | 151,373 | +0,010% | 0 |
| C1 (`…_batchonly`) | 75/75 | 36,315 | 3,9433 | 6 | 0,760 | 3,46 | 68/75 | 151,363 | +0,004% [+0,008%] | 0 |
| C1 + C2 (`…_eager`) | 75/75 | 36,315 | 3,9433 | 6 | 0,496 | 5,29 | 74/75 | 151,363 | +0,004% | 0 |
| C1 + C2 + C3 (`…_noseed`) | 75/75 | 36,313 | 3,9433 | 7 | 0,485 | 5,42 | 74/75 | 151,364 | +0,004% | 0 |
| **A5 chính (`a5_rpbit_l33_w4000`)** | 75/75 | 36,325 | 3,9370 | 5 | **0,419** | **6,28** | 74/75 | 151,386 | +0,019% [+0,049%] | 2 |
| A5 đầy đủ, W = 1 000 | 75/75 | 36,425 | 3,9092 | 5 | 0,211 | 12,45 | 75/75 | 151,447 | +0,059% [+0,106%] | 9 |

"SEM / nhánh" là Time trung bình của SEM chia Time trung bình của nhánh trên 75 cặp. Cận trên là bootstrap phân cấp
map → seed (20 000 lần, một phía 95%) và chỉ có cho các tương phản đã chốt.

Nhánh chính theo từng họ (Time của SEM / Time của A5): `traversable_hill` 3,91; `narrow_passage` 4,58;
`ridge_pass` 5,47; `mixed_obstacles` 7,29; `rolling_terrain` 9,70. A5 nhanh hơn SEM ở 74/75 cặp; cặp còn lại là
`rolling_terrain_41001` seed 416003 (0,434 s so với 0,425 s).

### 6.5 Ba tiêu chí đã chốt trong kế hoạch, chấm trên nhánh chính

| Tiêu chí | Kết quả | Kết luận |
|---|---|---|
| 1. Đúng đắn | 0 lỗi correctness; validate nghiêm ngặt mọi snapshot; 0 vi phạm cận; PSR 75/75 | đạt |
| 2a. Mười tiêu chí so với SEM | 10/10: ΔJ₃₀ −0,990 [−0,672], APL −0,65% [−0,03%], PRI −0,48% [+0,55%], 5 góc gấp so với 229 | đạt |
| 2b. Không kém A4 cùng pha | ΔJ₃₀ gộp +0,019%, cận trên 95% +0,049% (ngưỡng +0,1%); 2 slot kém quá 0,1% | đạt |
| 3. Tốc độ | 2,626 / 0,419 = 6,28 (ngưỡng 5); nhanh hơn ở 74/75 cặp = 98,7% (ngưỡng 90%) | đạt |
| Mục tiêu kỳ vọng 7–10 lần | 6,28 | **không đạt** |

Không tiêu chí hay tham số nào bị đổi sau khi xem số liệu dev.

### 6.6 Đóng góp của từng cơ chế

Tương phản đã chốt, mỗi bậc so với bậc trước (cận trên 95% trong ngoặc):

| Cơ chế | ΔTime (s) | ΔJ₃₀ gộp | Ghi chú |
|---|---:|---:|---|
| C1 (so với A4 chính) | −0,619 [−0,533] | +0,004% [+0,008%] | 6,8 batch mỗi lượt |
| C2 | −0,263 [−0,223] | 0 | đường cuối trùng nhau ở 75/75 slot |
| C3 | −0,012 [−0,006] | +0,001% [+0,001%] | 5,83 → 5,49 lần tinh chỉnh mỗi lượt |
| C4 | −0,066 [−0,030] | +0,015% [+0,044%] | 5,49 → 4,09 lần tinh chỉnh mỗi lượt |

- **C2** kết luận đạt ngay ở bước kiểm tra nhanh cho 100% phép kiểm độ dốc của BIT* trên dev: không lần nào phải tính
  độ dốc chi tiết. Phần tìm kiếm giảm từ 0,51 s xuống 0,24 s mỗi lượt.
- **C3** gần như không đóng góp.
- **C4** có ba tác dụng đo được:
  - Nghiệm khởi tạo được công bố ở 75/75 lượt, thuộc đủ 5 họ, tại 0,102 s.
  - Nghiệm công bố đầu tiên gần nghiệm cuối: J cao hơn J cuối trung bình 0,13%, nhiều nhất 0,57%. Không có nghiệm
    khởi tạo, 25/75 lượt có nghiệm đầu cao hơn nghiệm cuối trên 1%, 10/75 lượt trên 10%, tệ nhất 4,5 lần. Tại 0,25 s,
    J₃₀ là 151,45 so với 151,87 của A4 (Δ −0,418 [−0,023]).
  - Time giảm 0,066 s.
- **Giá phải trả của C4:**
  - BIT* cải thiện được nghiệm khởi tạo ở 69/75 lượt (trung vị 0,03%, nhiều nhất 0,57%). Ở 6/75 lượt, đường cuối chính là
    nghiệm khởi tạo.
  - Hai slot `ridge_pass_41003` (seed 416002 và 416003) kết thúc trên nghiệm khởi tạo, J = 314,133, kém A4 0,29% và 0,27%.
    Ở slot đầu J₃₀ còn cao hơn SEM 0,07%, nên nhánh chính thấp hơn SEM ở 74/75 cặp, còn A4 là 75/75.
- **Phân rã Time của nhánh chính:** 0,419 s = dựng policy và potential 0,056 + nghiệm khởi tạo 0,047 + pha BIT* 0,316.
  `rpRefine` chiếm tổng cộng 0,132 s (31%).
- **W = 1 000** (thăm dò): 0,211 s, nhanh hơn SEM ở 75/75 cặp. J₃₀ cao hơn A4 0,059%, cận trên +0,106%, vượt nhẹ
  ngưỡng 0,1%; 9 slot kém A4 quá 0,1%; đường cuối là nghiệm khởi tạo ở 18/75 lượt. So với A4 M = 5, cùng cửa sổ 1 000
  mẫu: nhanh hơn 0,237 s [0,201], J₃₀ +0,049% [+0,094%].

### 6.7 Hồi quy

- Đường cuối của `a4_rpbit_l33_m20` và `sem_native` trùng từng byte với cùng slot trong
  `results/a4_rpbit_selfstop_dev_20261117/dev_selfstop`: 75/75 và 75/75.
- Sau lượt dev, 7 file lõi của A4 và hai binary `build-a4-rpbit` vẫn trùng hash với lock
  (`logs/a4_rpbit_a5_20261121/lock_rehash_after_dev.json`).
- `ctest -L rp_bit` 6/6 và 28/28 nhóm của các nhãn còn lại đạt trên `build-a5`.

### 6.8 Tiền xử lý: trao đổi trường rủi ro dạng nhị phân (dev lần 2)

Ở lượt dev đầu, phần trước đồng hồ solve của A5 là 508 ms, dài hơn chính thời gian solve (419 ms). Người dùng yêu
cầu giảm phần này ngày 21/11/2026. Đo từng bước trên `rolling_terrain_41002` trước khi sửa:

| Bước | Thời gian |
|---|---:|
| Python định dạng 160 000 dòng văn bản của trường rủi ro | 114 ms |
| C++ đọc lại file văn bản đó (`SafetyField::load`) | 139 ms |
| Import `scipy.ndimage` trong tiến trình mới | 63 ms |
| Dựng trường rủi ro (`build_field`) | 62 ms |
| Băm point cloud 16 MB và file bản đồ, mỗi thứ ba lần | 44 ms |
| C++ nạp bản đồ (`Terrain::load`) | 33–47 ms |

Một nửa thời gian là để chuyển trường rủi ro từ Python sang C++ qua file văn bản; phần tính toán thật chỉ khoảng 62 ms.

**Thay đổi, chỉ áp dụng cho kind `rp_bit_a5`:**

- `tools/rp_bit_a5_field.py` ghi trường rủi ro vào container nhị phân `SAFE_SEM_FIELD_B1` (file
  `planner_sem_field.bin`): header 56 byte, rồi 1 byte support và 8 byte risk cho mỗi ô. Trường vẫn do
  `safe_length_field.build_field` dựng; bộ dựng không đổi.
- Point cloud được đọc một lần và băm trên đúng các byte đã dùng để dựng trường, thay cho ba lần băm file.
- `rpA5LoadField` đọc container; file văn bản vẫn đọc được qua `SafetyField::load`. `SafetyField` kiểm mọi ô như cũ.
- Ở bước này mốc bấm giờ chưa đổi: import `scipy` vẫn nằm trong thời gian dựng trường.
- Ở bước này A4 và SEM-RRT* giữ nguyên đường cũ; `src/Safety.cpp`, `src/Terrain.cpp` và `tools/safe_length_field.py`
  không đổi. Mục 6.9 mới đổi mốc bấm giờ và `src/Terrain.cpp`.

**Kiểm chứng:**

- Trên 15 bản đồ dev (2 400 000 ô), container nhị phân cho đúng từng bit giá trị mà `SafetyField::load` đọc từ file
  văn bản.
- Dev lần 2 (`results/a4_rpbit_a5_dev_r2_20261121`, binary `03da8ea6…`): 600/600 thành công, 0 lỗi correctness.
  Đường cuối trùng từng byte với lượt dev đầu ở 75/75 slot của cả 8 nhánh; số vòng lặp và J cuối cũng trùng.
- Smoke qua runner thật (`results/a4_rpbit_a5_smoke_r2_20261121`): 55/56 như trước, 56/56 đường cuối trùng lần smoke
  trước.
- `ctest -L rp_bit` 6/6 và 35/35 nhóm của các nhãn còn lại (thêm `pri_portfolio`) đạt trên binary mới. Bảy file lõi
  của A4 và hai binary đã khóa vẫn trùng hash (`logs/a4_rpbit_a5_20261121/lock_rehash_after_dev_r2.json`).

**Kết quả, trung bình 75 slot:**

| | Lượt dev đầu | Dev lần 2 |
|---|---:|---:|
| A5: dựng và ghi trường rủi ro (Python) | 316 ms | 160 ms |
| A5: worker nạp bản đồ và trường rủi ro | 192 ms | 40 ms |
| **A5: tổng trước đồng hồ solve** | 508 ms | **200 ms** |
| SEM-RRT*: tổng trước đồng hồ solve | 412 ms | 412 ms |
| A4: tổng trước đồng hồ solve | 515 ms | 513 ms |
| A5 chính: solve cộng phần trước solve | 926 ms | 620 ms |
| SEM-RRT*: solve cộng phần trước solve | 3 038 ms | 3 044 ms |
| SEM / A5, gồm phần trước solve | 3,28 | **4,91** |
| Cặp A5 nhanh hơn, gồm phần trước solve | 74/75 | 75/75 |
| SEM / A5, chỉ solve | 6,28 | 6,26 |

Gồm phần trước solve, tỉ số theo họ ở dev lần 2 là: `traversable_hill` 3,19; `narrow_passage` 3,85;
`ridge_pass` 4,41; `mixed_obstacles` 5,55; `rolling_terrain` 7,29.

200 ms còn lại của A5 gồm: import `scipy` khoảng 63 ms, dựng trường khoảng 60 ms, nạp bản đồ khoảng 40 ms, đọc và băm
point cloud khoảng 20 ms, ghi file dưới 10 ms.

**Khi so phần trước solve giữa hai pipeline, cần biết ba điều** (đo riêng trên cùng bản đồ; đều có từ trước, không do
thay đổi ở mục này):

- Phần trước solve của SEM-RRT* gồm import cả `numpy` lẫn `scipy` (khoảng 127 ms). Của A5 chỉ gồm `scipy` (63 ms), vì
  `numpy` đã được nạp trước khi đồng hồ của A5 bắt đầu.
- SEM-RRT* nạp file bản đồ hai lần (khoảng 75 ms), A5 một lần.
- Nếu bỏ import ở cả hai phía và tính SEM nạp bản đồ một lần, tỉ số gồm phần trước solve là khoảng 5,2. Nếu chỉ bỏ
  hai khoản dư của SEM, tỉ số là khoảng 4,75. Kết luận ít phụ thuộc cách tính, vì Time của SEM chủ yếu là 2,6 s solve.

Mục 6.9 xử lý cả ba điều này.

### 6.9 `Terrain::load` nhanh hơn và đồng hồ không tính khởi động tiến trình (dev lần 3)

Người dùng duyệt hai thay đổi vào mã dùng chung ngày 21/11/2026. Cả hai có hiệu lực với mọi pipeline, không riêng A5.

**`Terrain::load` (`src/Terrain.cpp`):**

- File được đọc một lần vào bộ nhớ, tách token theo khoảng trắng, đổi số bằng `std::from_chars`. Trước đó mỗi số đi
  qua `operator>>` và `std::stod`.
- Dạng số mà `std::from_chars` không nhận (dấu cộng, số hex), số dưới chuẩn và số ngoài miền vẫn chuyển cho
  `std::stod`. Tập file được chấp nhận và giá trị đọc ra vì vậy không đổi.
- `std::from_chars` và `std::stod` cho cùng từng bit trên 6 669 878 số của 167 file `.t25d` trong dự án và trên
  5 994 239 chuỗi ngẫu nhiên.
- Với cả 167 file đó, mọi thứ quan sát được qua API (lưới, biên, bán kính, độ cao tại mọi nút, tính hợp lệ tại tâm
  mọi ô) trùng nhau giữa bản cũ và bản mới.
- Trên bản đồ dev (201 × 201 nút): 33 ms → 3 ms.

**Đồng hồ trước solve không còn tính khởi động tiến trình:**

- `tools/run_sem_exposure.py`: `scipy` được nạp trước khi bấm giờ dựng trường rủi ro. Áp dụng cho mọi kind chạy
  worker C++, gồm cả A4.
- `tools/native_paper_worker.py` (worker của SEM-RRT* và PUTN): `numpy`, `scipy` và các module của worker được nạp
  trước khi đồng hồ chạy.
- Cũng trong worker đó, `platform.platform()` được gọi trước khi đồng hồ chạy. Lần gọi đầu mất khoảng 70 ms trên
  Windows. Nó không phải import, nhưng cùng là chi phí khởi động và chỉ SEM-RRT* bị tính; phát hiện khi đo smoke.
- Phần solve không đổi.

**Kiểm chứng:**

- Toàn bộ 127 nhóm CTest: 125 đạt ở lần chạy đầu. `a3_pilot_campaign` lỗi một lần và kéo theo `planner_pipeline`
  không chạy; chạy lại thì cả hai đạt, và chạy riêng 6 lần (3 với binary mới, 3 với binary cũ) đều đạt. Test đó chập
  chờn từ trước: nó so `(28800 + t) − t` với 28800, và phép tính có thể ra nhỏ hơn 28800 do làm tròn khi đồng hồ chưa
  kịp nhảy. Test này không bị sửa.
- Sau chỉnh sửa cuối, 46/46 nhóm của các nhãn dùng worker (`sem_cpp`, `rp_bit`, `native_paper_v3`, `native_paper_v4`,
  `sem_exposure`) đạt.
- Smoke với mã cuối (`results/a4_rpbit_a5_smoke_r4_20261121`): 55/56, 0 lỗi correctness. Các lượt hội tụ trùng đường
  với các lần smoke trước; một lượt SEM bị cắt bởi trần 2 s kết thúc ở đường khác vì số vòng lặp phụ thuộc thời gian.
- Dev lần 3 (`results/a4_rpbit_a5_dev_r3_20261121`, binary `e58db889…`): 600/600 thành công, 0 lỗi correctness. Đường
  cuối trùng từng byte với dev lần 2 ở 75/75 slot của cả 8 nhánh; số vòng lặp và J cuối cũng trùng.
- Bảy file lõi của A4 và hai binary đã khóa vẫn trùng hash (`logs/a4_rpbit_a5_20261121/lock_rehash_after_dev_r3.json`).

**Kết quả, trung bình 75 slot:**

| | Lượt dev đầu | Dev lần 2 | Dev lần 3 |
|---|---:|---:|---:|
| SEM-RRT*: phần trước solve | 412 ms | 412 ms | 121 ms |
| A4 chính: phần trước solve | 515 ms | 513 ms | 418 ms |
| **A5 chính: phần trước solve** | 508 ms | 200 ms | **102 ms** |
| SEM-RRT*: solve cộng phần trước solve | 3 038 ms | 3 044 ms | 2 760 ms |
| A5 chính: solve cộng phần trước solve | 926 ms | 620 ms | 524 ms |
| SEM / A5, gồm phần trước solve | 3,28 | 4,91 | **5,26** |
| Cặp A5 nhanh hơn, gồm phần trước solve | 74/75 | 75/75 | 74/75 |
| SEM / A5, chỉ solve | 6,28 | 6,26 | 6,25 |

- Gồm phần trước solve, tỉ số theo họ ở dev lần 3 là: `traversable_hill` 3,25; `narrow_passage` 3,99;
  `ridge_pass` 4,63; `mixed_obstacles` 6,14; `rolling_terrain` 7,99.
- A4 còn 418 ms vì vẫn trao đổi trường rủi ro qua file văn bản; mục 6.8 chỉ đổi cho A5.
- 102 ms của A5 gồm: dựng trường rủi ro khoảng 60 ms, đọc và băm point cloud khoảng 20 ms, ghi file và việc khác
  khoảng 18 ms, worker nạp bản đồ và trường rủi ro 4 ms.
- Số "tiền xử lý" của SEM-RRT* và A4 trong mọi báo cáo trước ngày này còn gồm các khoản khởi động nói trên, nên không
  so trực tiếp được với các lượt sau.

### 6.10 Chốt kế hoạch held-out trên Kaggle (22/11/2026; đã chạy, kết quả ở 6.11)

Bản kế hoạch: `logs/a4_rpbit_a5_heldout_20261122/registration.json`, cấu hình `configs/a4_rpbitstar_v1_a5_kaggle.json`.
Quyết định của người dùng: giữ A5 đầy đủ làm nhánh chính, trần 20 s, chạy trên Kaggle, Time là thời gian solve còn
phần trước solve chỉ báo kèm; giữ nhánh C1 + C2; tiêu chí 1 không đòi PSR 250/250; giữ ngưỡng tốc độ 5.

| Mục | Nội dung |
|---|---|
| Nhánh | `sem_native`, `a4_rpbit_l33_m20`, `a5_rpbit_l33_w4000` (chính), `a5_rpbit_l33_w4000_eager` (C1 + C2) |
| Đầu vào | 5 họ × seed bản đồ 111001–111010 × planner seed 1116001–1116005 = 250 slot; chưa dùng ở đâu trước đó |
| Pha | `smoke_a5_kaggle` 28, `gate_a5_kaggle` 20 (seed 51001), `heldout_a5_kaggle` 1 000 lượt |
| Thực thi | Kaggle, 1 làn trên CPU 0, mỗi lúc một lượt; validate trên 4 lõi |

Bốn tiêu chí, chấm trên nhánh chính bằng `tools/analyze_rp_bit.py` và `tools/analyze_rp_bit_a5.py`:

1. Đúng đắn: đủ verdict, 0 lỗi correctness, nhánh chính được validate nghiêm ngặt. PSR chỉ báo, được chấm ở 2a.
2. a) Đủ 10 tiêu chí mục 5.3 so với SEM-RRT*; b) so với A4: cận trên 95% của ΔJ₃₀ gộp tương đối ≤ +0,1%.
3. Tốc độ: Time trung bình SEM / A5 ≥ 5 và A5 nhanh hơn ở ≥ 90% số cặp (chỉ thời gian solve).

`tools/analyze_rp_bit_a5.py` chạy lại trên dev lần 3 cho đúng mọi số của script chẩn đoán dev (0 sai khác) và kết luận
"đạt cả bốn". Bản kế hoạch ghi hash của cấu hình, từng pha và 26 file nguồn; bộ điều khiển Kaggle (`kaggle_a4_rpbit/a5.py`)
từ chối chạy nếu một hash lệch. Dự đoán ghi trước: tiêu chí 3 có thể sát ngưỡng, vì trên các held-out Kaggle trước tỉ
số SEM / A4 thấp hơn dev (1,57 và 1,49 so với 1,90); nếu A5 hụt cùng tỉ lệ, tỉ số khoảng 5,1–5,2.

### 6.11 Kết quả held-out trên Kaggle (22/11/2026)

**Lượt chạy và kiểm chứng.**
- Kernel `notebook48a9ab731c`, Xeon 2,2 GHz. Một phiên từ 18:45 đến 21:51 UTC ngày 21/11 (22/11 giờ Việt Nam), khoảng
  3,1 giờ. Thu thập chia 2 đoạn trong cùng phiên; đoạn sau chỉ chạy 313 lượt chưa bắt đầu.
- Cổng trên Linux: 34/34 nhóm CTest. `smoke_a5_kaggle` thành công 27/28 (lượt hỏng là SEM-RRT* trên
  `nodata_thin_obstacle`, giống diễn tập Windows) và `gate_a5_kaggle` 20/20, mọi lượt A4 và A5 đều thành công, 0 lỗi
  correctness. SEM Python và C++ trùng từng bit 10/10.
- Held-out: 1 000/1 000 lượt, mỗi lượt bắt đầu đúng một lần, tất cả trên CPU 0 và không lúc nào hai lượt chạy cùng
  nhau; 0 lỗi correctness. Validate nghiêm ngặt mọi snapshot của nhánh chính: 250/250 đạt.
- Biên bản thay đổi ghi lúc 19:17:08, trước lượt held-out đầu tiên (19:20:30). Hash của bản kế hoạch
  (`649343fd…`), của config, từng pha và binary Linux trùng nhau ở mọi chỗ ghi; 26 file nguồn trong bản kế hoạch trùng với cây
  làm việc.
- Báo cáo dựng lại trên máy cục bộ bằng `tools/analyze_rp_bit.py` và `tools/analyze_rp_bit_a5.py` trùng báo cáo Kaggle
  ở mọi khóa, chỉ khác đường dẫn thư mục (`logs/a4_rpbit_a5_heldout_20261122/heldout_receipt.json`).
- Báo cáo đầy đủ ở `reports/a4_rpbit_a5_kaggle_20261122/heldout_a5_kaggle/` (`REPORT.md`, `A5_VERDICT.md`,
  `TABLE2_STYLE.md`); verdict ở `results/a4_rpbit_a5_kaggle_20261122/`. Kho trial thô 2,65 GB chỉ nằm trong
  `C:\Users\Long\Downloads\notebook48a9ab731c_output`.

**Bốn tiêu chí đã chốt** (nhánh chính `a5_rpbit_l33_w4000`; trong ngoặc là cận trên một phía 95%):

| Tiêu chí | Số liệu | Kết luận |
|---|---|---|
| 1. Đúng đắn | đủ 1 000 verdict, 0 lỗi correctness, validate nghiêm ngặt 250/250, PSR 250/250 | đạt |
| 2a. Mười tiêu chí mục 5.3 so với SEM-RRT* | 10/10 | đạt |
| 2b. J₃₀ không kém A4 quá 0,1% | gộp −0,003% [+0,008%] | đạt |
| 3. Tốc độ | SEM / A5 = 4,895 / 0,790 = **6,20** (ngưỡng 5); A5 nhanh hơn ở 249/250 cặp (ngưỡng 90%) | đạt |

**Thời gian** (giây, trung bình 250 lượt; Time là thời gian solve, phần trước solve chỉ báo kèm):

| Nhánh | Solve | Trước solve | Tổng | SEM / nhánh (solve) | SEM / nhánh (tổng) | Nhanh hơn SEM (solve) |
|---|---:|---:|---:|---:|---:|---:|
| `sem_native` | 4,895 | 0,238 | 5,133 | — | — | — |
| `a4_rpbit_l33_m20` | 3,003 | 0,668 | 3,671 | 1,63 | 1,40 | 165/250 |
| **`a5_rpbit_l33_w4000`** | **0,790** | 0,246 | **1,036** | **6,20** | **4,95** | **249/250** |
| `a5_rpbit_l33_w4000_eager` (C1 + C2) | 1,025 | 0,244 | 1,269 | 4,78 | 4,04 | 245/250 |

Theo họ, SEM / A5 (solve): `mixed_obstacles` 8,26; `rolling_terrain` 7,73; `narrow_passage` 5,16;
`traversable_hill` 4,78; `ridge_pass` 4,14. A5 nhanh hơn SEM ở mọi cặp trừ một (`ridge_pass_111010`, seed 1116004:
1,76 s so với 1,12 s).

**Bảng theo kiểu Table II của bài SEM-RRT*** (IROS 2025). PSR = số lượt thành công / số lượt; APL, PRI, STI và Time là
trung bình ± độ lệch chuẩn (quần thể) trên các đường hợp lệ. STI ở bảng này tính cho từng đường (số góc gấp > 30° /
L_H) rồi lấy trung bình, nên khác STI gộp (Σ góc gấp / Σ L_H) của `REPORT.md`. Time là thời gian solve (ms). In đậm là
giá trị tốt nhất trong từng nhóm, so trên số chưa làm tròn. Mỗi họ có 50 lượt (10 bản đồ × 5 planner seed), khác bài
gốc (100 lượt cho một bài toán).

| Scenario | Method | PSR ↑ | APL[m] ↓ | PRI ↓ | STI ↓ | Time[ms] ↓ |
|---|---|---:|---:|---:|---:|---:|
| traversable_hill | SEM-RRT* | **100%** (50/50) | 34,29 ± 1,26 | 1,04 ± 0,44 | 0,010 ± 0,025 | 2984 ± 1422 |
|  | A4 / RP-BIT* | **100%** (50/50) | **34,24 ± 1,25** | **1,04 ± 0,44** | **0,000 ± 0,000** | 2011 ± 288 |
|  | A5 chỉ C1 + C2 | **100%** (50/50) | 34,24 ± 1,25 | 1,04 ± 0,44 | **0,000 ± 0,000** | 771 ± 79 |
|  | A5 / RP-BIT* (chính) | **100%** (50/50) | 34,24 ± 1,25 | 1,04 ± 0,44 | **0,000 ± 0,000** | **624 ± 118** |
| ridge_pass | SEM-RRT* | **100%** (50/50) | 38,93 ± 1,82 | **8,62 ± 1,98** | 0,079 ± 0,047 | 2889 ± 1581 |
|  | A4 / RP-BIT* | **100%** (50/50) | 38,68 ± 1,87 | 8,64 ± 1,99 | 0,009 ± 0,015 | 2761 ± 613 |
|  | A5 chỉ C1 + C2 | **100%** (50/50) | 38,80 ± 2,21 | 8,62 ± 1,98 | **0,009 ± 0,014** | 1037 ± 287 |
|  | A5 / RP-BIT* (chính) | **100%** (50/50) | **38,67 ± 1,91** | 8,64 ± 1,97 | 0,012 ± 0,018 | **698 ± 228** |
| rolling_terrain | SEM-RRT* | **100%** (50/50) | 36,01 ± 1,05 | 5,12 ± 1,72 | 0,109 ± 0,087 | 6135 ± 4397 |
|  | A4 / RP-BIT* | **100%** (50/50) | 35,77 ± 1,02 | **5,11 ± 1,71** | 0,004 ± 0,012 | 3297 ± 702 |
|  | A5 chỉ C1 + C2 | **100%** (50/50) | **35,76 ± 1,01** | 5,12 ± 1,71 | 0,004 ± 0,013 | 1037 ± 182 |
|  | A5 / RP-BIT* (chính) | **100%** (50/50) | 35,78 ± 1,00 | 5,12 ± 1,71 | **0,003 ± 0,009** | **794 ± 75** |
| narrow_passage | SEM-RRT* | **100%** (50/50) | 36,55 ± 2,13 | 2,77 ± 0,88 | 0,074 ± 0,063 | 4474 ± 2757 |
|  | A4 / RP-BIT* | **100%** (50/50) | 36,37 ± 2,13 | 2,77 ± 0,88 | **0,000 ± 0,000** | 3326 ± 741 |
|  | A5 chỉ C1 + C2 | **100%** (50/50) | 36,45 ± 2,04 | **2,76 ± 0,89** | **0,000 ± 0,000** | 1092 ± 377 |
|  | A5 / RP-BIT* (chính) | **100%** (50/50) | **36,26 ± 2,26** | 2,77 ± 0,88 | **0,000 ± 0,000** | **867 ± 201** |
| mixed_obstacles | SEM-RRT* | **100%** (50/50) | 41,04 ± 6,79 | 4,19 ± 0,40 | 0,109 ± 0,077 | 7992 ± 5038 |
|  | A4 / RP-BIT* | **100%** (50/50) | **40,82 ± 6,76** | 4,18 ± 0,39 | **0,003 ± 0,008** | 3620 ± 816 |
|  | A5 chỉ C1 + C2 | **100%** (50/50) | 40,87 ± 6,80 | 4,17 ± 0,39 | 0,005 ± 0,010 | 1188 ± 333 |
|  | A5 / RP-BIT* (chính) | **100%** (50/50) | 40,89 ± 6,75 | **4,17 ± 0,39** | 0,006 ± 0,010 | **968 ± 362** |
| Tất cả (250 cặp) | SEM-RRT* | **100%** (250/250) | 37,36 ± 4,11 | 4,35 ± 2,84 | 0,076 ± 0,073 | 4895 ± 3894 |
|  | A4 / RP-BIT* | **100%** (250/250) | 37,18 ± 4,08 | 4,35 ± 2,85 | **0,003 ± 0,010** | 3003 ± 869 |
|  | A5 chỉ C1 + C2 | **100%** (250/250) | 37,23 ± 4,13 | **4,34 ± 2,84** | 0,004 ± 0,010 | 1025 ± 307 |
|  | A5 / RP-BIT* (chính) | **100%** (250/250) | **37,17 ± 4,11** | 4,35 ± 2,84 | 0,004 ± 0,011 | **790 ± 252** |

**So với kỳ vọng ghi trước.**
- Tiêu chí 1, 2a và 2b đạt như kỳ vọng. Tiêu chí 3 tốt hơn kỳ vọng: 6,20 so với dự đoán 5,1–5,2.
- Theo họ: `traversable_hill` dưới 5 như dự đoán; `narrow_passage` trên 5 (dự đoán dưới 5); `ridge_pass` dưới 5 (không
  được dự đoán).
- Tính cả phần trước solve, tỉ số là 4,95 (chỉ báo kèm, không chấm; dev lần 3: 5,26).
- Nhánh eager chậm hơn nhánh chính (1,025 so với 0,790 s) với J₃₀ gần bằng A4 (+0,035%), như dự đoán.

**Đọc kết quả.**
- **Tỉ số 6,20 là tỉ số của hai trung bình** (đúng tiêu chí đã chốt) và chịu ảnh hưởng của các lượt SEM dài. Tỉ số
  hai trung vị là 4,92, trung bình nhân của tỉ số từng cặp là 5,00, bỏ 25 lượt SEM dài nhất còn 4,94. Hai lượt SEM chạm
  trần 20 s (`mixed_obstacles`) làm SEM có lợi; bỏ hai cặp đó tỉ số là 6,07.
- **Chất lượng so với SEM:** APL −0,52% [−0,38%], PRI −0,03% [+0,21%], ΔJ₃₀ −0,92 [−0,78], STI gộp 0,0047 so với 0,078.
  **So với A4:** J₃₀ −0,003%; 1 slot kém hơn 0,1% (+0,102%, `ridge_pass_111009` seed 1116001), 4 slot tốt hơn 0,1%.
- **Nghiệm khởi tạo (C4):** được công bố ở 245/250 lượt; 5 lượt nghiệm khởi tạo không an toàn, đều ở `ridge_pass`. Đường cuối
  chính là nghiệm khởi tạo ở 47/250 lượt (dev: 6/75). BIT* cải thiện nghiệm khởi tạo trung bình 0,048%, nhiều nhất 0,59%. Nghiệm
  đầu tiên của A5 công bố lúc khoảng 0,227 s và chỉ cách J₃₀ cuối trung bình 0,06%; với A4 và nhánh eager, 92 và 90
  lượt có nghiệm đầu kém J₃₀ cuối hơn 1%.
- **C3 + C4 đóng góp nhiều hơn trên dev:** từ nhánh eager sang nhánh chính, Time giảm 0,235 s (23%), so với khoảng
  0,08 s trên dev. Không có C3 + C4, tỉ số chỉ là 4,78.
- **Chia thời gian solve của nhánh chính** (trung bình): setup 0,128 s, `rpRefine` 0,253 s (gồm tinh chỉnh nghiệm khởi tạo),
  phần còn lại 0,409 s (BIT* và A* trên lưới của nghiệm khởi tạo); riêng nghiệm khởi tạo 0,096 s.
- **Anytime:** tại 0,1 s chưa nhánh RP-BIT* nào có đường, còn SEM có 250/250. Tại 0,25 s A5 có đường an toàn ở 220/250
  lượt; từ đó trở đi, trên các cặp đều có đường, J₃₀ của A5 thấp hơn SEM ở mọi checkpoint (cận trên đều âm).
- A4 trên lượt này: SEM / A4 = 1,63 (held-out selfstop 1,57, PUTN 1,49).
- Held-out này đã dùng: không chạy lại, không thêm seed, không gộp với các held-out trước; Time trên Kaggle không so
  với số đo trên Windows.

### 6.12 Chốt kế hoạch held-out thứ hai trên Kaggle: chỉ A5 và SEM-RRT*, trần 10 s (22/11/2026; đã chạy, kết quả ở 6.14)

Bản kế hoạch: `logs/a4_rpbit_a5_10s_20261122/registration.json`, cấu hình `configs/a4_rpbitstar_v1_a5_10s_kaggle.json`.
Người dùng yêu cầu sau khi xem kết quả 6.11. Họ chọn trần 10 s, chỉ chạy hai phương pháp, dùng seed mới, và giữ
tiêu chí 1, 2a, 3 với ngưỡng cũ. Không chạy A4 nên không chấm 2b.

| Mục | Nội dung |
|---|---|
| Nhánh | `sem_native`, `a5_rpbit_l33_w4000` (chính); tham số y như 6.10 |
| Đầu vào | 5 họ × seed bản đồ 121001–121010 × planner seed 1216001–1216005 = 250 slot; chưa dùng ở đâu trước đó |
| Pha | `smoke_a5_10s` 14, `gate_a5_10s` 10 (seed 51001, 10 s), `heldout_a5_10s` 500 lượt |
| Thực thi | Kaggle, 1 làn trên CPU 0, mỗi lúc một lượt; validate trên 4 lõi; 34 nhóm CTest như 6.10 |
| Chấm | `tools/analyze_rp_bit.py` và `tools/analyze_rp_bit_a5_sem.py`: tiêu chí 1, 2a, 3 với hàm và ngưỡng của `tools/analyze_rp_bit_a5.py` |

Trên dữ liệu 20 s của mục 6.11, công cụ chấm mới cho đúng các tiêu chí 1, 2a, 3 và mục thời gian của SEM và A5 như
công cụ cũ. Bản kế hoạch ghi hash của cấu hình, từng pha và 27 file nguồn: 26 file của 6.10, không đổi, cộng công cụ
chấm mới. Bộ điều khiển là `kaggle_a4_rpbit/a5_10s.py`.

Dự đoán ghi trước, tính từ 6.11:
- A5 không chạy quá 2,7 s, nên trần 10 s không ảnh hưởng A5.
- Có 29/250 lượt SEM chạy quá 10 s. Nếu cắt các lượt này ở 10 s, tỉ số SEM / A5 giảm từ 6,20 xuống 5,62.
- Chất lượng của SEM ở 10 s bằng ở 20 s.
- Kiểm tra dễ trượt nhất trong 2a là `pri_target_lower`. Ở 20 s, chênh lệch PRI gộp là −0,03%, khoảng tin cậy 95% là
  [−0,31%; +0,26%].

### 6.13 Chốt kế hoạch ablation trên Kaggle: giai thừa 2⁴ của C1–C4, cạnh SEM-RRT* (22/11/2026; đã chạy, kết quả ở 6.15)

Bản kế hoạch: `logs/a4_rpbit_a5_ablation_20261122/registration.json`, cấu hình `configs/a4_rpbitstar_v1_a5_ablation_kaggle.json`.
Người dùng chọn giai thừa đầy đủ, chạy trên Kaggle với seed mới và 150 slot, không thêm phần độ nhạy tham số, rồi
thêm SEM-RRT* làm mốc tham chiếu. Bậc thang ở 6.6 chỉ đo mỗi cơ chế theo một thứ tự trên bản đồ đã thấy; giai thừa
đo mọi tổ hợp.

| Mục | Nội dung |
|---|---|
| Ô | 16 tổ hợp bật/tắt, ghi `C1C2C3C4`. C1 tắt = batch 200 mẫu cố định như A4; C1 bật = `batch_min` 500 và batch lớn dần. Mọi tham số khác giữ như nhánh chính (W = 4 000, λ = 33). |
| Hai ô đầu mút | 0000 trùng từng bit với A4; 1111 là `a5_rpbit_l33_w4000`; 1100 là nhánh C1 + C2 của 6.10 |
| Tham chiếu | `sem_native` ở mọi pha; A4 thật chỉ chạy ở cổng, để kiểm 0000 ≡ A4 |
| Đầu vào | 5 họ × seed bản đồ 131001–131010 × planner seed 1316001–1316003 = 150 slot; chưa dùng ở đâu trước đó |
| Pha | `smoke_a5_abl` 119, `gate_a5_abl` 90, `heldout_a5_abl` 2 550 lượt; trần 20 s; Kaggle, 1 làn trên CPU 0; khoảng 6–7 giờ |
| Cổng | như 6.10, thêm: đường cuối trùng từng byte ở mọi cặp ô chỉ khác C2 và giữa 0000 với A4 |
| Phân tích | `tools/analyze_rp_bit_a5_ablation.py` |

Phân tích ghép theo slot, trên các slot mà cả 16 ô đều có đường an toàn. Bootstrap theo bản đồ rồi theo seed như các
báo cáo trước. Có ba thước đo: Time solve, log Time, và J₃₀ tương đối so với ô 0000. Các đại lượng ước lượng:
- hiệu ứng chính của mỗi Ci;
- sáu tương tác hai chiều;
- phần Shapley của T(1111) − T(0000), không phụ thuộc thứ tự thêm cơ chế, bốn phần cộng lại đúng bằng tổng;
- bỏ từng Ci khỏi A5, và thêm từng Ci vào A4.

Luật đọc: Ci "giảm Time" khi cận trên 95% của hiệu ứng chính < 0; Ci "không làm kém chất lượng" khi cận trên của
ΔJ₃₀ tương đối ≤ +0,1%. Không có phán quyết đạt/không đạt chung.

Chạy thử trên Windows (không phải bằng chứng):
- Smoke 119/119 và gate 90/90 đã validate nghiêm ngặt, 0 lỗi correctness.
- 96/96 cặp chỉ khác C2 và 5/5 cặp 0000 / A4 có đường cuối trùng nhau.
- Trên 5 map cổng, phần Shapley của C1, C2, C3, C4 là 43%, 24%, 17% và 16%.
- C3 tiết kiệm nhiều hơn hẳn khi C1 tắt (tương tác C1 × C3 = +0,34 s), điều bậc thang ở 6.6 không thấy được.

### 6.14 Kết quả held-out thứ hai trên Kaggle: A5 và SEM-RRT*, trần 10 s (22/11/2026)

**Lượt chạy và kiểm chứng.**
- Kernel `notebook4b027d69a4`, Xeon 2,2 GHz. Một phiên từ 14:16 đến 16:34 UTC ngày 22/11, khoảng 2,3 giờ; thu thập
  held-out xong trong một đoạn.
- Cổng trên Linux: 34/34 nhóm CTest. `smoke_a5_10s` thành công 13/14 (lượt hỏng là SEM-RRT* trên
  `nodata_thin_obstacle`, như lần 20 s) và `gate_a5_10s` 10/10, mọi lượt A5 đều thành công, 0 lỗi correctness. SEM
  Python và C++ trùng từng bit 10/10.
- Held-out: 500/500 lượt, mỗi lượt bắt đầu đúng một lần, tất cả trên CPU 0 và không lúc nào hai lượt chạy cùng nhau;
  0 lỗi correctness. Validate nghiêm ngặt mọi snapshot của nhánh chính: 250/250 đạt.
- Biên bản thay đổi ghi lúc 14:48:23, trước lượt held-out đầu tiên (14:51:56). Hash của bản kế hoạch
  (`c4590467…`), của config, từng pha và binary Linux trùng nhau ở mọi chỗ ghi; binary Linux trùng với lần 20 s; 27 file
  nguồn trong bản kế hoạch trùng với cây làm việc.
- Báo cáo dựng lại trên máy cục bộ bằng `tools/analyze_rp_bit.py` và `tools/analyze_rp_bit_a5_sem.py` trùng báo cáo
  Kaggle ở mọi khóa, chỉ khác đường dẫn thư mục (`logs/a4_rpbit_a5_10s_20261122/heldout_receipt.json`).
- Báo cáo đầy đủ ở `reports/a4_rpbit_a5_10s_kaggle_20261122/heldout_a5_10s/` (`REPORT.md`, `A5_VERDICT.md`,
  `TABLE2_STYLE.md`); verdict ở `results/a4_rpbit_a5_10s_kaggle_20261122/`. Kho trial thô 2,10 GB chỉ nằm trong
  `C:\Users\Long\Downloads\notebook4b027d69a4_output`.

**Ba tiêu chí đã chốt** (nhánh chính `a5_rpbit_l33_w4000`; trong ngoặc là cận trên một phía 95%):

| Tiêu chí | Số liệu | Kết luận |
|---|---|---|
| 1. Đúng đắn | đủ 500 verdict, 0 lỗi correctness, validate nghiêm ngặt 250/250, PSR 250/250 | đạt |
| 2a. Mười tiêu chí mục 5.3 so với SEM-RRT* | 10/10; `pri_target_lower`: PRI gộp −0,45% [−0,13%] | đạt |
| 3. Tốc độ | SEM / A5 = 5,354 / 1,004 = **5,33** (ngưỡng 5); A5 nhanh hơn ở 247/248 cặp (ngưỡng 90%) | đạt |

**Thời gian** (giây, trung bình trên các lượt có đường an toàn: SEM 248, A5 250; tỉ số tính trên 248 cặp):

| Nhánh | Solve | Trước solve | Tổng | SEM / nhánh (solve) | SEM / nhánh (tổng) | Nhanh hơn SEM (solve) |
|---|---:|---:|---:|---:|---:|---:|
| `sem_native` | 5,354 | 0,263 | 5,617 | — | — | — |
| **`a5_rpbit_l33_w4000`** | **1,000** | 0,275 | **1,275** | **5,33** | **4,39** | **247/248** |

Theo họ, SEM / A5 (solve): `ridge_pass` 6,37; `rolling_terrain` 5,81; `narrow_passage` 5,27; `mixed_obstacles` 5,01;
`traversable_hill` 4,24. A5 nhanh hơn SEM ở mọi cặp trừ một (`rolling_terrain_121008`, seed 1216003: 2,42 s so với
1,44 s).

**Bảng theo kiểu Table II của bài SEM-RRT*** (cách tính như ở 6.11):

| Scenario | Method | PSR ↑ | APL[m] ↓ | PRI ↓ | STI ↓ | Time[ms] ↓ |
|---|---|---:|---:|---:|---:|---:|
| traversable_hill | SEM-RRT* | **100%** (50/50) | 33,64 ± 0,59 | 0,97 ± 0,48 | 0,007 ± 0,021 | 2842 ± 1246 |
|  | A5 / RP-BIT* | **100%** (50/50) | **33,61 ± 0,57** | **0,97 ± 0,48** | **0,000 ± 0,000** | **671 ± 129** |
| ridge_pass | SEM-RRT* | **100%** (50/50) | 37,92 ± 1,82 | 7,53 ± 2,09 | 0,098 ± 0,081 | 4431 ± 2600 |
|  | A5 / RP-BIT* | **100%** (50/50) | **37,71 ± 1,85** | **7,50 ± 2,06** | **0,002 ± 0,007** | **696 ± 158** |
| rolling_terrain | SEM-RRT* | **100%** (50/50) | 36,10 ± 0,48 | 4,77 ± 1,39 | 0,117 ± 0,081 | 6417 ± 2786 |
|  | A5 / RP-BIT* | **100%** (50/50) | **35,85 ± 0,53** | **4,75 ± 1,39** | **0,004 ± 0,012** | **1105 ± 533** |
| narrow_passage | SEM-RRT* | **100%** (50/50) | 36,77 ± 1,45 | **3,11 ± 0,78** | 0,074 ± 0,069 | 6216 ± 2868 |
|  | A5 / RP-BIT* | **100%** (50/50) | **36,47 ± 1,39** | 3,11 ± 0,78 | **0,000 ± 0,000** | **1179 ± 478** |
| mixed_obstacles | SEM-RRT* | 96% (48/50) | 44,97 ± 10,79 | **3,22 ± 1,63** | 0,084 ± 0,065 | 6927 ± 2747 |
|  | A5 / RP-BIT* | **100%** (50/50) | **44,62 ± 10,85** | 3,32 ± 1,73 | **0,004 ± 0,008** | **1351 ± 499** |
| Tất cả (250 lượt) | SEM-RRT* | 99,2% (248/250) | 37,82 ± 6,16 | **3,92 ± 2,59** | 0,076 ± 0,077 | 5354 ± 2943 |
|  | A5 / RP-BIT* | **100%** (250/250) | **37,65 ± 6,22** | 3,93 ± 2,58 | **0,002 ± 0,008** | **1000 ± 484** |

Hai lượt SEM-RRT* không thành công đều ở `mixed_obstacles_121008` (seed 1216002 và 1216003): đường cuối không an
toàn vì thiếu điểm đỡ (`missing_sem_support`), không phải lỗi correctness. A5 có đường an toàn ở cả hai slot, với PRI
6,68. Vì bảng tính trên mọi đường hợp lệ, hai đường này chỉ có ở hàng A5, nên PRI của A5 trên `mixed_obstacles` trông
kém hơn (3,32 so với 3,22). Trên 48 cặp chung, A5 tốt hơn: 3,18 so với 3,22.

**So với kỳ vọng ghi trước** (mục 6.12):
- Tiêu chí 1 và 3 đạt như kỳ vọng. Tỉ số 5,33 thấp hơn mức dự đoán 5,6.
- `pri_target_lower` đạt: A5 có PRI thấp hơn SEM ở 158/248 cặp.
- SEM chạm trần 10 s ở 40/250 lượt: 14 `mixed_obstacles`, 11 `narrow_passage`, 11 `rolling_terrain`, 4
  `ridge_pass`. Con số này nhiều hơn 29/250 tính trên bản đồ 20 s.
- Theo họ, các dự đoán tính từ bản đồ 20 s không khớp: `ridge_pass` 6,37 (dự đoán 4,14), `traversable_hill` 4,24
  (4,78), `mixed_obstacles` 5,01 (6,85). Các bản đồ mới khác bản đồ 20 s.
- Tính cả phần trước solve, tỉ số là 4,39 (chỉ báo kèm, không chấm).

**Đọc kết quả.**
- **Tỉ số 5,33 là tỉ số của hai trung bình** (đúng tiêu chí đã chốt):
  - tỉ số hai trung vị là 5,50;
  - trung vị của tỉ số từng cặp là 5,17;
  - trung bình nhân của tỉ số từng cặp là 4,91.
- **SEM chạm trần ở 40 lượt, nên Time của SEM bị cắt.** Điều này làm tỉ số nghiêng về phía bất lợi cho A5.
- **A5 dừng muộn hơn trên các bản đồ này:** trung bình 1,000 s, trung vị 0,83 s, lâu nhất 3,34 s (lượt 20 s: trung
  bình 0,790 s, lâu nhất 2,7 s). SEM cũng chạy lâu hơn dù trần thấp hơn, nên các bản đồ mới khó hơn.
- **Chất lượng so với SEM** (trên 248 cặp):
  - APL −0,36% [−0,16%], PRI −0,45% [−0,13%], ΔJ₃₀ −1,06 [−0,83];
  - STI gộp 0,0023 so với 0,0765;
  - tổng số góc gấp 22 so với 718.
- **Nghiệm khởi tạo (C4):**
  - Được công bố ở 235/250 lượt. 15 lượt nghiệm khởi tạo không an toàn: 10 ở `ridge_pass`, 5 ở `mixed_obstacles`.
  - Đường cuối chính là nghiệm khởi tạo ở 39/250 lượt.
  - BIT* cải thiện nghiệm khởi tạo trung bình 0,066%, nhiều nhất 0,70%.
  - Nghiệm đầu tiên công bố lúc 0,243 s (trung bình), cách J₃₀ cuối trung bình 0,16%. Chỉ 5 lượt có nghiệm đầu kém
    hơn J₃₀ cuối quá 1%.
- **Chia thời gian solve** (trung bình): setup 0,138 s, `rpRefine` 0,296 s (gồm tinh chỉnh nghiệm khởi tạo), phần còn lại
  0,567 s (BIT* và A* trên lưới của nghiệm khởi tạo); riêng nghiệm khởi tạo 0,099 s.
- **Anytime:**
  - Tại 0,1 s A5 chưa có đường, SEM có 250/250.
  - Tại 0,25 s A5 có đường an toàn ở 166/250 lượt (lượt 20 s: 220/250); từ 0,5 s trở đi là 250/250.
  - Trên các cặp đều có đường, J₃₀ của A5 thấp hơn SEM ở mọi checkpoint từ 0,25 s, cận trên đều âm.
  - A5 đạt J₃₀ cuối của SEM ở 248/248 cặp, sau trung vị 0,238 s.
- Held-out này đã dùng: không chạy lại, không thêm seed, không gộp với các held-out trước; Time trên Kaggle không so
  với số đo trên Windows.

### 6.15 Kết quả ablation trên Kaggle: giai thừa 2⁴ của C1–C4, cạnh SEM-RRT* (22/11/2026)

**Lượt chạy và kiểm chứng.**
- Kernel `notebook35fba604a3`, AMD EPYC 7B12 (hai held-out trước chạy trên Xeon 2,2 GHz). Một phiên từ 16:59 đến
  20:34 UTC ngày 22/11, khoảng 3,6 giờ (dự kiến 6–7 giờ). Thu thập held-out mất 2,1 giờ, chia 3 đoạn trong cùng phiên:
  controller đóng đoạn ở mốc mềm mỗi giờ, xuất dữ liệu, rồi chạy tiếp các lượt chưa bắt đầu.
- Cổng trên Linux: 34/34 nhóm CTest, test bundle 29/29. `smoke_a5_abl` thành công 118/119 (lượt hỏng là SEM-RRT* trên
  `nodata_thin_obstacle` ở trần 2 s, như các lần trước) và `gate_a5_abl` 90/90, mọi lượt A4 và A5 đều thành công, 0 lỗi
  correctness. Ở cổng, đường cuối trùng nhau ở 40/40 cặp ô chỉ khác C2 và 5/5 cặp 0000 / A4. SEM Python và C++ trùng
  từng bit 10/10.
- Held-out: 2 550/2 550 lượt, mỗi lượt bắt đầu đúng một lần, tất cả trên CPU 0 và không lúc nào hai lượt chạy cùng
  nhau; 0 lỗi correctness. Validate nghiêm ngặt mọi snapshot của ô 1111: 150/150 đạt.
- Biên bản thay đổi ghi lúc 17:30:18, trước lượt held-out đầu tiên (17:32:50). Hash của bản kế hoạch
  (`75b0df42…`), của config, từng pha và binary Linux trùng nhau ở mọi chỗ ghi; binary Linux trùng với hai lần trước;
  27 file nguồn trong bản kế hoạch trùng với cây làm việc.
- Báo cáo dựng lại trên máy cục bộ bằng `tools/analyze_rp_bit.py` và `tools/analyze_rp_bit_a5_ablation.py` trùng báo
  cáo Kaggle ở mọi khóa, trừ đường dẫn thư mục và chữ số cuối của vài ước lượng trên log Time (lệch lớn nhất 6·10⁻¹⁷,
  do hàm log của Windows và Linux). Ba file của mỗi trial mà công cụ ablation cần (`path_xy.csv`, `worker.json`,
  `progress.jsonl`) được tách từ kho trial thô (`logs/a4_rpbit_a5_ablation_20261122/heldout_receipt.json`).
- Báo cáo đầy đủ ở `reports/a4_rpbit_a5_ablation_kaggle_20261122/heldout_a5_abl/` (`REPORT.md`, `A5_ABLATION.md`,
  `TABLE2_STYLE.md`); verdict ở `results/a4_rpbit_a5_ablation_kaggle_20261122/`. Kho trial thô 3,52 GB chỉ nằm trong
  `C:\Users\Long\Downloads\notebook35fba604a3_output`.

**Đủ dữ liệu.** Cả 16 ô có đường an toàn ở 150/150 slot, nên mọi đại lượng dùng đủ 150 slot. 1 200/1 200 cặp ô chỉ
khác C2 có đường cuối trùng từng byte (`path_xy.csv`), không cặp nào bị bỏ qua.

**Đóng góp của từng cơ chế** (Time solve, giây; trong ngoặc là cận trên một phía 95%). Tổng T(1111) − T(0000) =
−1,604 s [95%: −1,806; −1,427]:

| Cơ chế | Hiệu ứng chính | Shapley | Phần của tổng | Bỏ khỏi A5 | Thêm vào A4 | ΔJ₃₀ (hiệu ứng chính) | Giảm Time | Không kém chất lượng |
|---|---:|---:|---:|---:|---:|---:|---|---|
| C1 | −0,738 [−0,672] | −0,734 | 45,8% | −0,459 | −0,992 | +0,004% [+0,009%] | có | có |
| C2 | −0,551 [−0,498] | −0,552 | 34,4% | −0,507 | −0,603 | +0,000% [+0,000%] | có | có |
| C3 | −0,215 [−0,191] | −0,210 | 13,1% | −0,059 | −0,345 | +0,002% [+0,004%] | có | có |
| C4 | −0,109 [−0,043] | −0,107 | 6,7% | −0,108 | −0,097 | −0,003% [+0,001%] | có | có |

"Bỏ khỏi A5" là T(1111) − T(1111 bỏ Ci); "Thêm vào A4" là T(0000 thêm Ci) − T(0000). Âm nghĩa là có Ci thì nhanh hơn.
Theo luật đọc đã chốt, cả bốn cơ chế đều giảm Time và không làm kém chất lượng.

**Tương tác** (hiệu ứng của Ci khi Cj bật trừ khi Cj tắt, giây; khoảng 95%). Dương nghĩa là Ci tiết kiệm ít hơn khi Cj
đã bật:

| Cặp | Ước lượng | 95% |
|---|---:|---|
| C1 × C2 | +0,127 | [+0,099; +0,158] |
| C1 × C3 | +0,359 | [+0,303; +0,417] |
| C1 × C4 | +0,050 | [−0,053; +0,171] |
| C2 × C3 | −0,020 | [−0,040; −0,003] |
| C2 × C4 | −0,007 | [−0,041; +0,025] |
| C3 × C4 | −0,050 | [−0,105; +0,015] |

**Từng ô** (Time solve trung bình trên 150 lượt; tỉ số với SEM tính trên 148 cặp mà SEM có đường an toàn; số batch,
số lần tinh chỉnh và thời gian tinh chỉnh là trung bình mỗi lượt):

| Ô | Time (s) | SEM / ô | Nhanh hơn SEM | Batch | Tinh chỉnh | Thời gian tinh chỉnh (s) | Đường cuối là nghiệm khởi tạo |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0000 (= A4) | 2,230 | 1,56 | 104/148 | 23,7 | 16,22 | 0,780 | — |
| 0001 | 2,133 | 1,63 | 100/148 | 21,5 | 15,51 | 0,736 | 13 |
| 0010 | 1,886 | 1,85 | 116/148 | 23,9 | 8,29 | 0,423 | — |
| 0011 | 1,715 | 2,04 | 121/148 | 22,1 | 5,51 | 0,262 | 28 |
| 0100 | 1,627 | 2,14 | 123/148 | 23,7 | 16,22 | 0,780 | — |
| 0101 | 1,533 | 2,26 | 123/148 | 21,5 | 15,51 | 0,732 | 13 |
| 0110 | 1,260 | 2,76 | 135/148 | 23,9 | 8,29 | 0,420 | — |
| 0111 | 1,086 | 3,20 | 138/148 | 22,1 | 5,51 | 0,260 | 28 |
| 1000 | 1,239 | 2,81 | 133/148 | 6,7 | 5,81 | 0,295 | — |
| 1001 | 1,169 | 2,97 | 137/148 | 5,3 | 5,47 | 0,268 | 25 |
| 1010 | 1,217 | 2,86 | 133/148 | 6,7 | 5,38 | 0,275 | — |
| 1011 | 1,133 | 3,06 | 139/148 | 5,4 | 3,77 | 0,180 | 32 |
| 1100 | 0,760 | 4,59 | 146/148 | 6,7 | 5,81 | 0,296 | — |
| 1101 | 0,686 | 5,06 | 147/148 | 5,3 | 5,47 | 0,267 | 25 |
| 1110 | 0,735 | 4,75 | 146/148 | 6,7 | 5,38 | 0,274 | — |
| **1111 (A5)** | **0,627** | **5,54** | 146/148 | 5,4 | 3,77 | 0,180 | 32 |

Mọi ô đều đạt 10/10 tiêu chí mục 5.3 so với SEM-RRT*, kể cả ô 0000.

**Bảng theo kiểu Table II của bài SEM-RRT*** (cách tính như ở 6.11; bảng đủ 17 nhánh ở `TABLE2_STYLE.md`):

| Scenario | Method | PSR ↑ | APL[m] ↓ | PRI ↓ | STI ↓ | Time[ms] ↓ |
|---|---|---:|---:|---:|---:|---:|
| traversable_hill | SEM-RRT* | **100%** (30/30) | 34,04 ± 0,93 | 1,21 ± 0,51 | 0,014 ± 0,025 | 1894 ± 825 |
|  | Ô 0000 (= A4) | **100%** (30/30) | **33,99 ± 0,92** | 1,20 ± 0,51 | **0,000 ± 0,000** | 1387 ± 173 |
|  | A5 / RP-BIT* (ô 1111) | **100%** (30/30) | 33,99 ± 0,92 | **1,20 ± 0,51** | **0,000 ± 0,000** | **430 ± 59** |
| ridge_pass | SEM-RRT* | **100%** (30/30) | 39,57 ± 2,48 | 7,09 ± 1,22 | 0,093 ± 0,067 | 3070 ± 1795 |
|  | Ô 0000 (= A4) | **100%** (30/30) | **39,49 ± 2,34** | 7,04 ± 1,20 | 0,006 ± 0,010 | 2027 ± 538 |
|  | A5 / RP-BIT* (ô 1111) | **100%** (30/30) | 39,61 ± 2,31 | **7,01 ± 1,23** | **0,005 ± 0,014** | **522 ± 251** |
| rolling_terrain | SEM-RRT* | **100%** (30/30) | 36,35 ± 1,96 | 4,84 ± 1,50 | 0,112 ± 0,071 | 5287 ± 3984 |
|  | Ô 0000 (= A4) | **100%** (30/30) | **36,07 ± 1,96** | 4,82 ± 1,46 | 0,002 ± 0,007 | 2398 ± 811 |
|  | A5 / RP-BIT* (ô 1111) | **100%** (30/30) | 36,10 ± 2,09 | **4,82 ± 1,46** | **0,001 ± 0,005** | **731 ± 198** |
| narrow_passage | SEM-RRT* | **100%** (30/30) | 36,36 ± 1,21 | 2,63 ± 0,74 | 0,065 ± 0,053 | 2505 ± 1457 |
|  | Ô 0000 (= A4) | **100%** (30/30) | **36,14 ± 1,16** | 2,63 ± 0,73 | **0,000 ± 0,000** | 2168 ± 288 |
|  | A5 / RP-BIT* (ô 1111) | **100%** (30/30) | 36,19 ± 1,26 | **2,62 ± 0,72** | **0,000 ± 0,000** | **594 ± 112** |
| mixed_obstacles | SEM-RRT* | 93,3% (28/30) | 46,67 ± 7,51 | **2,77 ± 0,48** | 0,094 ± 0,070 | 4726 ± 2741 |
|  | Ô 0000 (= A4) | **100%** (30/30) | 45,83 ± 8,05 | 2,78 ± 0,49 | **0,009 ± 0,014** | 3172 ± 995 |
|  | A5 / RP-BIT* (ô 1111) | **100%** (30/30) | **45,71 ± 8,03** | 2,79 ± 0,49 | 0,013 ± 0,015 | **858 ± 364** |
| Tất cả (150 lượt) | SEM-RRT* | 98,7% (148/150) | 38,49 ± 5,65 | 3,72 ± 2,28 | 0,075 ± 0,069 | 3480 ± 2748 |
|  | Ô 0000 (= A4) | **100%** (150/150) | **38,30 ± 5,70** | 3,70 ± 2,25 | **0,003 ± 0,009** | 2230 ± 863 |
|  | A5 / RP-BIT* (ô 1111) | **100%** (150/150) | 38,32 ± 5,68 | **3,69 ± 2,24** | 0,004 ± 0,010 | **627 ± 271** |

Hai lượt SEM-RRT* không thành công đều ở `mixed_obstacles_131009` (seed 1316002 và 1316003): đường cuối không an toàn
vì thiếu điểm đỡ (`missing_sem_support`), không phải lỗi correctness. Mọi ô A5 có đường an toàn ở cả hai slot. Vì vậy
APL của SEM trên `mixed_obstacles` tính trên 28 đường còn các ô trên 30; trên 28 cặp chung, ô 1111 ngắn hơn SEM 0,13 m
(−0,28%), không phải gần 1 m như bảng gợi ý. Trên `ridge_pass`, ô 1111 dài hơn SEM thật (+0,04 m, +0,10%) nhưng PRI
thấp hơn 1,06%.

**So với kỳ vọng ghi trước** (bản kế hoạch, `stated_expectation`):
- C1 có phần Shapley lớn nhất (45,8%) và ΔJ₃₀ +0,004%: đúng.
- C2 không đổi đường cuối nào (1 200/1 200 cặp): đúng.
- C3 giảm Time chủ yếu khi C1 tắt: thêm vào A4 −0,345 s, bỏ khỏi A5 chỉ −0,059 s; C1 × C3 dương. Đúng. Bậc thang ở 6.6
  đo C3 khi C1 đã bật, nên chỉ thấy −0,012 s.
- C4 giảm Time vừa phải (−0,109 s). Thêm C4 vào ô 0000 đưa J₃₀ tại 0,25 s từ 1,043 xuống 1,001 lần J₃₀ cuối của ô
  0000. Hiệu ứng lên J₃₀ cuối hơi âm (−0,003%), không hơi dương như dự đoán. Đường cuối là nghiệm khởi tạo ở 114/600 lượt
  của bốn ô bật cả C1 và C4 (19%; ô 1111: 32/150), sát mức khoảng 1/5 đã dự đoán.
- C1 × C2 và C1 × C3 dương, khoảng tin cậy nằm trên 0. C1 × C4 dương nhưng khoảng tin cậy chứa 0, nên chưa khẳng định
  được.
- Mọi ô nhanh hơn dự đoán: ô 1111 0,627 s (dự đoán khoảng 0,8), ô 1100 0,760 s (1,0), ô 0000 2,230 s (3,0). SEM cũng
  nhanh hơn: trung bình 3,48 s, so với 4,895 s ở 6.11. Lần này máy là AMD EPYC 7B12 thay vì Xeon 2,2 GHz, và bản đồ
  khác. Phiên chạy khoảng 3,6 giờ thay vì 6–7 giờ.
- Chạy thử trên 5 map cổng (Windows, 6.13) chia Shapley 43%, 24%, 17%, 16%; trên held-out là 46%, 34%, 13%, 7%.

**Đọc kết quả.**
- **C1 và C2 chiếm 80% phần giảm.** Tương tác giữa chúng (+0,127 s) nhỏ so với hai hiệu ứng chính.
- **C3 và C1 trùng phần lớn tác dụng.** Cả hai cùng giảm số lần tinh chỉnh: từ 16,22 lần mỗi lượt ở ô 0000 xuống 8,29
  khi chỉ có C3, 5,81 khi chỉ có C1, và 5,38 khi có cả hai. Khi C1 đã bật, C3 còn ít lần tinh chỉnh để hoãn.
- **C2: kiểm tra nhanh kết luận đạt cho mọi cạnh cần kiểm độ dốc** ở mọi ô có C2 (0 phép tính độ dốc chi tiết), như
  trên dev; địa hình dốc hơn sẽ được lợi ít hơn (mục 7).
- **Tốc độ so với SEM-RRT\*** (chỉ báo, ablation không chấm tiêu chí này):
  - SEM / ô 1111 là 5,54 theo tỉ số hai trung bình (148 cặp), 4,44 theo tỉ số hai trung vị, 4,69 theo trung bình nhân
    của tỉ số từng cặp. SEM không chạm trần 20 s lượt nào (lâu nhất 19,46 s), nhưng 4 lượt trên 10 s kéo trung bình
    lên.
  - Theo họ (tỉ số hai trung bình trên các cặp): `rolling_terrain` 7,23; `ridge_pass` 5,89; `mixed_obstacles` 5,38;
    `traversable_hill` 4,41; `narrow_passage` 4,21.
  - Ô 1111 chậm hơn SEM ở 2/148 cặp, cùng seed 1316003: `narrow_passage_131008` (0,80 s so với 0,63 s) và
    `mixed_obstacles_131008` (1,54 s so với 1,41 s).
  - Ô 0000 (A4) chậm hơn SEM ở 44/148 cặp. Ô 1111 nhanh hơn ô 0000 ở cả 150/150 cặp, trung bình nhân 3,59 lần.
- **Anytime:** tại 0,1 s chưa ô nào có đường. Tại 0,25 s, J₃₀ của các ô có C4 chỉ cao hơn J₃₀ cuối của ô 0000
  0,06–0,07%; các ô không có C4 cao hơn 0,4–4,3%.
- Held-out này đã dùng: không chạy lại, không thêm seed, không gộp với các held-out trước; Time trên Kaggle không so
  với số đo trên Windows.

### 6.16 Chốt kế hoạch held-out trên Kaggle: A5 so với SEM-RRT* và PUTN, trần 20 s (23/11/2026; đã chạy, kết quả ở 6.17)

Bản kế hoạch: `logs/a4_rpbit_a5_putn_20261123/registration.json`, cấu hình `configs/a4_rpbitstar_v1_a5_putn_kaggle.json`.
Người dùng yêu cầu sau ablation (6.15): so A5 với SEM-RRT* và PUTN, trần 20 s mỗi lượt. Trong hộp thoại, người dùng
chọn: giữ cả hai nhánh PUTN của held-out PUTN (`docs/A4_RP_BITSTAR.md` mục 6.11); không chạy A4; A5 so với từng nhánh
PUTN chấm bằng 10 tiêu chí mục 5.3, như A4 so với PUTN.

| Mục | Nội dung |
|---|---|
| Nhánh | `sem_native`, `a5_rpbit_l33_w4000` (chính), `putn_slope35`, `putn_source`; tham số y như 6.10 và held-out PUTN |
| Đầu vào | 5 họ × seed bản đồ 141001–141010 × planner seed 1416001–1416005 = 250 slot; chưa dùng ở đâu trước đó |
| Pha | `smoke_a5_putn` 28, `gate_a5_putn` 20 (seed 51001, 20 s), `heldout_a5_putn` 1 000 lượt |
| Thực thi | Kaggle, 1 làn trên CPU 0, mỗi lúc một lượt; validate trên 4 lõi; 37 nhóm CTest (34 của 6.10, thêm `putn_paper`, `putn_static`, `terrain_capi`) |
| Chấm | `tools/analyze_rp_bit.py` và `tools/analyze_rp_bit_a5_putn.py` |

Cách chấm:
- So với SEM-RRT*: tiêu chí 1, 2a, 3 với ngưỡng cũ, như 6.12. Không chạy A4 nên không chấm 2b. Kết luận A5 so với
  SEM chỉ đúng khi cả ba đạt.
- So với từng nhánh PUTN: 10 tiêu chí mục 5.3 trên tương phản đã chốt. Báo số tiêu chí đạt và tên tiêu chí trượt
  cho từng nhánh, không có kết luận đạt/trượt chung. `putn_slope35` − `putn_source` chỉ mô tả.

Bản kế hoạch ghi hash của cấu hình, từng pha và 34 file nguồn: 26 file của 6.10 (không đổi), 7 file của bản port PUTN
(không đổi từ held-out PUTN, commit 53c18bb) và công cụ chấm mới. `tools/analyze_rp_bit_a5_sem.py` đã bị hai bản kế hoạch
trước khóa và chỉ nhận SEM cạnh A5, nên công cụ mới dùng lại hàm, ngưỡng và phần Markdown của nó. Bộ điều khiển là
`kaggle_a4_rpbit/a5_putn.py`.

Chạy thử trên Windows (không phải bằng chứng):
- Smoke 24/28 và gate 17/20 thành công, 0 lỗi correctness, mọi lượt A5 thành công; cả hai cổng đạt luật của
  controller. SEM Python và C++ trùng 10/10; 37/37 nhóm CTest đạt.
- Lượt hỏng giống các lần trước: `putn_source` trên `tilted` và `ridge_pass`; `putn_slope35` trên `ridge_pass` và
  `mixed_obstacles`; SEM và hai nhánh PUTN trên `nodata_thin_obstacle` ở trần 2 s.
- Ở trần 20 s, PUTN thường tự dừng trước trần: `putn_slope35` 5/5 lượt cổng, `putn_source` 3/5. Ở 10 s trên Kaggle chỉ
  có 4/250 và 3/250 lượt tự dừng, nhưng máy Windows chạy PUTN nhanh hơn CPU của Kaggle.

Dự đoán ghi trước:
- So với SEM: tiêu chí 1 và 3 đạt, tỉ số khoảng 5,3–6,3 (6,20 ở 6.11 trên Xeon; 5,54 cho ô 1111 ở 6.15 trên AMD
  EPYC). Trong 2a, `pri_target_lower` dễ trượt nhất.
- So với từng nhánh PUTN: 8/10, trượt `apl_noninferior` và `apl_target_lower`, như A4 ở held-out PUTN.
- PUTN: `putn_source` hỏng gần hết `ridge_pass`; `putn_slope35` an toàn ở `mixed_obstacles` không quá 12/50; PSR
  khoảng 190 và 195/250 hoặc thấp hơn. Time trung bình của PUTN khoảng 10–20 s.
- Phiên khoảng 4,5–6,5 giờ; có thể phải chạy tiếp ở phiên thứ hai (`PAUSED_TIME`).

### 6.17 Kết quả held-out trên Kaggle: A5 so với SEM-RRT* và PUTN, trần 20 s (23/11/2026) — **không đạt**

**Kết luận.** Tiêu chí 1 và 3 đạt, nhưng **tiêu chí 2a không đạt (8/10)**. Theo luật ở mục 6.16, claim A5 so với SEM-RRT*
cần cả ba tiêu chí, nên **không có claim đó trên held-out này**. Hai kiểm tra hỏng đều là APL. Kết quả này phải được báo
cáo cùng các held-out đạt, không được bỏ đi.

**Lượt chạy và kiểm chứng.**
- Kernel `notebook3793b3511b`, AMD EPYC 7B12, một phiên khoảng 4,6 giờ (10:33–15:11 UTC ngày 23/11). Thu thập chia bốn
  đoạn trong cùng phiên.
- Cổng trên Linux: 37/37 nhóm CTest. `smoke_a5_putn` thành công 24/28 và `gate_a5_putn` 17/20. Các lượt hỏng thuộc SEM-RRT*
  hoặc PUTN, giống lần chạy thử ở 6.16; mọi lượt A5 đều thành công, 0 lỗi correctness. SEM Python và C++ trùng 10/10.
- Held-out: đủ 1 000/1 000 verdict, 0 lỗi correctness, 850 lượt thành công. Mỗi lượt bắt đầu đúng một lần trên CPU 0,
  không lúc nào hai lượt chạy cùng nhau. A5 được validate nghiêm ngặt 250/250.
- Biên bản chạy ghi lúc 11:02:13 UTC, trước lượt held-out đầu tiên (11:04:44). Bản kế hoạch (`cb4218e5…`), cấu hình và
  cả 34 file nguồn trùng blob của commit `f268177`. Binary Linux trùng ở mọi chỗ ghi, và trùng binary của các lần 6.11,
  6.14 và 6.15.
- Output gốc không còn trong Downloads nên được tải lại từ Kaggle ngày 30/11/2026; checksum khớp. Báo cáo dựng lại trên
  máy cục bộ bằng công cụ của chính commit `f268177` trùng báo cáo Kaggle ở mọi giá trị, chỉ khác đường dẫn thư mục.
- Biên nhận: `logs/a4_rpbit_a5_putn_20261123/heldout_receipt.json`. Verdict và báo cáo ở
  `results/a4_rpbit_a5_putn_kaggle_20261123/` và `reports/a4_rpbit_a5_putn_kaggle_20261123/heldout_a5_putn/` (gồm
  `TABLE2_STYLE.md`). Chúng chỉ có trên máy. Kho trial thô 2,83 GB nằm trong
  `C:\Users\Long\Downloads\notebook3793b3511b_output`.

**Ba tiêu chí đã chốt** (A5 so với SEM-RRT*; trong ngoặc là cận trên một phía 95%):

| Tiêu chí | Số liệu | Kết luận |
|---|---|---|
| 1. Đúng đắn | đủ 1 000 verdict, 0 lỗi correctness, validate nghiêm ngặt 250/250, PSR 250/250 | đạt |
| 2a. Mười tiêu chí mục 5.3 | 8/10 | **không đạt** |
| 3. Tốc độ | SEM / A5 = 3,180 / 0,621 = **5,13** (ngưỡng 5); nhanh hơn ở 246/249 cặp (ngưỡng 90%) | đạt |

Hai kiểm tra không đạt trong 2a:

| Kiểm tra | Số liệu | Ngưỡng |
|---|---|---|
| `apl_noninferior` | APL gộp +1,72%, cận trên **+4,13%** | cận trên < +1% |
| `apl_target_lower` | hiệu APL trung bình theo cặp **+0,689 m** | < 0 |

Tám kiểm tra còn lại đạt, trong đó PRI gộp −3,09% [−0,49%] và ΔJ₃₀ trung bình −1,034 [−0,855].

**Vì sao APL hỏng.** Hai bản đồ `mixed_obstacles` đóng góp +2,02 điểm % vào hiệu APL gộp +1,72%. Ở cả 10 cặp, đường của
A5 dài hơn nhiều nhưng có PRI và J₃₀ thấp hơn:

| Bản đồ | APL A5 / SEM (m) | ΔAPL | ΔPRI | ΔJ₃₀ |
|---|---|---:|---:|---:|
| `mixed_obstacles_141010` | khoảng 58 / 37 | +55,3% | −44,4% | −0,43% |
| `mixed_obstacles_141007` | khoảng 57 / 37 | +52,2% | −45,9% | −2,05% |

A5 có J₃₀ thấp hơn SEM ở **249/249 cặp**, kể cả 10 cặp này, và đường ngắn hơn ở 188/249 cặp. J₃₀ ghép chiều dài với rủi ro,
nên có thể chọn một đường dài hơn nhiều khi rủi ro giảm đủ. SEM-RRT* ở các cặp đó dừng trên đường ngắn hơn, có J₃₀ cao
hơn. Dữ liệu cho thấy sự đánh đổi này, nhưng chưa tách được vai trò của λ = 33, luật dừng và phép tìm kiếm.

Nếu bỏ hai bản đồ đó, hiệu APL gộp là −0,31%. Phép tính này được thực hiện **sau khi xem kết quả, chỉ để mô tả**. Nó
không đổi kết luận và không được dùng để lập luận rằng A5 đạt 2a.

**Thời gian** (giây, trung bình trên các lượt có đường an toàn của từng nhánh; tỉ số tính trên các cặp cùng an toàn):

| Nhánh | Solve | Trước solve | Tổng | SEM / nhánh (solve) | SEM / nhánh (tổng) | Nhanh hơn SEM (solve) |
|---|---:|---:|---:|---:|---:|---:|
| `sem_native` | 3,180 | 0,134 | 3,314 | — | — | — |
| **`a5_rpbit_l33_w4000`** | **0,620** | 0,153 | **0,773** | **5,13** | **4,29** | **246/249** |
| `putn_slope35` | 14,583 | 0,082 | 14,665 | 0,23 | 0,24 | 3/181 |
| `putn_source` | 16,950 | 0,083 | 17,033 | 0,19 | 0,20 | 0/170 |

- Theo họ, SEM / A5 (solve): `rolling_terrain` 6,97; `narrow_passage` 5,92; `ridge_pass` 5,48; `traversable_hill` 4,17;
  `mixed_obstacles` 3,40. Hai họ cuối dưới 5.
- Tỉ số 5,13 là tỉ số hai trung bình. Tỉ số hai trung vị là **4,28**, trung bình nhân của tỉ số từng cặp là **4,19**.
- A5 chậm hơn ở ba cặp: `mixed_obstacles_141007` (1,52 so với 1,14 s), `ridge_pass_141003` (0,94 so với 0,91 s) và
  `ridge_pass_141010` (0,78 so với 0,72 s), đều ở planner seed 1416001.
- Cả 250 lượt SEM-RRT* và cả 250 lượt A5 đều dừng do hội tụ.

**A5 so với từng nhánh PUTN** (A5 − PUTN; trong ngoặc là cận trên một phía 95%). Chỉ tính trên các cặp cùng an toàn, và
theo luật đã chốt thì **không có kết luận đạt/trượt chung**:

| Nhánh | PSR PUTN | Cặp | ΔAPL gộp | ΔPRI gộp | ΔJ₃₀ | PUTN / A5 (solve) | Đạt |
|---|---:|---:|---|---|---|---:|---:|
| `putn_slope35` | 181/250 | 181 | +9,39% [+16,24%] | −43,44% [−38,69%] | −68,5 [−61,1] | 25,6 | 8/10 |
| `putn_source` | 170/250 | 170 | +5,49% [+9,81%] | −40,05% [−33,15%] | −52,3 [−38,9] | 26,3 | 8/10 |

Cả hai đều trượt `apl_noninferior` và `apl_target_lower`: PUTN đi đường ngắn hơn nhưng PRI cao hơn nhiều, vì nó không tối
ưu trường rủi ro SEM. A5 nhanh hơn ở mọi cặp (181/181 và 170/170). PUTN là bản port tĩnh do dự án tự dựng.

- `putn_source` hỏng cả 50 lượt `ridge_pass`, 20 lượt `rolling_terrain` và 10 lượt `mixed_obstacles`. Trong 80 lượt đó,
  35 lượt có đầu mút mà PUTN không chấp nhận (`INVALID_NATIVE_ENDPOINTS`), 40 lượt hết giờ mà chưa có đường, và 5 lượt
  có đường cuối không an toàn.
- `putn_slope35` có đường không an toàn ở cả 50 lượt `mixed_obstacles`, 16 lượt `ridge_pass` và 3 lượt `narrow_passage`.

**Lượt an toàn theo họ bản đồ** (trên 50 lượt):

| Họ | SEM-RRT* | A5 | `putn_slope35` | `putn_source` |
|---|---:|---:|---:|---:|
| traversable_hill | 50 | 50 | 50 | 50 |
| ridge_pass | 50 | 50 | 34 | 0 |
| rolling_terrain | 50 | 50 | 50 | 30 |
| narrow_passage | 50 | 50 | 47 | 50 |
| mixed_obstacles | 49 | 50 | 0 | 40 |

SEM-RRT* hỏng 1 lượt (`mixed_obstacles_141001`, seed 1416003): đường cuối không an toàn vì thiếu điểm đỡ
(`missing_sem_support`), không phải lỗi correctness. A5 có đường an toàn ở slot đó.

**Bảng theo kiểu Table II của bài SEM-RRT*** (trung bình ± độ lệch chuẩn trên các đường hợp lệ của từng nhánh, không
ghép cặp; bản đủ theo họ ở `TABLE2_STYLE.md`):

| Phương pháp (250 lượt) | PSR ↑ | APL [m] ↓ | PRI ↓ | STI ↓ | Time [ms] ↓ |
|---|---:|---:|---:|---:|---:|
| SEM-RRT* | 99,6% (249/250) | 40,01 ± 9,11 | 4,13 ± 2,50 | 0,076 ± 0,074 | 3180 ± 2636 |
| A5 / RP-BIT* | **100%** (250/250) | 40,68 ± 9,73 | **4,00 ± 2,45** | **0,003 ± 0,009** | **620 ± 266** |
| `putn_slope35` | 72,4% (181/250) | **34,73 ± 1,36** | 6,98 ± 3,02 | 0,010 ± 0,019 | 14583 ± 4256 |
| `putn_source` | 68,0% (170/250) | 38,78 ± 8,69 | 4,55 ± 1,38 | 0,090 ± 0,083 | 16950 ± 5025 |

APL, PRI và STI của hai nhánh PUTN chỉ tính trên các bản đồ mà chúng có đường an toàn. Vì vậy **không so trực tiếp các
số này với hai hàng đầu**; hãy dùng bảng ghép cặp ở trên.

**So với kỳ vọng ghi trước** (mục 6.16):
- **Đúng:** tiêu chí 1 và 3 đạt; hai nhánh PUTN đều đạt 8/10 và trượt đúng hai tiêu chí APL; PSR của PUTN là 181 và
  170/250, Time trung bình 14,6 và 17,0 s; `putn_source` hỏng cả 50 lượt `ridge_pass`, `putn_slope35` không an toàn ở cả
  50 lượt `mixed_obstacles`; phiên mất khoảng 4,6 giờ.
- **Sai:** dự đoán `pri_target_lower` dễ trượt nhất, nhưng tiêu chí này đạt. **Hai kiểm tra APL bị trượt thì không được dự
  đoán.** Tỉ số thời gian 5,13 thấp hơn khoảng 5,3–6,3 đã nêu, dù vẫn trên ngưỡng 5.

### 6.18 Chốt kế hoạch held-out trên Kaggle: tắt risk potential trên RP-BIT* và trên cấu hình nền, trần 20 s (02/12/2026; đã chạy, kết quả ở 6.19)

Bản kế hoạch: `logs/a4_rpbit_a5_potential_20261202/registration.json`, cấu hình `configs/a4_rpbitstar_v1_a5_potential_kaggle.json`.
Mục đích: tiểu mục H của paper (thành phần lõi) mới có một held-out tách riêng tác dụng của risk potential, là bộ ngày
16/11 trên cấu hình nền, chạy 4 làn song song. Bộ này đo lại tác dụng đó **khi các cơ chế tăng tốc đang bật**, chạy 1 làn
như S1–S6. Kế hoạch được người dùng duyệt ngày 02/12. Sau phản biện độc lập, người dùng chọn thêm hai ràng buộc: d phải
đạt điều kiện trên cả J₃₀ và J₃₃; mọi tỉ số thời gian kèm số mẫu thật, và câu "đạt cùng chất lượng sớm hơn" cũng như mọi
kết cục N chỉ được viết khi bảng J ở cùng mốc thời gian không mâu thuẫn.

| Mục | Nội dung |
|---|---|
| Nhánh | `a5_rpbit_l33_w4000` (chính), `a5_rpbit_l33_w4000_noseed`, `a5_rpbit_l33_w4000_nopot` (**mới**: nhánh noseed tắt potential), `a4_rpbit_l33_m20`, `a4_rpbit_l33_m20_nopotential`, `a4_rpbit_l33_m20_norefine`, `sem_native` (chỉ mô tả) |
| Đầu vào | 5 họ × seed bản đồ 171001–171010 × planner seed 1716001–1716003 = 150 slot; chưa dùng ở đâu trước đó |
| Pha | `smoke_a5_pot` 49, `gate_a5_pot` 35 (seed 51001, 20 s), `heldout_a5_pot` 1 050 lượt |
| Thực thi | Kaggle, 1 làn trên CPU 0, mỗi lúc một lượt; validate trên 4 lõi; 34 nhóm CTest như các held-out A5 |
| Chấm | `tools/analyze_rp_bit.py` và `tools/analyze_rp_bit_a5_potential.py` |

**Tắt potential** nghĩa là `RpBitOptions.potential = false`: cận ĝ, ĥ, ĉ là khoảng cách thẳng 3D, bộ lấy mẫu là
`TerrainInformedSampler` có atlas ô an toàn, đúng như nhánh tắt potential của A4. Worker A5 nhận khóa tùy chọn
`potential` (thiếu khóa nghĩa là bật, output như cũ); lõi C++ không đổi. Nghiệm khởi tạo cần potential nên nhánh mới không có
nghiệm khởi tạo; `potential: false` cùng `seed: true` bị từ chối ở cả protocol lẫn worker.

Bốn so sánh, A (có) trừ B (không), ghép theo slot, bootstrap bản đồ → seed 20 000 lần (seed 61016), cận một phía 95%:

| Ký hiệu | Cặp | Câu hỏi |
|---|---|---|
| K_acc | `noseed` − `nopot` | tác dụng của potential khi C1–C3 đang bật |
| K_full | chính − `nopot` | phương pháp đầy đủ so với bản rút potential (mất cả nghiệm khởi tạo) |
| K_base | `a4_rpbit_l33_m20` − `_nopotential` | lặp lại kết cục H của bộ 16/11 (không lặp lại con số 2,9) |
| R_base | `a4_rpbit_l33_m20` − `_norefine` | RP-Refine trên cấu hình nền, chỉ hỏi "có hạ J không" |

- **H** (potential có ích): cận dưới ΔPSR ≥ −1 điểm %, cận trên d₃₀ và d₃₃ ≤ +0,1%, cận trên ΔT < 0.
- **N** (không cần potential): cận trên ΔPSR ≤ +1 điểm %, cận dưới d₃₀ và d₃₃ ≥ −0,1%, cận dưới ΔT > 0.
- **U**: còn lại. H xét trước N.
- R_base: RP-Refine hạ J khi cận trên d₃₀ và d₃₃ đều < 0.
- Câu được phép: K_acc và K_full đều H → "risk potential rút ngắn thời gian dừng của RP-BIT* mà không làm kém chất
  lượng", kèm tỉ số, số mẫu thật và số lượt chạm trần. Chỉ một H → chỉ nêu so sánh đó. Có N được phép nêu → xem lại đóng
  góp 1 với người dùng trước khi viết. K_base là H → tiểu mục H dùng bộ này cho cấu hình nền. Không hiệu chỉnh nhiều
  phép so; K_full gộp potential với nghiệm khởi tạo.

Validator kiểm hành vi chứ không chỉ nhãn (`potential_switch_inconsistent`):
- bật potential: phải có `potential_evaluations > 0`;
- tắt: `potential_evaluations`, `box_bound_calls` và `sampler_cell_draws` đều bằng 0;
- truy vấn không hợp lệ được miễn.
Kế hoạch ban đầu đòi thêm `box_bound_calls > 0` khi bật. Smoke cho thấy trên bản đồ phẳng chỉ cạnh thẳng start–goal được
thử, nên không có lần tính cận hộp nào. Điều kiện đó được bỏ trước khi có dữ liệu held-out.

Dev trên bản đồ đã thấy (không phải bằng chứng; 41001–41003 × 416001–416005, 525 lượt, validate nghiêm ngặt mọi nhánh):
- 525/525 thành công, 0 lỗi correctness, không lượt nào chạm trần.
- Sáu nhánh có sẵn cho đường cuối trùng từng byte với các lượt dev cũ ở 75/75 slot mỗi nhánh, nên cờ mới không đổi gì
  khi vắng.
- Time trung bình (s): RP-BIT* 0,427; không nghiệm khởi tạo 0,493; tắt potential 0,764; nền 1,404; nền tắt potential 4,317;
  nền tắt RP-Refine 2,911; SEM-RRT* 2,671.
- Mẫu thật trung bình gần nhau: 5 320 có và 5 589 không có potential (nhánh A5 không nghiệm khởi tạo). Vậy dừng sớm hơn
  không phải do bộ lấy mẫu loại nhiều mẫu làm cửa sổ trôi nhanh.
- Tool chấm trên dev: K_acc **H** (1,55 lần theo trung bình), K_full **H** (1,79), K_base **H** (3,07); RP-Refine hạ J₃₀
  0,31%. Bảng J ở cùng mốc thời gian khớp với nhánh có potential ở cả ba.

Chạy thử trên Windows (không phải bằng chứng):
- Smoke 48/49 (SEM-RRT* chạm trần 2 s trên `nodata_thin_obstacle` như mọi lần) và gate 35/35; 0 lỗi correctness; cả
  hai cổng đạt luật của controller. SEM Python và C++ trùng 10/10.
- Trên 5 map của cổng, ba so sánh về potential đều H. Trên 7 fixture smoke rất nhỏ (2 s), cả ba là U: ở đó dựng
  potential tốn hơn phần tiết kiệm được.
- CTest: `terrain_compare_scheduler` (test thời gian của bộ lập lịch so sánh, không liên quan thí nghiệm này) hỏng một
  lần, chạy riêng đạt 16/16.

Quét seed (`scan_seeds.py`, 509 523 file, 462 s): không tên file hay thư mục nào chứa seed. Ngoài file của chính thí
nghiệm, các số này chỉ xuất hiện như bộ đếm hoặc chữ số trong hash (`seed_hits_context.txt`).

Dự đoán ghi trước (sau dev, trước held-out):
- Tiêu chí 1 đạt; PSR 150/150 ở mọi nhánh RP-BIT* và nền.
- K_acc H, tỉ số khoảng 1,4–1,7; K_full H, khoảng 1,6–2,0; K_base H, khoảng 2,6–3,3; RP-Refine hạ J. Rủi ro chính của
  K_full là U, nếu vài slot held-out có nhánh có nghiệm khởi tạo kết thúc ở tuyến kém hơn (như `ridge_pass_151007` ở S5).
- Bảng J cùng mốc thời gian khớp, nên câu được phép là "dừng sớm hơn và đạt cùng chất lượng sớm hơn"; không dự kiến N.
- Time trên Kaggle khoảng 1,9–2 lần dev: RP-BIT* khoảng 0,8–0,9 s, tắt potential khoảng 1,4–1,6 s, nền tắt potential
  khoảng 8–9 s (vài lượt, tối đa khoảng 5/150, có thể chạm trần 20 s).
- Một phiên khoảng 4–5,5 giờ.

### 6.19 Kết quả held-out trên Kaggle: tắt risk potential trên RP-BIT* và trên cấu hình nền, trần 20 s (02/12/2026)

**Kết luận.** Tiêu chí 1 đạt. K_acc, K_full và K_base đều là **H**, nên claim là `potential_shortens_stop_time`, và cấu
hình nền lặp lại kết cục H của bộ 16/11. R_base: RP-Refine hạ J. Bảng J ở cùng mốc thời gian **không khớp** với nhánh có
potential ở cả ba so sánh, nên câu được phép là "risk potential làm RP-BIT* **dừng sớm hơn** mà không làm kém chất
lượng", **không** phải "đạt cùng chất lượng sớm hơn". Dự đoán ở 6.18 sai ở điểm này.

**Lượt chạy và kiểm chứng.**
- Kernel `notebook9eefa54a4d`, Intel Xeon @ 2.20GHz, một phiên khoảng 4,4 giờ (controller 18:47–23:10 UTC ngày 02/12).
  Thu thập mất 2,1 giờ, chia ba đoạn trong cùng phiên.
- Cổng trên Linux: 34/34 nhóm CTest, test bundle 47/47. `smoke_a5_pot` thành công 48/49; lượt hỏng là SEM-RRT* trên
  `nodata_thin_obstacle` (`missing_sem_support`, chạm trần 2 s) như mọi lần. `gate_a5_pot` 35/35. 0 lỗi correctness. SEM
  Python và C++ trùng 10/10.
- Held-out: đủ 1 050/1 050 verdict, 0 lỗi correctness, 1 045 lượt thành công. Năm lượt hỏng đều của SEM-RRT*
  (`missing_sem_support` trên `mixed_obstacles`). Mỗi lượt bắt đầu đúng một lần trên CPU 0 và thoát mã 0; không lúc nào
  hai lượt chạy cùng nhau. Ba nhánh A5 được validate nghiêm ngặt 150/150 mỗi nhánh.
- Biên bản chạy ghi lúc 19:28:38 UTC, trước lượt held-out đầu tiên (19:32:15). Bản kế hoạch (`2be6f2ea…`), cấu hình
  và cả 47 file nguồn trùng blob của commit `e4cc58e`. Commit này được tạo sau lượt chạy (04/12), từ các file trùng từng
  byte với gói đã giao. Binary Linux trùng ở mọi chỗ ghi.
- Báo cáo dựng lại trên máy bằng công cụ của chính commit `e4cc58e`, với đúng lệnh Kaggle đã ghi, trùng báo cáo Kaggle ở
  mọi giá trị; chỉ khác đường dẫn thư mục.
- Biên nhận: `logs/a4_rpbit_a5_potential_20261202/heldout_receipt.json` (34 kiểm tra, đều đạt). Verdict và báo cáo ở
  `results/a4_rpbit_a5_potential_kaggle_20261203/` và `reports/a4_rpbit_a5_potential_kaggle_20261203/heldout_a5_pot/`
  (gồm `TABLE2_STYLE.md`). Chúng chỉ có trên máy. Kho trial thô 2,36 GB nằm trong
  `C:\Users\Long\Downloads\notebook9eefa54a4d_output`.

**Bốn so sánh đã chốt** (A trừ B; cận một phía 95%, bootstrap bản đồ → seed 20 000 lần). PSR là 150/150 ở mọi nhánh
RP-BIT* và nền, nên ΔPSR = 0 ở cả bốn.

| So sánh | A / B | Time A / B (s) | B / A: TB; trung vị; TB nhân | A nhanh hơn | Mẫu thật A / B | d₃₀ | d₃₃ | Kết cục |
|---|---|---|---|---:|---|---|---|---|
| K_acc | không nghiệm khởi tạo / không nghiệm khởi tạo, tắt potential | 1,082 / 1,694 | 1,56; 1,65; 1,54 | 141/150 | 5 460 / 5 602 | −0,129% [−0,245%, −0,028%] | −0,121% [−0,231%, −0,026%] | **H** |
| K_full | RP-BIT* / không nghiệm khởi tạo, tắt potential | 0,871 / 1,694 | 1,94; 2,00; 1,92 | 144/150 | 4 850 / 5 602 | −0,127% [−0,241%, −0,028%] | −0,119% [−0,227%, −0,027%] | **H** |
| K_base | nền / nền tắt potential | 3,329 / 10,191 | 3,06; 3,13; 2,96 | 150/150 | 4 744 / 5 110 | −0,088% [−0,190%, −0,007%] | −0,084% [−0,179%, −0,008%] | **H** |
| R_base | nền / nền tắt RP-Refine | 3,329 / 6,844 | 2,06; 1,75; 1,90 | 144/150 | 4 744 / 9 660 | −0,286% [−0,392%, −0,217%] | −0,287% [−0,395%, −0,216%] | RP-Refine hạ J |

- ΔT [cận trên]: K_acc −0,611 s [−0,519], K_full −0,822 [−0,701], K_base −6,862 [−6,214], R_base −3,516 [−2,950].
- Một lượt của nhánh nền tắt potential chạm trần 20 s, nên tỉ số K_base là cận dưới. Không nhánh RP-BIT* hay nền nào
  khác chạm trần.
- Mẫu thật gần nhau ở K_acc (5 460 so với 5 602) và K_base (4 744 so với 5 110): dừng sớm hơn không phải do bộ lấy mẫu
  loại nhiều mẫu làm cửa sổ trôi nhanh. K_full gộp tác dụng của potential với tác dụng của nghiệm khởi tạo.
- Tương tác (chỉ mô tả): tỉ số TB nhân là 1,54 khi C1–C3 bật và 2,96 trên cấu hình nền.

**J ở cùng mốc thời gian** (chỉ mô tả; theo 6.18, bảng này giới hạn câu chữ). d₃₀(T) tính trên các slot mà cả hai phía
đã có đường an toàn lúc T; trong ngoặc là số slot có đường của A / B.

| T (s) | K_acc | K_full | K_base |
|---:|---|---|---|
| 0,25 | +17,35% (116 / 150) | −4,17% (112 / 150) | +3,51% (71 / 73) |
| 0,5 | −0,214% (150 / 150) | −0,415% (150 / 150) | −2,579% (150 / 150) |
| 1 | −0,075% | −0,190% | −0,415% |
| 2 | −0,131% | −0,129% | −0,295% |
| 5 | −0,129% | −0,127% | −0,154% |
| 20 | −0,129% | −0,127% | −0,088% |

- Ở 0,25 s, nhánh có potential mới có đường an toàn ở 112–116/150 slot, nhánh tắt potential đã có ở 150/150. Trung vị
  thời điểm có đường an toàn đầu tiên là 0,235 s so với 0,134 s (tính thêm từ `worker.json` sau khi chạy, chỉ mô tả).
  Lý do: dựng potential mất khoảng 0,12 s (bước dựng bài toán 0,118 s so với 0,0004 s) và nằm trong đồng hồ solve.
- Từ 0,5 s, cả hai phía đều có đường ở 150/150 slot, và J của nhánh có potential thấp hơn ở mọi mốc.
- Công cụ chấm ghi `stops_sooner_only` cho cả ba so sánh.

**PRI** (chỉ mô tả; luật H / N / U không chấm PRI). PRI gộp của nhánh có potential cao hơn: +1,13% [cận trên +2,42%] ở
K_acc, +1,05% [+2,20%] ở K_full, +0,74% [+1,86%] ở K_base. Gần như toàn bộ đến từ `ridge_pass`: ở đó đường ngắn hơn
1,4–2,3%, PRI cao hơn 1,9–2,9% và J₃₀ thấp hơn. Ở bốn họ còn lại, APL và PRI lệch không quá 0,12%. Không được viết rằng
potential làm đường an toàn hơn.

**SEM-RRT\*** (chỉ mô tả, không chấm): PSR 145/150 (năm lượt `missing_sem_support` trên `mixed_obstacles`), 3 lượt chạm
trần. Trên 145 cặp, SEM / RP-BIT* = 6,30 (tỉ số hai trung bình), 4,71 (trung vị), 4,99 (TB nhân); RP-BIT* nhanh hơn ở
141/145 cặp; d₃₀ −0,579%.

**So với dự đoán ghi trước ở 6.18.**
- **Đúng:** tiêu chí 1; PSR 150/150 ở mọi nhánh RP-BIT* và nền; K_acc H với 1,56 lần (dự đoán 1,4–1,7), K_full H với
  1,94 (1,6–2,0), K_base H với 3,06 (2,6–3,3); RP-Refine hạ J; không có N; RP-BIT* 0,871 s (0,8–0,9 s); phiên 4,4 giờ
  (4–5,5 giờ).
- **Sai:** dự đoán bảng J cùng mốc thời gian khớp với nhánh có potential, nên được viết "đạt cùng chất lượng sớm hơn".
  Thực tế không khớp ở 0,25 s, nên chỉ được viết "dừng sớm hơn".
- Time trên Kaggle của hai nhánh tắt potential cao hơn khoảng đã nêu: 1,694 s (dự đoán 1,4–1,6 s) và 10,19 s (8–9 s).
  Chỉ 1 lượt chạm trần (dự đoán tối đa khoảng 5).

**Hệ quả cho paper.** Tiểu mục H có bằng chứng held-out về potential khi các cơ chế tăng tốc đang bật, chạy 1 làn như
S1–S6. Câu được phép: "tắt risk potential thì RP-BIT* dừng muộn hơn 1,56–1,94 lần (tỉ số hai trung bình), chất lượng
không kém", kèm số mẫu thật, số lượt chạm trần và giới hạn ở 0,25 s. Cấu hình nền lặp lại kết cục H của bộ 16/11 (3,06
lần ở đây; luật chỉ hỏi kết cục, không hỏi con số).

## 7. Hạn chế đã biết

- **C3, C4 được thiết kế lại sau khi xem probe trên bản đồ dev.** Held-out (mục 6.11) là lần thử đầu tiên của chúng
  trên bản đồ chưa thấy, và nhánh chính đạt cả bốn tiêu chí. Held-out 10 s (mục 6.14) là lần thứ hai, cũng đạt.
  Ablation (mục 6.15) là lần thứ ba; ở đó C3 và C4 đều giảm Time mà không làm kém chất lượng. Held-out cạnh PUTN (mục
  6.17) là lần thứ tư và **không đạt**. Các số ở mục 6.1–6.9 vẫn chỉ từ bản đồ đã thấy.
- **Held-out cạnh PUTN không đạt 2a (mục 6.17).** APL gộp dài hơn SEM-RRT* 1,72% (cận trên +4,13%, ngưỡng +1%), chủ yếu
  do hai bản đồ `mixed_obstacles`, nơi đường của A5 dài hơn hẳn nhưng có PRI và J₃₀ thấp hơn. Không được viết rằng A5 luôn giữ APL không kém
  SEM-RRT*, hay rằng mọi held-out đều đạt.
- **Potential chỉ được chứng minh là làm dừng sớm hơn (mục 6.19).** Ba so sánh đều H, nhưng ở T = 0,25 s nhánh có
  potential có đường an toàn ở ít slot hơn (112–116/150 so với 150/150), vì dựng potential (khoảng 0,12 s) nằm trong đồng
  hồ solve. Không được viết rằng potential giúp đạt cùng chất lượng sớm hơn hay có đường đầu tiên sớm hơn. PRI gộp của
  nhánh có potential cao hơn khoảng 1% (cận trên 2,2–2,4%), chủ yếu ở `ridge_pass`.
- **Mục tiêu 7–10 lần không đạt.** Tỉ số gộp là 6,28 trên dev, 6,20 trên held-out 20 s, 5,33 trên held-out 10 s,
  5,54 ở ô 1111 của ablation (chỉ báo, không chấm), 5,13 trên held-out cạnh PUTN (mục 6.17) và 6,30 trên held-out tắt
  potential (chỉ mô tả, 145 cặp, mục 6.19). Có họ dưới 5: trên
  held-out cạnh PUTN là `mixed_obstacles` 3,40 và `traversable_hill` 4,17; trên dev là `traversable_hill` 3,91 và
  `narrow_passage` 4,58; trên held-out 20 s là `traversable_hill` 4,78 và `ridge_pass` 4,14; trên held-out 10 s là
  `traversable_hill` 4,24; trong ablation là `narrow_passage` 4,21 và `traversable_hill` 4,41.
- **Tỉ số 6,28 chỉ tính thời gian solve.** Tính cả phần trước đồng hồ solve, tỉ số là 5,26 sau mục 6.8 và 6.9; ở
  lượt dev đầu là 3,28. Phần trước solve vẫn gồm băm file để kiểm toàn vẹn ở cả hai pipeline. Trên held-out 20 s:
  6,20 chỉ tính solve, 4,95 tính cả phần trước solve; trên held-out 10 s: 5,33 và 4,39; trên held-out cạnh PUTN:
  5,13 và 4,29.
- **Tỉ số giữa hai trung bình chịu ảnh hưởng của các lượt SEM dài.** Trên held-out 20 s, tỉ số hai trung vị là 4,92 và
  trung bình nhân của tỉ số từng cặp là 5,00 (mục 6.11); trên held-out 10 s là 5,50 và 4,91 (mục 6.14); ở ô 1111 của
  ablation là 4,44 và 4,69 (mục 6.15); trên held-out cạnh PUTN là 4,28 và 4,19 (mục 6.17); trên held-out tắt potential là
  4,71 và 4,99 (mục 6.19).
- **A4 với M = 5 đã đạt 0,448 s** nhờ cửa sổ ngắn 1 000 mẫu; A5 chính chỉ nhanh hơn nó ở 48/75 cặp. Lợi ích của A5
  chính là đạt thời gian đó mà vẫn giữ cửa sổ kiểm chứng 4 000 mẫu, đối xứng với luật dừng của SEM.
- **C2 phụ thuộc địa hình.** Trên dev và trong ablation, kiểm tra nhanh kết luận đạt cho mọi cạnh cần kiểm độ dốc vì
  địa hình thoải so với trần 35°. Địa hình dốc hơn được lợi ít hơn; quyết định hợp lệ thì không đổi.
- **Nghiệm khởi tạo không phải là BIT\*.** Nó là A* trên lưới cộng `rpRefine`, được ghi nguồn riêng trong mọi bản ghi.
  Nhánh `…_noseed` cho thấy BIT* tự đạt cùng J cuối khi không có nó. Trên held-out 20 s, đường cuối chính là nghiệm
  khởi tạo ở 47/250 lượt, và BIT* cải thiện nghiệm khởi tạo trung bình 0,048%; trên held-out 10 s là 39/250 lượt và 0,066%;
  ở ô 1111 của ablation là 32/150 lượt.
- **Góc gấp:** 5 trên 75 đường, so với 1 của A4 chính và 229 của SEM.
- **Phần còn lại của Time:** `rpRefine` 31%, dựng potential 13%. Muốn nhanh hơn nữa với W = 4 000 cần cơ chế mới,
  nằm ngoài kế hoạch đã duyệt.
