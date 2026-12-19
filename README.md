# RP-BIT* — tìm đường có xét rủi ro trên địa hình 2.5D

RP-BIT* (Risk-Potential BIT*) là planner tìm đường cho robot trên bản đồ địa hình 2.5D (z = H(x, y)), có xét rủi ro
địa hình. Lõi là `ompl::geometric::BITstar` thật của OMPL 1.7.0, không patch. RP-BIT* thêm hàm mục tiêu chiều dài +
rủi ro, cận dưới "biết rủi ro" (risk potential), lấy mẫu theo rủi ro, luật dừng khi hội tụ, bước tinh chỉnh đường
RP-Refine và bốn cơ chế tăng tốc. Baseline chính là SEM-RRT*, chạy bằng **bản tái dựng của dự án** (Python, kèm bản C++
trùng từng bit), không phải mã của tác giả SEM-RRT*.

## Đọc gì trước

1. [docs/A5_RP_BITSTAR.md](docs/A5_RP_BITSTAR.md): RP-BIT* bản cuối. Bốn cơ chế tăng tốc (mục 2), cách chạy (mục 5),
   kết quả S1–S4 và S7 (mục 6), hạn chế (mục 7).
2. [docs/A4_RP_BITSTAR.md](docs/A4_RP_BITSTAR.md): phần lõi mà bản cuối giữ nguyên. Hàm mục tiêu, risk potential, lấy
   mẫu, luật dừng, RP-Refine (mục 2); bộ đánh giá (held-out) đầu tiên S0 (mục 6.6).
3. [docs/RP_LATTICE_BASELINE.md](docs/RP_LATTICE_BASELINE.md) mục 8 (S5) và
   [docs/RP_OMPL_BASELINES.md](docs/RP_OMPL_BASELINES.md) mục 9 (S6).
4. Bản kế hoạch của từng bộ đánh giá: `logs/<thí nghiệm>/registration.json`.

`docs/EXPERIMENT_SPEC.md` và `docs/IMPLEMENTATION_PLAN.md` là đặc tả ban đầu của dự án (09/2026), có trước RP-BIT*.

Tài liệu dùng tên nội bộ. Bảng đối chiếu:

| Tên gọi | Tên trong mã và tài liệu |
|---|---|
| RP-BIT* (bản cuối) | A5, cấu hình `a5_rpbit_l33_w4000` |
| cấu hình nền (chưa có bốn cơ chế tăng tốc) | A4, cấu hình `a4_rpbit_l33_m20` |
| bốn cơ chế tăng tốc | C1 `batch_growth`, C2 `fast_validity`, C3 `lazy_refine`, C4 `seed` |
| RP-Refine | `rpRefine` |
| SEM-RRT* | `sem_native` |
| Grid + RP-Refine; Seed only | `lattice_safe_l33`; `lattice_c4_l33` |
| bộ đánh giá | held-out, pha `heldout_*` |
| S0–S7 | các bộ đánh giá trong bảng ở mục "Kết quả trên các bộ đánh giá" |

## RP-BIT* gồm những gì

- **Hàm mục tiêu** J_λ = L_H + λ·E/40: L_H là chiều dài trên mặt địa hình, E = ∫F_R ds_H là rủi ro tích lũy dọc
  đường, λ = 33 (chọn trên dev). Thước đo chung J₃₀ có cùng tỉ lệ đánh đổi chiều dài–rủi ro với SEM-RRT*, nhưng không
  phải hàm mục tiêu của SEM-RRT* (hàm đó còn tính góc rẽ).
- **Miền an toàn**, chung cho mọi planner: mọi ô mà đường tâm chạm phải có support và risk ≤ 40; cả cạnh được kiểm va
  chạm với footprint; độ dốc quét ≤ 35°.
- **Risk potential:** cận dưới của J, dựng bằng Dijkstra trên lưới góc ô 8-liên thông. Nó cho các cận ĝ, ĥ, ĉ của BIT*
  và định hướng việc lấy mẫu.
- **Lấy mẫu theo rủi ro**, **tích phân cạnh nhanh** và **RP-Refine** (tinh chỉnh đường theo J).
- **Luật dừng:** dừng khi J của đường đã công bố không giảm ít nhất 0,1% qua 4 000 mẫu, bằng cửa sổ 4 000 vòng lặp của
  SEM-RRT* tự dừng.
- **Bốn cơ chế tăng tốc:** đếm cửa sổ hội tụ theo mẫu với lô tăng dần; kiểm tra nhanh độ dốc để bỏ phép tính độ dốc quét
  ở các cạnh chắc chắn đạt (kết luận không đổi); tinh chỉnh có chọn lọc; nghiệm khởi tạo từ lưới cùng cận lấy mẫu theo J đã công bố.

## Kết quả trên các bộ đánh giá

Mỗi bộ đánh giá được chốt kế hoạch trước khi chạy: bản đồ mới sinh từ seed chưa dùng (5 họ địa hình × 10 bản đồ), luật chấm và
dự đoán ghi sẵn trong bản kế hoạch, chạy một lần trên Kaggle, mỗi lúc một lượt. S1–S7 có 8 900 lượt trên 350 bản đồ, 0 lỗi
correctness, và RP-BIT* có đường an toàn ở mọi lượt (1 450/1 450).

| Bộ | Câu hỏi | Lượt | Kết quả | Tài liệu |
|---|---|---:|---|---|
| S0 (16/11) | Cấu hình nền có đạt các tiêu chí đã chốt so với SEM-RRT* (7 425 vòng lặp) không | 1 500 | Đạt mọi tiêu chí. Tắt risk potential: chất lượng ngang nhưng chậm gấp 2,9 lần | A4, mục 6.6 |
| S1 (22/11) | RP-BIT* so với SEM-RRT* tự dừng, trần 20 s | 1 000 | Đạt cả 4 tiêu chí. SEM-RRT* / RP-BIT* = 6,20 (tỉ số hai trung bình), 4,92 (tỉ số hai trung vị) | A5, mục 6.11 |
| S2 (22/11) | Như S1, trần 10 s | 500 | Đạt cả 3 tiêu chí. 5,33 (trung bình), 5,50 (trung vị) | A5, mục 6.14 |
| S3 (22/11) | Mỗi cơ chế tăng tốc góp bao nhiêu (giai thừa 2⁴ của C1–C4) | 2 550 | Cả bốn giảm thời gian mà không làm kém chất lượng. Phần Shapley: 46%, 34%, 13%, 7% | A5, mục 6.15 |
| S4 (23/11) | RP-BIT* so với SEM-RRT* và PUTN, trần 20 s | 1 000 | **Không đạt**: đường dài hơn SEM-RRT* 1,72% (cận trên +4,13%, ngưỡng +1%), chủ yếu do hai bản đồ `mixed_obstacles`. Tốc độ 5,13 vẫn đạt | A5, mục 6.17 |
| S5 (28/11) | Có cần BIT* không, hay lưới + RP-Refine là đủ | 1 000 | Chưa kết luận: J₃₀ của RP-BIT* thấp hơn 0,068% [−0,129%, −0,031%], chưa vượt biên 0,1%; lưới + RP-Refine nhanh hơn 4,7 lần | Lưới, mục 8 |
| S6 (29–30/11) | So với BIT*, ABIT*, AIT*, Informed RRT* của OMPL trên cùng J (có và không có RP-Refine) và SEM-RRT* + RP-Refine | 1 800 | Cả 9 so sánh là W: RP-BIT* dừng sớm hơn, chất lượng không kém. Gần nhất là BIT* + RP-Refine (4,41 lần) | OMPL, mục 9 |
| S7 (02/12) | Risk potential còn có ích không khi bốn cơ chế đang bật | 1 050 | Cả 3 so sánh là H: tắt potential thì dừng muộn hơn 1,56–1,94 lần (cấu hình nền 3,06 lần), chất lượng không kém | A5, mục 6.19 |

Tóm lại: RP-BIT* dừng sớm hơn SEM-RRT* 5,1–6,3 lần theo tỉ số hai thời gian trung bình, 4,2–5,5 lần theo trung vị hay
trung bình nhân của từng cặp (S1–S4, S7). Ở S6, nó dừng sớm hơn mọi planner lấy mẫu được so, với chất lượng không kém.

**Cách đọc số liệu.**
- PSR: tỉ lệ lượt có đường an toàn. APL: chiều dài đường trên mặt địa hình (m). PRI: risk trung bình trên các ô mà đường
  tâm chạm. STI: số góc gấp > 30° trên mỗi mét. Time: thời gian solve tới khi planner tự dừng hoặc chạm trần. Mọi số do
  một bộ chấm độc lập tính lại từ bản đồ và point cloud gốc.
- Cận tin cậy: bootstrap phân cấp bản đồ → seed, 20 000 lần, một phía 95%.
- H, W, A/B/C là kết cục theo luật đã chốt của từng bộ; định nghĩa nằm trong tài liệu ở cột cuối.

**Giới hạn phải nói kèm.**
- Tỉ số thời gian là thời gian **dừng** theo luật dừng của từng planner, không phải thời gian đạt cùng chất lượng. Ở 1 s,
  RP-BIT* chỉ hơn SEM-RRT* + RP-Refine 0,013% và BIT* + RP-Refine 0,036% về J₃₀ (S6).
- RP-BIT* **không phải nhanh nhất**: lưới + RP-Refine nhanh hơn 4,7 lần (S5) và 5,1 lần (S6), với J₃₀ kém hơn
  0,07–0,12%.
- S4 không đạt tiêu chí chiều dài, nên không viết rằng RP-BIT* luôn đi đường không dài hơn SEM-RRT*.
- Về risk potential (S7) chỉ được viết "dừng sớm hơn": ở 0,25 s, nhánh có potential mới có đường ở 112–116/150 slot so
  với 150/150 khi tắt, vì dựng potential mất khoảng 0,12 s trong đồng hồ solve.
- Không viết "an toàn hơn": mọi planner được chấm trong cùng một miền an toàn.
- Số góc gấp của SEM-RRT* phụ thuộc luật dừng của nó: 2,59 mỗi đường khi tự dừng (S7), 0,97 khi chạy cố định 7 425
  vòng lặp (S0).

## Repo này có gì

- Mã C++17 (`include/`, `src/`, `apps/`), CMake (`CMakeLists.txt`, `cmake/`) và hai bản vá OMPL (`patches/`).
- Runner, validator độc lập và công cụ phân tích bằng Python (`tools/`), test (`tests/`), cấu hình (`configs/`).
- Lock của cấu hình nền và bản kế hoạch của các thí nghiệm (`logs/`). Các tệp này là bằng chứng, đừng sửa chúng.

Không có trong repo: dependency (tải bằng script bên dưới), bản đồ dev, kết quả thô và báo cáo đầy đủ của các
bộ đánh giá. Vì vậy các pha `dev_*` không chạy được từ bản clone. Pha `smoke` và các pha đánh giá tự sinh bản đồ từ seed.

Hai phần sau đã được bỏ khỏi nhánh `main` nhưng vẫn xem được ở commit cũ:

- Bộ điều khiển Kaggle đã chạy các bộ đánh giá S0–S7 (`kaggle_a4_rpbit/`, được nhắc tới trong `docs/`): commit `17bb515`.
- Công cụ, cấu hình và test của các thực nghiệm trước RP-BIT* (A3, G5, Cloud, native-paper): commit `32df201`.

Một số mô-đun mang tên cũ như `corridor_*`, `pri_*`, `sem_exposure_*`, `terrain_compare_*` vẫn còn vì mã của
RP-BIT* dùng lại chúng.

## Build trên Linux x86_64

Đây là cách build đã chạy trên Kaggle (Linux x86_64). Cần `g++`, `gcc`, `cmake`, `ninja`, `bash` và Python 3.12
(Kaggle dùng 3.12.7).

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r requirements-native-paper-v4.txt   # numpy, scipy, matplotlib, PyYAML, psutil

python tools/fetch_dependencies.py              # tải OMPL 1.7.0, Eigen 3.4.0, Boost 1.82.0 vào .deps/, kiểm SHA-256
python tools/build_dependencies.py --jobs 4     # build Boost, Eigen, OMPL (+ 2 bản vá) vào .deps/install

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$(command -v g++)" -DPython3_EXECUTABLE="$(command -v python)" \
  -DCMAKE_PREFIX_PATH="$PWD/.deps/install" \
  -DBOOST_ROOT="$PWD/.deps/boost_1_82_0" -DBOOST_LIBRARYDIR="$PWD/.deps/boost_1_82_0/stage/lib" \
  -DBoost_NO_SYSTEM_PATHS=ON -DBoost_NO_BOOST_CMAKE=ON -DBoost_USE_STATIC_LIBS=ON \
  -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
cmake --build build --parallel 4
```

`fetch_dependencies.py` dừng lại nếu archive tải về không khớp SHA-256 ghim trong `configs/dependencies.lock.json`.
Build Boost và OMPL mất khá lâu (cỡ vài chục phút với 4 lõi).

## Build trên Windows

Đã dùng MinGW-w64 g++ và Ninja đặt tại `C:/mingw64/bin`. Một số test trong `cmake/` ghi cứng đường dẫn này.
Hãy clone vào một đường dẫn ngắn, ví dụ `C:\src\bit25d`. Một số test tạo thư mục tạm khá sâu, và nếu clone nằm
sâu (ví dụ dưới `AppData\Local\Temp\...`) thì đường dẫn vượt giới hạn 260 ký tự của Windows làm test thất bại.
Cần Python 3.12 với `numpy==1.26.4 scipy==1.11.4 matplotlib==3.10.7 PyYAML==6.0.2 psutil==5.9.8`. Tệp lock
`requirements-*.txt` chỉ có hash cho wheel Linux.

```powershell
python tools/fetch_dependencies.py
python tools/build_dependencies.py --jobs 4
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_COMPILER=C:/mingw64/bin/g++.exe' `
  '-DCMAKE_MAKE_PROGRAM=C:/mingw64/bin/ninja.exe' "-DCMAKE_PREFIX_PATH=$PWD/.deps/install" `
  "-DBOOST_ROOT=$PWD/.deps/boost_1_82_0" "-DBOOST_LIBRARYDIR=$PWD/.deps/boost_1_82_0/stage/lib" `
  -DBoost_NO_SYSTEM_PATHS=ON -DBoost_NO_BOOST_CMAKE=ON -DBoost_USE_STATIC_LIBS=ON `
  "-DPython3_EXECUTABLE=$((Get-Command python).Source)"
cmake --build build --parallel 4
```

## Kiểm thử

```bash
ctest --test-dir build -L rp_bit --output-on-failure -j 1
ctest --test-dir build -L "sem_exposure|pri_segment|pri_pathsearch|safe_length" --output-on-failure -j 1
```

## Chạy thử (smoke)

Pha smoke gồm 7 fixture, mỗi lượt 2 s. Lệnh dưới đây validate nghiêm ngặt mọi snapshot, rồi tạo báo cáo:

```bash
python -B tools/run_rp_bit.py run --phase smoke --output results/a4_smoke \
  --worker build/terrain_benchmark --bridge build/libterrain_compare_c.so --full-validation
python -B tools/analyze_rp_bit.py --input results/a4_smoke/smoke --output reports/a4_smoke
```

Trên Windows dùng `build/terrain_benchmark.exe` và `build/libterrain_compare_c.dll`.

Runner chạy mỗi lượt trong một tiến trình riêng và không ghi đè thư mục output đã có. Lượt đã bắt đầu thì không
bao giờ chạy lại. Pha có tên bắt đầu bằng `heldout` chỉ chạy khi có `--allow-heldout`. Các bộ đánh giá đã chốt kế hoạch
trong `configs/` đều đã chạy xong, nên nếu chạy lại thì không còn là đánh giá trên bản đồ chưa thấy.

## License

MIT, xem [LICENSE](LICENSE). Các phần sau lấy từ dự án khác nên theo license riêng:

- Các bản vá `patches/*.patch` sửa OMPL nên vẫn theo license BSD của OMPL
  ([patches/OMPL-LICENSE.txt](patches/OMPL-LICENSE.txt)).
- `src/PutnStatic.cpp` và `include/terrain25d/PutnStatic.hpp` được chuyển từ [PUTN](https://github.com/jianzhuozhuthu/putn)
  nên theo GPL-3.0 ([patches/PUTN-LICENSE.txt](patches/PUTN-LICENSE.txt)). Thư viện `terrain_compare_c` liên kết hai tệp
  này, nên bản build của thư viện đó khi phân phối cũng phải theo GPL-3.0.
