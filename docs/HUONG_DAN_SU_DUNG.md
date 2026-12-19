# Hướng dẫn sử dụng nhanh

Tài liệu này dành cho người mới clone repo và muốn chạy thử RP-BIT* lần đầu. Các lệnh build đầy đủ, kết quả và
giới hạn của dự án nằm trong [README](../README.md); ở đây chỉ gom lại các bước theo thứ tự và giải thích đầu ra.

## 1. Quy trình tổng quát

1. Tạo môi trường Python và cài thư viện.
2. Tải và build dependency (OMPL 1.7.0, Eigen 3.4.0, Boost 1.82.0) vào thư mục `.deps/`.
3. Build mã C++ của dự án vào thư mục `build/`.
4. Chạy test.
5. Chạy pha `smoke` bằng `tools/run_rp_bit.py`.
6. Tạo báo cáo bằng `tools/analyze_rp_bit.py`.

Repo đã được build và chạy trên Linux x86_64 (Kaggle) và Windows (MinGW-w64). Trên macOS chưa có ai kiểm tra.

## 2. Build (Linux x86_64)

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install --require-hashes -r requirements-native-paper-v4.txt

python tools/fetch_dependencies.py
python tools/build_dependencies.py --jobs 4
```

`fetch_dependencies.py` kiểm SHA-256 của từng archive theo `configs/dependencies.lock.json` và dừng nếu không khớp.
Bước build dependency mất khoảng vài chục phút với 4 lõi. Sau đó chạy lệnh `cmake` trong mục "Build trên Linux x86_64"
của README, rồi:

```bash
cmake --build build --parallel 4
```

Sau bước này, thư mục `build/` có hai tệp cần cho các bước sau:

- `build/terrain_benchmark`: chương trình chạy planner (worker);
- `build/libterrain_compare_c.so`: thư viện mà Python gọi để kiểm tra đường đi (bridge).

Trên Windows hai tệp này là `build/terrain_benchmark.exe` và `build/libterrain_compare_c.dll`.

## 3. Chạy test

```bash
ctest --test-dir build -L rp_bit --output-on-failure -j 1
```

Nhãn `rp_bit` gồm các test của RP-BIT*. `-j 1` chạy mỗi lúc một test, như lệnh trong README.

## 4. Chạy thử pha smoke

Pha `smoke` gồm 7 bản đồ nhỏ (fixture) sinh từ seed, mỗi lượt chạy 2 s. Đây là pha nên chạy đầu tiên.

```bash
python -B tools/run_rp_bit.py run --phase smoke --output results/a4_smoke \
  --worker build/terrain_benchmark --bridge build/libterrain_compare_c.so --full-validation
```

Tùy chọn của lệnh `run`:

| Tùy chọn | Ý nghĩa |
|---|---|
| `--phase` | Tên pha trong tệp cấu hình, ví dụ `smoke`. |
| `--output` | Thư mục gốc chứa kết quả. Kết quả của pha nằm ở `<output>/<phase>/`. |
| `--worker`, `--bridge` | Đường dẫn tới hai tệp build ở mục 2. |
| `--config` | Tệp cấu hình khác. Mặc định là cấu hình của RP-BIT* trong `configs/`. |
| `--full-validation` | Kiểm tra nghiêm ngặt mọi snapshot của đường đi, không chỉ đường cuối. |
| `--resume` | Chạy tiếp các lượt chưa bắt đầu trong một thư mục kết quả đã có. |
| `--allow-heldout` | Bắt buộc với các pha có tên bắt đầu bằng `heldout`. |
| `--stop-dispatch-epoch` | Sau thời điểm này (giây epoch) không bắt đầu lượt mới; phần còn lại để chạy bằng `--resume`. |

Khi xong, lệnh in một dòng tóm tắt dạng
`smoke: planned=... validated=... success=... correctness_failures=... collection=...`.

- `planned`: số lượt theo kế hoạch.
- `validated`: số lượt đã được bộ kiểm tra độc lập chấm.
- `success`: số lượt có đường an toàn tới đích.
- `correctness_failures`: số lỗi đúng đắn. Giá trị này phải bằng 0.

Mã thoát: `0` là chạy đủ, `1` là thu thập chưa hoàn tất, `3` là dừng do `--stop-dispatch-epoch` (còn lượt chờ `--resume`).

## 5. Tạo báo cáo

```bash
python -B tools/analyze_rp_bit.py --input results/a4_smoke/smoke --output reports/a4_smoke
```

`--input` nhận một hoặc nhiều thư mục pha (thư mục có `manifest.json`). `--title` đặt tiêu đề báo cáo.

## 6. Đọc kết quả

Trong `results/a4_smoke/smoke/`:

| Tệp / thư mục | Nội dung |
|---|---|
| `manifest.json` | Cấu hình đã dùng, danh sách lượt và nhật ký từng phiên chạy. |
| `trials/<trial_id>/` | Dữ liệu thô của từng lượt. |
| `summary.json` hoặc `summary_full.json` | Tổng hợp sau kiểm tra; bản `_full` khi có `--full-validation`. |

Trong `reports/a4_smoke/`:

| Tệp | Nội dung |
|---|---|
| `REPORT.md` | Báo cáo dạng bảng để đọc. |
| `report.json` | Cùng số liệu, để xử lý tiếp bằng máy. |

Ý nghĩa các chỉ số PSR, APL, PRI, STI và Time có trong mục "Cách đọc số liệu" của README.

## 7. Kiểm tra lại một thư mục kết quả

Có thể chấm lại kết quả đã chạy mà không chạy lại planner:

```bash
python -B tools/run_rp_bit.py validate --phase smoke --output results/a4_smoke --full-validation
```

Thêm `--methods <tên>...` để chỉ chấm một số phương pháp.

## 8. Lưu ý

- Runner không ghi đè thư mục kết quả đã có, và không chạy lại lượt đã bắt đầu. Muốn chạy lại từ đầu thì đổi `--output`.
- Các pha `dev_*` cần bản đồ dev không có trong repo, nên không chạy được từ bản clone.
- Các pha `heldout_*` đã được chạy một lần theo kế hoạch chốt trước. Chạy lại vẫn được (với `--allow-heldout`)
  nhưng kết quả không còn là đánh giá trên bản đồ chưa thấy.
- Không sửa các tệp trong `logs/`: đó là bằng chứng của các thí nghiệm đã chạy.
