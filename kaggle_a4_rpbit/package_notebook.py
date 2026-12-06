"""Build the self-contained Kaggle delivery of the A4 held-out run; this module never executes planners."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from corridor_v4_execution import digest, file_hash, read
import rp_bit_protocol as protocol

DELIVERY = 'a4_rpbit_heldout_kaggle_r1'
PAYLOAD = 'a4_rpbit_heldout_source'
NOTEBOOK = 'a4_rpbit_heldout_kaggle.ipynb'
LOCK = ROOT / 'logs/a4_rpbit_20261116/lock_manifest.json'
# Tooling changed after the lock (listed in the deviation record); every other locked source must be unchanged.
CHANGED_AFTER_LOCK = ('tools/rp_bit_protocol.py', 'tools/run_rp_bit.py', 'tools/analyze_rp_bit.py',
                      'tests/test_rp_bit_tooling.py')
WINDOWS_BINARIES = ('build-a4-rpbit/terrain_benchmark.exe', 'build-a4-rpbit/libterrain_compare_c.dll')
UV_WHEEL_SHA256 = '8cf6bc2482d1293cc630f66b862b494c09acda9b7faff7307ef52667a2b3ad49'
FAIRTIME_REGISTRATION = 'logs/a4_rpbit_fairtime_20261117/registration.json'
SELFSTOP_REGISTRATION = 'logs/a4_rpbit_selfstop_20261117/registration.json'
PUTN_REGISTRATION = 'logs/a4_rpbit_putn_20261119/registration.json'
A5_REGISTRATION = 'logs/a4_rpbit_a5_heldout_20261122/registration.json'
A5_10S_REGISTRATION = 'logs/a4_rpbit_a5_10s_20261122/registration.json'
A5_ABLATION_REGISTRATION = 'logs/a4_rpbit_a5_ablation_20261122/registration.json'
A5_PUTN_REGISTRATION = 'logs/a4_rpbit_a5_putn_20261123/registration.json'
LATTICE_REGISTRATION = 'logs/a4_rpbit_lattice_20261128/registration.json'
OMPL_REGISTRATION = 'logs/a4_rpbit_ompl_20261129/registration.json'
A5_POTENTIAL_REGISTRATION = 'logs/a4_rpbit_a5_potential_20261202/registration.json'


def code_cell(source):
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                source=source.splitlines(keepends=True))


SETUP = r'''import os
import shutil
import signal
import subprocess
import sys
import time

STARTED_EPOCH = time.time()
SESSION_SECONDS = 9 * 3600  # Controller ceiling, not a Kaggle quota guarantee; checkpoints are exported before it.
ALLOW_HELDOUT = True  # Held-out (map seeds HELDOUT_SEEDS) starts only after every gate has passed.
PREVIOUS_OUTPUT = None  # Resume: '/kaggle/input/<...>/a4_rpbit' holding campaign.tar.gz + linux_runtime.tar.
INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working/a4_rpbit')
SCRATCH = Path('/kaggle/temp/a4_rpbit')
REPO = SCRATCH / 'repo'
CAMPAIGN = SCRATCH / 'campaign'
RUNTIME_ROOTS = ['.venv-a4-rpbit', '.managed-python', '.deps/install/lib', 'build-a4-rpbit']
SCRATCH.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
if not sys.platform.startswith('linux') or not INPUT.is_dir():
    raise RuntimeError('Run this notebook only on Kaggle: CPU, Accelerator None, Internet on.')
if sys.version_info < (3, 11) or not hasattr(tarfile, 'data_filter'):
    raise RuntimeError('The notebook bootstrap needs Python 3.11+ with safe tar extraction.')

if not REPO.exists():
    matches = list(INPUT.rglob(PAYLOAD_NAME))
    if len(matches) != 1:
        raise ValueError('Attach exactly one input file named ' + PAYLOAD_NAME)
    decoded = SCRATCH / ('source.' + str(time.time_ns()) + '.zip')
    decode_base64(matches[0], decoded, PAYLOAD_SHA256)
    with zipfile.ZipFile(decoded) as archive:
        required = sum(item.file_size for item in archive.infolist()) + 20 * 1024**3
    if shutil.disk_usage(SCRATCH).free < required:
        raise RuntimeError('Insufficient free space to extract, build and run the campaign.')
    safe_extract_zip(decoded, REPO, PAYLOAD_SHA256)
    (REPO / '.transport_sha256').write_text(PAYLOAD_SHA256 + '\n')
    decoded.unlink()
elif (REPO / '.transport_sha256').read_text().strip() != PAYLOAD_SHA256:
    raise ValueError('The existing repository belongs to another delivery; use a fresh session.')
verify_catalog(REPO, REPO / '_bundle_catalog.json')

previous = None
if PREVIOUS_OUTPUT is not None:
    previous = Path(PREVIOUS_OUTPUT).resolve()
    if not previous.is_relative_to(INPUT.resolve()):
        raise ValueError('PREVIOUS_OUTPUT must be an attached input folder.')
    if not CAMPAIGN.exists():
        expected = (previous / 'campaign.sha256').read_text().split()[0]
        safe_extract_tar(previous / 'campaign.tar.gz', SCRATCH, expected, allowed_prefixes=['campaign'])

# Never rebuild a frozen campaign: restore its exact binaries, interpreter and libraries.
runtime_receipt = CAMPAIGN / 'linux_runtime_sha256.json'
if (CAMPAIGN / 'setup/immutable_runtime.json').exists():
    if not runtime_receipt.exists():
        raise ValueError('The frozen campaign has no retained-runtime receipt; refusing a rebuild.')
    binding = json.loads(runtime_receipt.read_text())
    if binding['roots'] != RUNTIME_ROOTS:
        raise ValueError('Unregistered retained runtime roots.')
    retained = WORK / 'linux_runtime.tar'
    if not retained.exists():
        if previous is None or sha256(previous / 'linux_runtime.tar') != binding['sha256']:
            raise ValueError('Attach the exact prior linux_runtime.tar next to campaign.tar.gz.')
        shutil.copy2(previous / 'linux_runtime.tar', retained)
    if sha256(retained) != binding['sha256']:
        raise ValueError('The retained Linux runtime changed.')
    binaries = [REPO / 'build-a4-rpbit/terrain_benchmark', REPO / 'build-a4-rpbit/libterrain_compare_c.so',
                REPO / '.venv-a4-rpbit/bin/python']
    if not all(path.is_file() for path in binaries):
        if any((REPO / root).exists() for root in RUNTIME_ROOTS):
            raise ValueError('Partial runtime restore detected; use a fresh Kaggle session.')
        safe_extract_tar(retained, REPO, binding['sha256'], allow_runtime_links=True, allowed_prefixes=RUNTIME_ROOTS,
                         original_runtime_root=binding['original_runtime_root'])

print('Verified source' + (' and checkpoint' if previous else '') +
      '. Linux build -> CTest -> gates -> held-out (only after every gate) -> strict validation -> report.')
'''

RUN = r'''env = os.environ.copy()
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'OMP_THREAD_LIMIT'):
    env[key] = '1'
env.update(PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='', OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE')
argv = [sys.executable, '-B', '-m', 'CONTROLLER_MODULE',
        '--started-epoch', repr(STARTED_EPOCH), '--session-seconds', str(SESSION_SECONDS)]
if ALLOW_HELDOUT:
    argv.append('--allow-heldout')
process = subprocess.Popen(argv, cwd=REPO, env=env, start_new_session=True)
try:
    code = process.wait()
except BaseException:
    # Give the supervised controller time to stop its children and export a checkpoint.
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=900)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        (WORK / 'NOTEBOOK_INTERRUPTED.txt').write_text(
            'Controller forced down; keep the last exported checkpoint. Do not archive scratch by hand.\n')
    raise
finally:
    # The controller owns every export; this cell never archives a campaign that may still be written.
    print('Preserved output:', WORK)
    if (WORK / 'bootstrap_status.json').is_file():
        print((WORK / 'bootstrap_status.json').read_text())
    report = WORK / 'reports/HELDOUT_PHASE/REPORT.md'
    if report.is_file():
        print(report.read_text())
if code != 0:
    raise RuntimeError('Stopped before DONE: keep all output and read bootstrap_status.json.')
'''

INTRO = '''# A4 / RP-BIT* — held-out trên Kaggle (4 vCPU)

Notebook build lại A4 trên Linux, chạy các cổng kiểm tra trên đầu vào **không** thuộc held-out, rồi mới chạy
held-out đã chốt kế hoạch: 5 họ × seed bản đồ 61001–61010 × planner seed 616001–616005 × 6 phương pháp
= **1 500 lượt**, 4 làn × 1 thread, không dùng GPU.

Khác bản khóa ngày 16/11/2026, ghi vào `heldout_deviation_record.json` trước lượt held-out đầu tiên: build
Linux; 4 làn thay vì 1; SEM-RRT* chạy cố định **7 425 vòng lặp** (trung bình dev, trần 180 s) thay vì 20 s;
tên pha `heldout_kaggle`. λ = 33, M = 20, các phương pháp, seed và tiêu chí giữ nguyên.

Thứ tự: build OMPL 1.7.0 và dự án → 30 nhóm CTest → `smoke_final` → `rehearsal` → `kaggle_gate`
(seed 51001) → held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint → validate nghiêm ngặt cấu hình
chính → báo cáo. Một cổng không đạt thì notebook dừng trước held-out.

1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả trong `/kaggle/working/a4_rpbit/`: `bootstrap_status.json`, `reports/heldout_kaggle/REPORT.md`,
   `results_light.tar.gz` (nhỏ, đủ để phân tích), `campaign.tar.gz` và `linux_runtime.tar` (lớn, để kiểm
   toán và tiếp tục).

Nếu trạng thái là `PAUSED_TIME`: mở phiên mới, thêm toàn bộ Output phiên trước làm Input và đặt
`PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục chứa `campaign.tar.gz` và `linux_runtime.tar`. Lượt đã bắt
đầu không bao giờ chạy lại. SEM-RRT* là bản tái dựng của dự án, không phải mã của tác giả.
'''


FAIRTIME_INTRO = '''# A4 / RP-BIT* so với SEM-RRT* bản C++ — cùng 20 s trên Kaggle

Notebook build lại A4 và bản C++ của SEM-RRT* trên Linux, chạy các cổng kiểm tra trên đầu vào **không** thuộc
held-out, rồi mới chạy thí nghiệm theo bản kế hoạch trong `logs/a4_rpbit_fairtime_20261117/registration.json`:
5 họ × seed bản đồ 71001–71010 × planner seed 716001–716005 × 2 phương pháp = **500 lượt**.

- SEM-RRT* chạy bằng bản C++ (trùng từng bit với bản tái dựng Python), ngân sách 20 s đồng hồ thật.
- A4 là cấu hình chính đã khóa (λ = 33, M = 20), trần 20 s, tự dừng khi hội tụ.
- Chạy 1 làn trên CPU 0, mỗi lúc một lượt: một tiến trình, 1 thread. Hai phương pháp không bao giờ chạy cùng lúc.

Thứ tự:
1. Build, rồi chạy 31 nhóm CTest.
2. Chạy hai cổng `smoke_fairtime` và `gate_fairtime` (seed 51001).
3. Kiểm tra SEM Python và C++ trùng từng bit trên 5 map của cổng (7 425 vòng, 2 seed).
4. Chạy held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint.
5. Validate nghiêm ngặt A4, rồi viết báo cáo.

Nếu một cổng không đạt, notebook dừng trước held-out.

Cách chạy:
1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả nằm trong `/kaggle/working/a4_rpbit/`:
   - `bootstrap_status.json` và `reports/heldout_fairtime/REPORT.md`;
   - `results_light.tar.gz`: nhỏ, đủ để phân tích;
   - `campaign.tar.gz` và `linux_runtime.tar`: lớn, để kiểm toán và chạy tiếp.

Nếu trạng thái là `PAUSED_TIME`: mở phiên mới, thêm toàn bộ Output của phiên trước làm Input, rồi đặt
`PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục chứa `campaign.tar.gz` và `linux_runtime.tar`. Lượt đã bắt
đầu không bao giờ chạy lại. SEM-RRT* là bản tái dựng của dự án, không phải mã của tác giả.
'''

SELFSTOP_INTRO = '''# A4 / RP-BIT* so với SEM-RRT* bản C++ — cả hai tự dừng khi hội tụ, trên Kaggle

Notebook build lại A4 và bản C++ của SEM-RRT* trên Linux, chạy các cổng kiểm tra trên đầu vào **không** thuộc
held-out, rồi mới chạy thí nghiệm theo bản kế hoạch trong `logs/a4_rpbit_selfstop_20261117/registration.json`:
5 họ × seed bản đồ 81001–81010 × planner seed 816001–816005 × 2 phương pháp = **500 lượt**.

- SEM-RRT* chạy bằng bản C++ (trùng từng bit với bản tái dựng Python) và **tự dừng theo đúng luật của A4**: dừng khi
  chi phí native đã công bố không giảm ít nhất 0,1% (tương đối) qua 4 000 vòng lặp liên tiếp; trần 20 s.
- A4 là cấu hình chính đã khóa (λ = 33, M = 20): dừng khi J không giảm ít nhất 0,1% qua 20 batch; trần 20 s.
- Chạy 1 làn trên CPU 0, mỗi lúc một lượt: một tiến trình, 1 thread. Hai phương pháp không bao giờ chạy cùng lúc.

Thứ tự:
1. Build, rồi chạy 31 nhóm CTest (gồm kiểm tra lượt SEM có luật dừng trùng bit với lượt không dừng bị cắt cùng chỗ).
2. Chạy hai cổng `smoke_selfstop` và `gate_selfstop` (seed 51001).
3. Kiểm tra SEM Python và C++ trùng từng bit trên 5 map của cổng (7 425 vòng, 2 seed).
4. Chạy held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint.
5. Validate nghiêm ngặt A4, rồi viết báo cáo.

Nếu một cổng không đạt, notebook dừng trước held-out.

Cách chạy:
1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả nằm trong `/kaggle/working/a4_rpbit/`:
   - `bootstrap_status.json` và `reports/heldout_selfstop/REPORT.md`;
   - `results_light.tar.gz`: nhỏ, đủ để phân tích;
   - `campaign.tar.gz` và `linux_runtime.tar`: lớn, để kiểm toán và chạy tiếp.

Nếu trạng thái là `PAUSED_TIME`: mở phiên mới, thêm toàn bộ Output của phiên trước làm Input, rồi đặt
`PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục chứa `campaign.tar.gz` và `linux_runtime.tar`. Lượt đã bắt
đầu không bao giờ chạy lại. SEM-RRT* là bản tái dựng của dự án, không phải mã của tác giả.
'''

PUTN_INTRO = '''# A4 / RP-BIT* so với SEM-RRT* bản C++ và PUTN — trần 10 s, trên Kaggle

Notebook build lại A4, bản C++ của SEM-RRT* và bản port tĩnh của PUTN trên Linux, chạy các cổng kiểm tra trên đầu vào
**không** thuộc held-out, rồi mới chạy thí nghiệm theo bản kế hoạch trong `logs/a4_rpbit_putn_20261119/registration.json`:
5 họ × seed bản đồ 101001–101010 × planner seed 1016001–1016005 × 4 phương pháp = **1 000 lượt**.

- A4 là cấu hình chính đã khóa (λ = 33, M = 20), tự dừng khi hội tụ.
- SEM-RRT* chạy bằng bản C++ và tự dừng theo luật của A4 (chi phí không giảm ít nhất 0,1% qua 4 000 vòng lặp).
- PUTN có hai nhánh, cùng luật dừng đó: `putn_slope35` (trần dốc của τ = 35°) và `putn_source` (tham số gốc).
- Mọi phương pháp có trần **10 s**.
- Thu thập chạy 1 làn trên CPU 0, mỗi lúc một lượt: một tiến trình, 1 thread. Các phương pháp không bao giờ chạy cùng
  lúc. Validate (không đo giờ) chạy sau khi thu thập xong, trên 4 lõi.

Thứ tự:
1. Build, rồi chạy 34 nhóm CTest (31 nhóm như trước, thêm `putn_paper`, `putn_static`, `terrain_capi`).
2. Chạy hai cổng `smoke_putn` và `gate_putn` (seed 51001).
3. Kiểm tra SEM Python và C++ trùng từng bit trên 5 map của cổng (7 425 vòng, 2 seed).
4. Chạy held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint.
5. Validate nghiêm ngặt A4, rồi viết báo cáo.

Nếu một cổng không đạt, notebook dừng trước held-out.

Cách chạy:
1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả nằm trong `/kaggle/working/a4_rpbit/`:
   - `bootstrap_status.json` và `reports/heldout_putn/REPORT.md`;
   - `results_light.tar.gz`: nhỏ, đủ để phân tích;
   - `campaign.tar.gz` và `linux_runtime.tar`: lớn, để kiểm toán và chạy tiếp.

Nếu trạng thái là `PAUSED_TIME`: mở phiên mới, thêm toàn bộ Output của phiên trước làm Input, rồi đặt
`PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục chứa `campaign.tar.gz` và `linux_runtime.tar`. Lượt đã bắt
đầu không bao giờ chạy lại. SEM-RRT* và PUTN là bản tái dựng của dự án, không phải mã của tác giả.
'''

A5_INTRO = '''# A5 / RP-BIT* nhanh so với SEM-RRT* bản C++ và A4 — trần 20 s, trên Kaggle

Notebook build lại A4, A5 và bản C++ của SEM-RRT* trên Linux, chạy các cổng kiểm tra trên đầu vào **không** thuộc
held-out, rồi mới chạy thí nghiệm theo bản kế hoạch trong `logs/a4_rpbit_a5_heldout_20261122/registration.json`:
5 họ × seed bản đồ 111001–111010 × planner seed 1116001–1116005 × 4 phương pháp = **1 000 lượt**.

- A5 chính: A4 thêm C1 (cửa sổ 4 000 mẫu, batch lớn dần), C2 (kiểm tra nhanh độ dốc),
  C3 (tinh chỉnh có chọn lọc) và C4 (nghiệm khởi tạo). Nhánh phụ chỉ có C1 + C2.
- A4 là cấu hình chính đã khóa (λ = 33, M = 20); SEM-RRT* chạy bằng bản C++. Cả bốn tự dừng theo cùng luật
  (chi phí không giảm ít nhất 0,1% qua 4 000 vòng lặp / mẫu), trần **20 s**.
- Thu thập chạy 1 làn trên CPU 0, mỗi lúc một lượt: một tiến trình, 1 thread. Các phương pháp không bao giờ chạy cùng
  lúc. Validate (không đo giờ) chạy sau khi thu thập xong, trên 4 lõi.

Thứ tự:
1. Kiểm tra cấu hình và mã nguồn khớp hash trong bản kế hoạch; build, rồi chạy 34 nhóm CTest (31 nhóm như trước,
   thêm `rp_bit_a5_core`, `rp_bit_a5_worker`, `terrain_unit`).
2. Chạy hai cổng `smoke_a5_kaggle` và `gate_a5_kaggle` (seed 51001).
3. Kiểm tra SEM Python và C++ trùng từng bit trên 5 map của cổng (7 425 vòng, 2 seed).
4. Chạy held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint.
5. Validate nghiêm ngặt A5, viết báo cáo và phán quyết A5 theo bốn tiêu chí đã chốt.

Nếu một cổng không đạt, notebook dừng trước held-out.

Cách chạy:
1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả nằm trong `/kaggle/working/a4_rpbit/`:
   - `bootstrap_status.json`, `reports/heldout_a5_kaggle/REPORT.md` và `reports/heldout_a5_kaggle/A5_VERDICT.md`;
   - `results_light.tar.gz`: nhỏ, đủ để phân tích;
   - `campaign.tar.gz` và `linux_runtime.tar`: lớn, để kiểm toán và chạy tiếp.

Nếu trạng thái là `PAUSED_TIME`: mở phiên mới, thêm toàn bộ Output của phiên trước làm Input, rồi đặt
`PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục chứa `campaign.tar.gz` và `linux_runtime.tar`. Lượt đã bắt
đầu không bao giờ chạy lại. SEM-RRT* là bản tái dựng của dự án, không phải mã của tác giả.
'''

A5_10S_INTRO = '''# A5 / RP-BIT* nhanh so với SEM-RRT* bản C++ — trần 10 s, trên Kaggle

Notebook build lại A5 và bản C++ của SEM-RRT* trên Linux, chạy các cổng kiểm tra trên đầu vào **không** thuộc
held-out, rồi mới chạy thí nghiệm theo bản kế hoạch trong `logs/a4_rpbit_a5_10s_20261122/registration.json`:
5 họ × seed bản đồ 121001–121010 × planner seed 1216001–1216005 × 2 phương pháp = **500 lượt**.

- Chỉ hai phương pháp: A5 đầy đủ (C1 cửa sổ 4 000 mẫu với batch lớn dần, C2 kiểm tra nhanh độ dốc,
  C3 tinh chỉnh có chọn lọc, C4 nghiệm khởi tạo) và SEM-RRT* chạy bằng bản C++. Cả hai tự dừng theo cùng luật
  (chi phí không giảm ít nhất 0,1% qua 4 000 vòng lặp / mẫu), trần **10 s**.
- Thu thập chạy 1 làn trên CPU 0, mỗi lúc một lượt: một tiến trình, 1 thread. Hai phương pháp không bao giờ chạy cùng
  lúc. Validate (không đo giờ) chạy sau khi thu thập xong, trên 4 lõi.

Thứ tự:
1. Kiểm tra cấu hình và mã nguồn khớp hash trong bản kế hoạch; build, rồi chạy 34 nhóm CTest (31 nhóm như trước,
   thêm `rp_bit_a5_core`, `rp_bit_a5_worker`, `terrain_unit`).
2. Chạy hai cổng `smoke_a5_10s` và `gate_a5_10s` (seed 51001).
3. Kiểm tra SEM Python và C++ trùng từng bit trên 5 map của cổng (7 425 vòng, 2 seed).
4. Chạy held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint.
5. Validate nghiêm ngặt A5, viết báo cáo và phán quyết A5 theo ba tiêu chí đã chốt (1, 2a, 3; không có A4 nên
   không chấm 2b).

Nếu một cổng không đạt, notebook dừng trước held-out.

Cách chạy:
1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả nằm trong `/kaggle/working/a4_rpbit/`:
   - `bootstrap_status.json`, `reports/heldout_a5_10s/REPORT.md` và `reports/heldout_a5_10s/A5_VERDICT.md`;
   - `results_light.tar.gz`: nhỏ, đủ để phân tích;
   - `campaign.tar.gz` và `linux_runtime.tar`: lớn, để kiểm toán và chạy tiếp.

Nếu trạng thái là `PAUSED_TIME`: mở phiên mới, thêm toàn bộ Output của phiên trước làm Input, rồi đặt
`PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục chứa `campaign.tar.gz` và `linux_runtime.tar`. Lượt đã bắt
đầu không bao giờ chạy lại. SEM-RRT* là bản tái dựng của dự án, không phải mã của tác giả.
'''

A5_ABLATION_INTRO = '''# Ablation A5 / RP-BIT*: giai thừa 2⁴ của bốn cơ chế, cạnh SEM-RRT* bản C++ — trần 20 s, trên Kaggle

Notebook build lại A4, A5 và bản C++ của SEM-RRT* trên Linux, chạy các cổng kiểm tra trên đầu vào **không** thuộc
held-out, rồi mới chạy thí nghiệm theo bản kế hoạch trong `logs/a4_rpbit_a5_ablation_20261122/registration.json`:
5 họ × seed bản đồ 131001–131010 × planner seed 1316001–1316003 × 17 phương pháp = **2 550 lượt**.

- 16 ô bật/tắt bốn cơ chế: C1 (cửa sổ 4 000 mẫu với batch lớn dần; tắt = batch 200 mẫu như A4), C2 (kiểm tra
  nhanh độ dốc), C3 (tinh chỉnh có chọn lọc), C4 (nghiệm khởi tạo). Ô 0000 là A4, ô 1111 là A5 chính.
- SEM-RRT* chạy bằng bản C++ làm mốc tham chiếu. Mọi phương pháp tự dừng theo cùng luật (chi phí không giảm ít nhất
  0,1% qua 4 000 vòng lặp / mẫu), trần **20 s**.
- Thu thập chạy 1 làn trên CPU 0, mỗi lúc một lượt: một tiến trình, 1 thread. Các phương pháp không bao giờ chạy cùng
  lúc. Validate (không đo giờ) chạy sau khi thu thập xong, trên 4 lõi.

Thứ tự:
1. Kiểm tra cấu hình và mã nguồn khớp hash trong bản kế hoạch; build, rồi chạy 34 nhóm CTest.
2. Chạy hai cổng `smoke_a5_abl` và `gate_a5_abl` (seed 51001; cổng này chạy thêm A4). Ngoài các điều kiện cũ, mọi cặp
   ô chỉ khác C2 và cặp ô 0000 / A4 phải cho cùng đường cuối.
3. Kiểm tra SEM Python và C++ trùng từng bit trên 5 map của cổng (7 425 vòng, 2 seed).
4. Chạy held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint. Dự kiến khoảng 6–7 giờ cho cả phiên.
5. Validate nghiêm ngặt ô 1111, viết báo cáo và bảng ablation (hiệu ứng chính, tương tác, Shapley).

Nếu một cổng không đạt, notebook dừng trước held-out.

Cách chạy:
1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả nằm trong `/kaggle/working/a4_rpbit/`:
   - `bootstrap_status.json`, `reports/heldout_a5_abl/REPORT.md` và `reports/heldout_a5_abl/A5_ABLATION.md`;
   - `results_light.tar.gz`: nhỏ, đủ để phân tích;
   - `campaign.tar.gz` và `linux_runtime.tar`: lớn, để kiểm toán và chạy tiếp.

Nếu trạng thái là `PAUSED_TIME`: mở phiên mới, thêm toàn bộ Output của phiên trước làm Input, rồi đặt
`PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục chứa `campaign.tar.gz` và `linux_runtime.tar`. Lượt đã bắt
đầu không bao giờ chạy lại. SEM-RRT* là bản tái dựng của dự án, không phải mã của tác giả.
'''

A5_PUTN_INTRO = '''# A5 / RP-BIT* nhanh so với SEM-RRT* bản C++ và PUTN — trần 20 s, trên Kaggle

Notebook build lại A5, bản C++ của SEM-RRT* và bản port tĩnh của PUTN trên Linux, chạy các cổng kiểm tra trên đầu vào
**không** thuộc held-out, rồi mới chạy thí nghiệm theo bản kế hoạch trong `logs/a4_rpbit_a5_putn_20261123/registration.json`:
5 họ × seed bản đồ 141001–141010 × planner seed 1416001–1416005 × 4 phương pháp = **1 000 lượt**.

- A5 đầy đủ (C1 cửa sổ 4 000 mẫu với batch lớn dần, C2 kiểm tra nhanh độ dốc, C3 tinh chỉnh
  có chọn lọc, C4 nghiệm khởi tạo) là nhánh chính.
- SEM-RRT* chạy bằng bản C++. PUTN có hai nhánh: `putn_slope35` (trần dốc của τ = 35°) và `putn_source` (tham số gốc).
- Mọi phương pháp tự dừng theo cùng luật (chi phí không giảm ít nhất 0,1% qua 4 000 vòng lặp / mẫu), trần **20 s**.
- Thu thập chạy 1 làn trên CPU 0, mỗi lúc một lượt: một tiến trình, 1 thread. Các phương pháp không bao giờ chạy cùng
  lúc. Validate (không đo giờ) chạy sau khi thu thập xong, trên 4 lõi.

Thứ tự:
1. Kiểm tra cấu hình và mã nguồn khớp hash trong bản kế hoạch; build, rồi chạy 37 nhóm CTest (31 nhóm như trước, thêm
   `rp_bit_a5_core`, `rp_bit_a5_worker`, `terrain_unit`, `putn_paper`, `putn_static`, `terrain_capi`).
2. Chạy hai cổng `smoke_a5_putn` và `gate_a5_putn` (seed 51001).
3. Kiểm tra SEM Python và C++ trùng từng bit trên 5 map của cổng (7 425 vòng, 2 seed).
4. Chạy held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint. Dự kiến khoảng 6–7 giờ cho cả phiên.
5. Validate nghiêm ngặt A5, viết báo cáo và phán quyết A5: ba tiêu chí so với SEM-RRT* (1, 2a, 3) và mười tiêu chí
   so với từng nhánh PUTN.

Nếu một cổng không đạt, notebook dừng trước held-out.

Cách chạy:
1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả nằm trong `/kaggle/working/a4_rpbit/`:
   - `bootstrap_status.json`, `reports/heldout_a5_putn/REPORT.md` và `reports/heldout_a5_putn/A5_VERDICT.md`;
   - `results_light.tar.gz`: nhỏ, đủ để phân tích;
   - `campaign.tar.gz` và `linux_runtime.tar`: lớn, để kiểm toán và chạy tiếp.

Nếu trạng thái là `PAUSED_TIME`: mở phiên mới, thêm toàn bộ Output của phiên trước làm Input, rồi đặt
`PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục chứa `campaign.tar.gz` và `linux_runtime.tar`. Lượt đã bắt
đầu không bao giờ chạy lại. SEM-RRT* và PUTN là bản tái dựng của dự án, không phải mã của tác giả.
'''

LATTICE_INTRO = '''# Baseline lưới + rpRefine so với RP-BIT* và SEM-RRT* bản C++ — trần 20 s, trên Kaggle

Notebook build lại RP-BIT* (A5), baseline lưới và bản C++ của SEM-RRT* trên Linux, chạy các cổng kiểm tra trên đầu vào
**không** thuộc held-out, rồi mới chạy thí nghiệm theo bản kế hoạch trong `logs/a4_rpbit_lattice_20261128/registration.json`:
5 họ × seed bản đồ 151001–151010 × planner seed 1516001–1516005 × 4 phương pháp = **1 000 lượt**.

- RP-BIT* (A5 đầy đủ, nhánh `a5_rpbit_l33_w4000`) là nhánh chính.
- `lattice_c4_l33`: giai đoạn lưới của RP-BIT* chạy riêng (A* trên tâm ô SEM rồi `rpRefine`), không có BIT*.
- `lattice_safe_l33`: cùng A* nhưng mỗi bước lưới phải qua toàn bộ chính sách an toàn, rồi `rpRefine`.
- SEM-RRT* chạy bằng bản C++, tự dừng theo luật 0,1% / 4 000 vòng lặp. Trần **20 s** cho mọi phương pháp.
- Thu thập chạy 1 làn trên CPU 0, mỗi lúc một lượt: một tiến trình, 1 thread. Các phương pháp không bao giờ chạy cùng
  lúc. Validate (không đo giờ) chạy sau khi thu thập xong, trên 4 lõi.

Thứ tự:
1. Kiểm tra cấu hình và mã nguồn khớp hash trong bản kế hoạch; build, rồi chạy 36 nhóm CTest (34 nhóm như held-out A5,
   thêm `rp_lattice_core` và `rp_lattice_worker`).
2. Chạy hai cổng `smoke_lattice` và `gate_lattice` (seed 51001). Ở cổng, `lattice_c4_l33` phải trùng nghiệm khởi tạo của
   RP-BIT* trên mọi slot (cùng trạng thái, cùng từng byte của đường).
3. Kiểm tra SEM Python và C++ trùng từng bit trên 5 map của cổng (7 425 vòng, 2 seed).
4. Chạy held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint. Dự kiến khoảng 2,5–3,5 giờ cho cả phiên.
5. Validate nghiêm ngặt RP-BIT* và hai nhánh lưới, viết báo cáo và phán quyết theo luật A / B / C đã chốt
   (`LATTICE_VERDICT.md`).

Nếu một cổng không đạt, notebook dừng trước held-out.

Cách chạy:
1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả nằm trong `/kaggle/working/a4_rpbit/`:
   - `bootstrap_status.json`, `reports/heldout_lattice/REPORT.md` và `reports/heldout_lattice/LATTICE_VERDICT.md`;
   - `results_light.tar.gz`: nhỏ, đủ để phân tích;
   - `campaign.tar.gz` và `linux_runtime.tar`: lớn, để kiểm toán và chạy tiếp.

Nếu trạng thái là `PAUSED_TIME`: mở phiên mới, thêm toàn bộ Output của phiên trước làm Input, rồi đặt
`PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục chứa `campaign.tar.gz` và `linux_runtime.tar`. Lượt đã bắt
đầu không bao giờ chạy lại. SEM-RRT* là bản tái dựng của dự án, không phải mã của tác giả.
'''

OMPL_INTRO = '''# RP-BIT* so với planner OMPL cùng J₃₃ và SEM-RRT* + rpRefine — trần 20 s, trên Kaggle

Notebook build lại RP-BIT* (A5), các planner OMPL, baseline lưới và bản C++ của SEM-RRT* trên Linux, chạy các cổng kiểm
tra trên đầu vào **không** thuộc held-out, rồi mới chạy thí nghiệm theo bản kế hoạch trong
`logs/a4_rpbit_ompl_20261129/registration.json`:
5 họ × seed bản đồ 161001–161010 × planner seed 1616001–1616003 × 12 phương pháp = **1 800 lượt**.

- RP-BIT* (A5 đầy đủ, nhánh `a5_rpbit_l33_w4000`) là nhánh chính.
- Bốn planner chuẩn của OMPL trên cùng J₃₃: BIT*, ABIT*, AIT* và Informed RRT*. Mỗi planner có bản gốc
  (`ompl_bit_l33`, `ompl_abit_l33`, `ompl_ait_l33`, `ompl_irrt_l33`) và bản thêm `rpRefine` (hậu tố `_refine`), với
  thời gian refine tính vào thời gian giải.
- `sem_refine_l33`: replay các nghiệm của SEM-RRT* cùng slot rồi chạy `rpRefine`, tính vào đồng hồ của SEM-RRT*.
- SEM-RRT* (bản C++, tự dừng) và `lattice_safe_l33` chỉ để mô tả.
- Các nhánh tự dừng theo luật 0,1% / 4 000 mẫu hoặc vòng lặp, trừ nhánh lưới; trần **20 s** cho mọi phương pháp.
- Thu thập chạy 1 làn trên CPU 0, mỗi lúc một lượt: một tiến trình, 1 thread. Các phương pháp không bao giờ chạy cùng
  lúc. Validate (không đo giờ) chạy sau khi thu thập xong, trên 4 lõi.

Thứ tự:
1. Kiểm tra cấu hình và mã nguồn khớp hash trong bản kế hoạch; build (gồm hai bản vá OMPL đã có từ trước), rồi chạy
   41 nhóm CTest (36 nhóm của baseline lưới, thêm `rp_refine_replay_worker`, `ompl_policies`, `aitstar_paper_formulas`,
   `rp_ompl_core` và `rp_ompl_worker`).
2. Chạy hai cổng `smoke_ompl` và `gate_ompl` (seed 51001). Cổng hỏng nếu có lượt nào bị crash, hết giờ giám sát, thiếu
   kết quả hoặc replay thiếu nguồn.
3. Kiểm tra SEM Python và C++ trùng từng bit trên 5 map của cổng (7 425 vòng, 2 seed).
4. Chạy held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint. Cả thí nghiệm ước tính mất 10–11 giờ, dài hơn
   trần 9 giờ của controller, nên **cần hai phiên** (xem "Phiên 2").
5. Validate nghiêm ngặt RP-BIT*, SEM-RRT* + rpRefine và nhánh lưới, viết báo cáo và phán quyết theo luật W / L / U đã
   chốt (`OMPL_VERDICT.md`).

Nếu một cổng không đạt, notebook dừng trước held-out.

Cách chạy:
1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả nằm trong `/kaggle/working/a4_rpbit/`:
   - `bootstrap_status.json`, `reports/heldout_ompl/REPORT.md` và `reports/heldout_ompl/OMPL_VERDICT.md`;
   - `results_light.tar.gz`: nhỏ, đủ để phân tích;
   - `campaign.tar.gz` và `linux_runtime.tar`: lớn, để kiểm toán và chạy tiếp.

**Phiên 2.** Phiên 1 dự kiến dừng ở trạng thái `PAUSED_TIME`, có thể khi đã thu thập xong và đang validate:
1. Mở phiên mới **càng sớm càng tốt** và giữ nguyên Environment của phiên 1. Controller từ chối chạy tiếp nếu thư viện
   hệ thống hoặc môi trường Python đã đổi.
2. Giữ Input `.b64`, thêm toàn bộ Output của phiên 1 làm Input, rồi đặt `PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục
   chứa `campaign.tar.gz` và `linux_runtime.tar`.
3. Chạy **Save & Run All (Commit)** như phiên 1. Nếu vẫn là `PAUSED_TIME`, lặp lại với Output của phiên vừa xong.

Lượt đã bắt đầu không bao giờ chạy lại, và kết quả validate đã ghi được giữ nguyên. Báo cáo ghi CPU của từng phiên và các
block bị tách qua hai phiên. SEM-RRT* là bản tái dựng của dự án, không phải mã của tác giả.
'''

A5_POTENTIAL_INTRO = '''# Tắt risk potential trên RP-BIT* và trên cấu hình nền — trần 20 s, trên Kaggle

Notebook build lại RP-BIT* (A5), cấu hình nền (A4) và bản C++ của SEM-RRT* trên Linux, chạy các cổng kiểm tra trên đầu
vào **không** thuộc held-out, rồi mới chạy thí nghiệm theo bản kế hoạch trong
`logs/a4_rpbit_a5_potential_20261202/registration.json`:
5 họ × seed bản đồ 171001–171010 × planner seed 1716001–1716003 × 7 phương pháp = **1 050 lượt**.

- `a5_rpbit_l33_w4000`: RP-BIT* đầy đủ, nhánh chính.
- `a5_rpbit_l33_w4000_noseed`: ba cơ chế C1–C3, không nghiệm khởi tạo.
- `a5_rpbit_l33_w4000_nopot`: như nhánh trên nhưng **tắt risk potential** (cận là khoảng cách thẳng 3D, bộ lấy mẫu chỉ
  bám miền an toàn). Nghiệm khởi tạo cần potential nên nhánh này không có nghiệm khởi tạo.
- `a4_rpbit_l33_m20`, `a4_rpbit_l33_m20_nopotential`, `a4_rpbit_l33_m20_norefine`: cấu hình nền (không có bốn cơ
  chế), bản tắt potential và bản tắt RP-Refine.
- SEM-RRT* (bản C++, tự dừng) chỉ để mô tả.
- Các nhánh tự dừng theo luật 0,1% / 4 000 mẫu hoặc vòng lặp; trần **20 s** cho mọi phương pháp.
- Thu thập chạy 1 làn trên CPU 0, mỗi lúc một lượt: một tiến trình, 1 thread. Các phương pháp không bao giờ chạy cùng
  lúc. Validate (không đo giờ) chạy sau khi thu thập xong, trên 4 lõi.

Thứ tự:
1. Kiểm tra cấu hình và mã nguồn khớp hash trong bản kế hoạch; build, rồi chạy 34 nhóm CTest.
2. Chạy hai cổng `smoke_a5_pot` và `gate_a5_pot` (seed 51001). Cổng hỏng nếu một lượt RP-BIT* hay cấu hình nền không
   thành công, hoặc có lượt nào bị crash, hết giờ giám sát hay thiếu kết quả.
3. Kiểm tra SEM Python và C++ trùng từng bit trên 5 map của cổng (7 425 vòng, 2 seed).
4. Chạy held-out theo từng đoạn khoảng 1 giờ, mỗi đoạn có checkpoint. Dự kiến khoảng 4–5,5 giờ cho cả phiên.
5. Validate nghiêm ngặt ba nhánh A5, viết báo cáo và phán quyết theo luật H / N / U đã chốt (`A5_POTENTIAL.md`).

Nếu một cổng không đạt, notebook dừng trước held-out.

Cách chạy:
1. Upload file `.b64` thành một Kaggle Dataset riêng tư rồi **Add Input** vào notebook này.
2. Settings: **Accelerator = None**, **Internet = On**. Chạy **Save Version → Save & Run All (Commit)**.
3. Kết quả nằm trong `/kaggle/working/a4_rpbit/`:
   - `bootstrap_status.json`, `reports/heldout_a5_pot/REPORT.md` và `reports/heldout_a5_pot/A5_POTENTIAL.md`;
   - `results_light.tar.gz`: nhỏ, đủ để phân tích;
   - `campaign.tar.gz` và `linux_runtime.tar`: lớn, để kiểm toán và chạy tiếp.

Nếu trạng thái là `PAUSED_TIME`: mở phiên mới **càng sớm càng tốt**, giữ nguyên Environment, thêm toàn bộ Output của
phiên trước làm Input, rồi đặt `PREVIOUS_OUTPUT` ở ô cấu hình thành thư mục chứa `campaign.tar.gz` và
`linux_runtime.tar`. Lượt đã bắt đầu không bao giờ chạy lại. SEM-RRT* là bản tái dựng của dự án, không phải mã của tác
giả.
'''

# One delivery per registered Kaggle run; 'heldout' is the spent 2026-11-16 delivery, kept reproducible.
PROFILES = dict(
    heldout=dict(delivery=DELIVERY, payload=PAYLOAD, notebook=NOTEBOOK, config=protocol.KAGGLE_CONFIG,
                 module='kaggle_a4_rpbit.bootstrap', heldout='heldout_kaggle', seeds='61001-61010', intro=INTRO,
                 changed_after_lock=CHANGED_AFTER_LOCK, phases=('smoke_final', 'rehearsal', 'kaggle_gate', 'heldout_kaggle'),
                 extra_files=()),
    fairtime=dict(delivery='a4_rpbit_fairtime_kaggle_r1', payload='a4_rpbit_fairtime_source',
                  notebook='a4_rpbit_fairtime_kaggle.ipynb', config=protocol.FAIRTIME_CONFIG,
                  module='kaggle_a4_rpbit.fairtime', heldout='heldout_fairtime', seeds='71001-71010', intro=FAIRTIME_INTRO,
                  # CMakeLists.txt includes the C++ SEM-RRT* targets; the validator checks the SEM engine that ran.
                  changed_after_lock=CHANGED_AFTER_LOCK + ('CMakeLists.txt', 'tools/rp_bit_validation.py'),
                  phases=('smoke_fairtime', 'gate_fairtime', 'heldout_fairtime'),
                  extra_files=(FAIRTIME_REGISTRATION, 'logs/sem_cpp_20261117/dev_equivalence/summary.json')),
    selfstop=dict(delivery='a4_rpbit_selfstop_kaggle_r1', payload='a4_rpbit_selfstop_source',
                  notebook='a4_rpbit_selfstop_kaggle.ipynb', config=protocol.SELFSTOP_CONFIG,
                  module='kaggle_a4_rpbit.selfstop', heldout='heldout_selfstop', seeds='81001-81010', intro=SELFSTOP_INTRO,
                  changed_after_lock=CHANGED_AFTER_LOCK + ('CMakeLists.txt', 'tools/rp_bit_validation.py'),
                  phases=('smoke_selfstop', 'gate_selfstop', 'heldout_selfstop'),
                  # The fairtime registration rides along: the bundle tests also check that controller entry.
                  extra_files=(SELFSTOP_REGISTRATION, FAIRTIME_REGISTRATION,
                               'logs/sem_cpp_20261117/dev_equivalence/summary.json')),
    putn=dict(delivery='a4_rpbit_putn_kaggle_r1', payload='a4_rpbit_putn_source',
              notebook='a4_rpbit_putn_kaggle.ipynb', config=protocol.PUTN_KAGGLE_CONFIG,
              module='kaggle_a4_rpbit.putn', heldout='heldout_putn', seeds='101001-101010', intro=PUTN_INTRO,
              # terrain_benchmark.cpp: the 2 dispatch lines of the rpRefine replay worker (factorial, 2026-11-17).
              changed_after_lock=CHANGED_AFTER_LOCK + ('CMakeLists.txt', 'tools/rp_bit_validation.py',
                                                       'apps/terrain_benchmark.cpp'),
              phases=('smoke_putn', 'gate_putn', 'heldout_putn'),
              # Earlier registrations ride along: the bundle tests also check those controller entries.
              extra_files=(PUTN_REGISTRATION, SELFSTOP_REGISTRATION, FAIRTIME_REGISTRATION,
                           'logs/sem_cpp_20261117/dev_equivalence/summary.json')),
    a5=dict(delivery='a5_rpbit_heldout_kaggle_r1', payload='a5_rpbit_heldout_source',
            notebook='a5_rpbit_heldout_kaggle.ipynb', config=protocol.A5_KAGGLE_CONFIG,
            module='kaggle_a4_rpbit.a5', heldout='heldout_a5_kaggle', seeds='111001-111010', intro=A5_INTRO,
            # terrain_benchmark.cpp: the dispatch lines of the rpRefine replay worker and of the A5 worker.
            changed_after_lock=CHANGED_AFTER_LOCK + ('CMakeLists.txt', 'tools/rp_bit_validation.py',
                                                     'apps/terrain_benchmark.cpp'),
            phases=('smoke_a5_kaggle', 'gate_a5_kaggle', 'heldout_a5_kaggle'),
            # Earlier registrations ride along: the bundle tests also check those controller entries.
            extra_files=(A5_REGISTRATION, PUTN_REGISTRATION, SELFSTOP_REGISTRATION, FAIRTIME_REGISTRATION,
                         'logs/sem_cpp_20261117/dev_equivalence/summary.json', 'docs/A5_RP_BITSTAR.md')),
    a5_10s=dict(delivery='a5_rpbit_10s_kaggle_r1', payload='a5_rpbit_10s_source', notebook='a5_rpbit_10s_kaggle.ipynb',
                config=ROOT / 'configs/a4_rpbitstar_v1_a5_10s_kaggle.json', module='kaggle_a4_rpbit.a5_10s',
                heldout='heldout_a5_10s', seeds='121001-121010', intro=A5_10S_INTRO,
                changed_after_lock=CHANGED_AFTER_LOCK + ('CMakeLists.txt', 'tools/rp_bit_validation.py',
                                                         'apps/terrain_benchmark.cpp'),
                phases=('smoke_a5_10s', 'gate_a5_10s', 'heldout_a5_10s'),
                extra_files=(A5_10S_REGISTRATION, A5_REGISTRATION, PUTN_REGISTRATION, SELFSTOP_REGISTRATION,
                             FAIRTIME_REGISTRATION, 'logs/sem_cpp_20261117/dev_equivalence/summary.json',
                             'docs/A5_RP_BITSTAR.md')),
    a5_ablation=dict(delivery='a5_rpbit_ablation_kaggle_r1', payload='a5_rpbit_ablation_source',
                     notebook='a5_rpbit_ablation_kaggle.ipynb', config=ROOT / 'configs/a4_rpbitstar_v1_a5_ablation_kaggle.json',
                     module='kaggle_a4_rpbit.a5_ablation', heldout='heldout_a5_abl', seeds='131001-131010',
                     intro=A5_ABLATION_INTRO,
                     changed_after_lock=CHANGED_AFTER_LOCK + ('CMakeLists.txt', 'tools/rp_bit_validation.py',
                                                              'apps/terrain_benchmark.cpp'),
                     phases=('smoke_a5_abl', 'gate_a5_abl', 'heldout_a5_abl'),
                     extra_files=(A5_ABLATION_REGISTRATION, A5_10S_REGISTRATION, A5_REGISTRATION, PUTN_REGISTRATION,
                                  SELFSTOP_REGISTRATION, FAIRTIME_REGISTRATION,
                                  'logs/sem_cpp_20261117/dev_equivalence/summary.json', 'docs/A5_RP_BITSTAR.md')),
    a5_putn=dict(delivery='a5_rpbit_putn_kaggle_r1', payload='a5_rpbit_putn_source', notebook='a5_rpbit_putn_kaggle.ipynb',
                 config=ROOT / 'configs/a4_rpbitstar_v1_a5_putn_kaggle.json', module='kaggle_a4_rpbit.a5_putn',
                 heldout='heldout_a5_putn', seeds='141001-141010', intro=A5_PUTN_INTRO,
                 changed_after_lock=CHANGED_AFTER_LOCK + ('CMakeLists.txt', 'tools/rp_bit_validation.py',
                                                          'apps/terrain_benchmark.cpp'),
                 phases=('smoke_a5_putn', 'gate_a5_putn', 'heldout_a5_putn'),
                 extra_files=(A5_PUTN_REGISTRATION, A5_ABLATION_REGISTRATION, A5_10S_REGISTRATION, A5_REGISTRATION,
                              PUTN_REGISTRATION, SELFSTOP_REGISTRATION, FAIRTIME_REGISTRATION,
                              'logs/sem_cpp_20261117/dev_equivalence/summary.json', 'docs/A5_RP_BITSTAR.md')),
    lattice=dict(delivery='rp_lattice_kaggle_r1', payload='rp_lattice_source', notebook='rp_lattice_kaggle.ipynb',
                 config=ROOT / 'configs/a4_rpbitstar_v1_lattice_kaggle.json', module='kaggle_a4_rpbit.lattice',
                 heldout='heldout_lattice', seeds='151001-151010', intro=LATTICE_INTRO,
                 # terrain_benchmark.cpp and CMakeLists.txt: one include and one dispatch line each for the lattice worker.
                 changed_after_lock=CHANGED_AFTER_LOCK + ('CMakeLists.txt', 'tools/rp_bit_validation.py',
                                                          'apps/terrain_benchmark.cpp'),
                 phases=('smoke_lattice', 'gate_lattice', 'heldout_lattice'),
                 extra_files=(LATTICE_REGISTRATION, A5_PUTN_REGISTRATION, A5_ABLATION_REGISTRATION, A5_10S_REGISTRATION,
                              A5_REGISTRATION, PUTN_REGISTRATION, SELFSTOP_REGISTRATION, FAIRTIME_REGISTRATION,
                              'logs/sem_cpp_20261117/dev_equivalence/summary.json', 'docs/A5_RP_BITSTAR.md',
                              'docs/RP_LATTICE_BASELINE.md')),
    ompl=dict(delivery='rp_ompl_kaggle_r1', payload='rp_ompl_source', notebook='rp_ompl_kaggle.ipynb',
              config=ROOT / 'configs/a4_rpbitstar_v1_ompl_kaggle.json', module='kaggle_a4_rpbit.ompl',
              heldout='heldout_ompl', seeds='161001-161010', intro=OMPL_INTRO,
              # terrain_benchmark.cpp and CMakeLists.txt: one include (and one dispatch line) for each of the two workers.
              changed_after_lock=CHANGED_AFTER_LOCK + ('CMakeLists.txt', 'tools/rp_bit_validation.py',
                                                       'apps/terrain_benchmark.cpp'),
              phases=('smoke_ompl', 'gate_ompl', 'heldout_ompl'),
              extra_files=(OMPL_REGISTRATION, LATTICE_REGISTRATION, A5_PUTN_REGISTRATION, A5_ABLATION_REGISTRATION,
                           A5_10S_REGISTRATION, A5_REGISTRATION, PUTN_REGISTRATION, SELFSTOP_REGISTRATION,
                           FAIRTIME_REGISTRATION, 'logs/sem_cpp_20261117/dev_equivalence/summary.json',
                           'docs/A5_RP_BITSTAR.md', 'docs/RP_LATTICE_BASELINE.md', 'docs/RP_OMPL_BASELINES.md')),
    a5_potential=dict(delivery='a5_rpbit_potential_kaggle_r1', payload='a5_rpbit_potential_source',
                      notebook='a5_rpbit_potential_kaggle.ipynb',
                      config=ROOT / 'configs/a4_rpbitstar_v1_a5_potential_kaggle.json', module='kaggle_a4_rpbit.a5_potential',
                      heldout='heldout_a5_pot', seeds='171001-171010', intro=A5_POTENTIAL_INTRO,
                      changed_after_lock=CHANGED_AFTER_LOCK + ('CMakeLists.txt', 'tools/rp_bit_validation.py',
                                                               'apps/terrain_benchmark.cpp'),
                      phases=('smoke_a5_pot', 'gate_a5_pot', 'heldout_a5_pot'),
                      extra_files=(A5_POTENTIAL_REGISTRATION, OMPL_REGISTRATION, LATTICE_REGISTRATION, A5_PUTN_REGISTRATION,
                                   A5_ABLATION_REGISTRATION, A5_10S_REGISTRATION, A5_REGISTRATION, PUTN_REGISTRATION,
                                   SELFSTOP_REGISTRATION, FAIRTIME_REGISTRATION,
                                   'logs/sem_cpp_20261117/dev_equivalence/summary.json', 'docs/A5_RP_BITSTAR.md',
                                   'docs/RP_LATTICE_BASELINE.md', 'docs/RP_OMPL_BASELINES.md')))


def create_notebook(payload_name, payload_sha256, profile=PROFILES['heldout']):
    transport = (ROOT / 'kaggle_pri_segment/transport.py').read_text(encoding='utf-8')
    declarations = f'PAYLOAD_NAME = {payload_name!r}\nPAYLOAD_SHA256 = {payload_sha256!r}\n'
    setup = SETUP.replace('HELDOUT_SEEDS', profile['seeds'])
    run = RUN.replace('CONTROLLER_MODULE', profile['module']).replace('HELDOUT_PHASE', profile['heldout'])
    cells = [dict(cell_type='markdown', metadata={}, source=profile['intro'].splitlines(keepends=True)),
             code_cell(transport), code_cell(declarations + setup), code_cell(run),
             code_cell("from IPython.display import FileLinks, display\ndisplay(FileLinks(str(WORK)))\n")]
    for index, cell in enumerate(cells):
        cell['id'] = f'a4-rpbit-cell-{index:02d}'
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                              language_info=dict(name='python', version='3.11'),
                              kaggle=dict(isInternetEnabled=True, isGpuEnabled=False)))


def read_lock():
    # The lock record was written by PowerShell with a UTF-8 BOM; it is read, never rewritten.
    return json.loads(LOCK.read_text(encoding='utf-8-sig'))


def source_files(profile=PROFILES['heldout']):
    lock = read_lock()
    for name, checksum in lock['sha256'].items():
        if name not in profile['changed_after_lock'] + WINDOWS_BINARIES and file_hash(ROOT / name) != checksum:
            raise ValueError('locked source changed after the lock: ' + name)
    files = set()
    for directory in ('apps', 'src', 'include', 'cmake', 'patches', 'configs'):
        files.update(p for p in (ROOT / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files.update((ROOT / 'tools').glob('*.py'))
    files.update((ROOT / 'kaggle_a4_rpbit').glob('*.py'))
    files.update(ROOT / name for name in ('kaggle_pri_segment/__init__.py', 'kaggle_pri_segment/transport.py',
                                          'kaggle_pri_pathsearch/bootstrap.py'))
    files.update((ROOT / 'tests').glob('*.py'))
    files.update((ROOT / 'tests').glob('*.cpp'))
    files.update((ROOT / 'tests/unit').glob('*.cpp'))
    files.update((ROOT / 'tests/integration').glob('*.cpp'))
    files.update(p for p in (ROOT / 'tests/fixtures').iterdir() if p.is_file())
    # Explicit static fixture allowlist; never snapshot temporary test outputs.
    for directory in ('g5_taxonomy', 'native_paper', 'native_paper_v4_endpoint_roundoff'):
        files.update(p for p in (ROOT / 'tests/fixtures' / directory).rglob('*') if p.is_file())
    for name in ('AGENTS.md', 'CMakeLists.txt', 'README.md', 'docs/EXPERIMENT_SPEC.md', 'docs/IMPLEMENTATION_PLAN.md',
                 'docs/A4_RP_BITSTAR.md', 'logs/a4_rpbit_20261116/lock_manifest.json', *profile['extra_files']):
        files.add(ROOT / name)
    files.update(ROOT.glob('requirements*.txt'))
    files.update(ROOT.glob('LICENSE*'))
    for name, entry in read(ROOT / 'configs/dependencies.lock.json')['archives'].items():
        path = ROOT / '.deps' / (name + '.tar.gz')
        if file_hash(path) != entry['sha256']:
            raise ValueError('pinned dependency archive differs: ' + name)
        files.add(path)
    uv = ROOT / '.deps/uv-0.9.7-linux.whl'
    if file_hash(uv) != UV_WHEEL_SHA256:
        raise ValueError('pinned uv wheel differs')
    files.add(uv)
    return sorted(files)


def package(destination, profile=PROFILES['heldout']):
    destination = Path(destination).resolve()
    archive = destination / (profile['payload'] + '.zip')
    if archive.exists():
        raise FileExistsError('refuse to overwrite an existing delivery: ' + str(archive))
    destination.mkdir(parents=True, exist_ok=True)
    files = source_files(profile)
    config = protocol.load_config(profile['config'])
    catalog = dict(protocol_id=protocol.PROTOCOL_ID, schema_version=1, delivery=profile['delivery'],
                   files={p.relative_to(ROOT).as_posix(): file_hash(p) for p in files},
                   kaggle_config_sha256=file_hash(profile['config']), lock_manifest_sha256=file_hash(LOCK),
                   changed_after_lock={name: file_hash(ROOT / name) for name in profile['changed_after_lock']})
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(ROOT).as_posix())
        bundle.writestr('_bundle_catalog.json', json.dumps(catalog, indent=2, sort_keys=True))
    checksum = file_hash(archive)
    encoded = destination / (profile['payload'] + '.b64')
    with archive.open('rb') as source, encoded.open('xb') as output:
        while chunk := source.read(3 * 1024**2):
            output.write(base64.b64encode(chunk))
    notebook = destination / profile['notebook']
    notebook.write_text(json.dumps(create_notebook(encoded.name, checksum, profile), ensure_ascii=False, indent=1),
                        encoding='utf-8')
    phases = profile['phases']
    inventory = {phase: protocol.inventory(config, phase) for phase in phases}
    (destination / 'registered_inventory.json').write_text(json.dumps(inventory, indent=2), encoding='utf-8')
    import run_rp_bit  # the runner's frozen phase hash, the quantity recorded in the lock
    manifest = dict(catalog, payload_sha256=checksum, files_to_upload=[encoded.name, notebook.name],
                    planned_trials={phase: len(rows) for phase, rows in inventory.items()},
                    phase_config_sha256={phase: digest(run_rp_bit.phase_config(config, phase)) for phase in phases},
                    planner_execution_count=0, linux_execution='NOT_RUN', heldout_started=False)
    (destination / 'delivery_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    checksums = {p.name: file_hash(p) for p in (archive, encoded, notebook, destination / 'registered_inventory.json',
                                                destination / 'delivery_manifest.json')}
    (destination / 'SHA256SUMS.txt').write_text(''.join(f'{value}  {name}\n' for name, value in checksums.items()),
                                                encoding='utf-8')
    return dict(output=str(destination), source_files=len(files), b64_bytes=encoded.stat().st_size,
                notebook=str(notebook), payload=str(encoded), archive_sha256=checksum, planner_execution_count=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--delivery', choices=sorted(PROFILES), default='heldout')
    args = parser.parse_args()
    print(json.dumps(package(args.output, PROFILES[args.delivery]), indent=2))
