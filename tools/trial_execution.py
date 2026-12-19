"""Run planner trials in fresh processes on pinned cores and keep a record of every attempt.

The parent is the only campaign-state writer. Each child has one private task
directory and records its own result before it exits. No numerical library is
imported by this module; thread limits and affinity precede backend imports.
"""

from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]

THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "OMP_THREAD_LIMIT",
)


def set_thread_limits():
    for name in THREAD_ENV:
        os.environ[name] = "1"
    os.environ.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retry_file_access(operation, *args):
    deadline, delay = time.monotonic() + 5.0, 0.01
    while True:
        try:
            return operation(*args)
        except OSError as error:
            remaining = deadline - time.monotonic()
            if getattr(error, "winerror", None) not in (5, 32, 33) or remaining <= 0:
                raise

            time.sleep(min(delay, remaining))
            delay = min(0.2, delay * 2)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)

    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

        retry_file_access(os.replace, temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()

    return hashlib.sha256(content).hexdigest()


def terminate_tree(pid):
    """Stop only a process tree owned by the current controller."""
    import psutil

    try:
        root = psutil.Process(pid)
        children = root.children(recursive=True)
    except psutil.Error:
        return

    # Stop the launcher first, so it cannot create another descendant while
    # the known children are being stopped. All PIDs come from this live tree.
    for process in [root, *reversed(children)]:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass

    psutil.wait_procs([root, *children], timeout=5)


def pin_cpu(core: int) -> list[int]:
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {core})
        actual = sorted(os.sched_getaffinity(0))
    elif os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << core):
            raise ctypes.WinError(ctypes.get_last_error())

        process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
        kernel.GetProcessAffinityMask.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        )

        if not kernel.GetProcessAffinityMask(
            kernel.GetCurrentProcess(), ctypes.byref(process_mask), ctypes.byref(system_mask)
        ):
            raise ctypes.WinError(ctypes.get_last_error())

        actual = [
            i for i in range(ctypes.sizeof(process_mask) * 8) if process_mask.value & (1 << i)
        ]
    else:
        raise RuntimeError("CPU affinity is unavailable on this platform")

    if actual != [core]:
        raise RuntimeError(f"Affinity mismatch: expected {[core]}, observed {actual}")
    return actual


def _child_entry(target, task, control, core):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    set_thread_limits()
    import psutil

    control = Path(control)
    began = time.perf_counter()
    result = None

    try:
        actual = pin_cpu(core)
        atomic_json(
            control / "child.json",
            dict(
                pid=os.getpid(),
                process_created=psutil.Process().create_time(),
                cpu_affinity=actual,
                thread_environment={key: os.environ[key] for key in THREAD_ENV},
                affinity_before_backend_import=True,
                started_utc=utc_now(),
                task_id=task["task_id"],
            ),
        )

        result = dict(status="COMPLETED", payload=target(task))
    except BaseException as error:
        result = dict(
            status="FAILED_INFRASTRUCTURE", error=str(error), traceback=traceback.format_exc()
        )

    result.update(
        task_id=task["task_id"],
        child_pid=os.getpid(),
        finished_utc=utc_now(),
        child_wall_s=time.perf_counter() - began,
    )
    atomic_json(control / "result.json", result)


def run_spawn_lanes(lanes, target, control_dir, *, cores, stop_dispatch_at_monotonic=None):
    """Run FIFO queues on fixed cores, at most one fresh child per lane.

    Tasks require a unique, safe ``task_id``. The target is a top-level
    function, so Windows spawn never shares mutable planner state or RNG. A
    failed child stops further dispatch, drains active children, and leaves
    unstarted tasks untouched.

    The optional deadline is an absolute time.monotonic() second: it stops
    dispatch and drains active work.
    """
    if len(lanes) != len(cores) or len(lanes) not in (1, 4):
        raise ValueError("lane/core count must be exactly one or four")

    deadline = stop_dispatch_at_monotonic
    if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
        raise ValueError("the session deadline must be a finite monotonic timestamp")

    tasks = [task for lane in lanes for task in lane]
    ids = [task.get("task_id") for task in tasks]
    if len(set(ids)) != len(ids) or any(
        not isinstance(x, str) or Path(x).name != x or x in (".", "..") for x in ids
    ):
        raise ValueError("duplicate or unsafe task identity")

    set_thread_limits()
    control_dir = Path(control_dir)
    control_dir.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    queues = [list(lane) for lane in lanes]
    active = [None] * len(lanes)

    result = dict(
        status="COMPLETE",
        start_method="spawn",
        requested_workers=len(lanes),
        results=[],
        concurrency_timeline=[],
        started_utc=utc_now(),
    )

    began = time.perf_counter()
    stop_dispatch = False
    if deadline is not None:
        result.update(stop_dispatch_at_monotonic=deadline, stop_reason=None)

    def check_deadline():
        nonlocal stop_dispatch
        if deadline is not None and time.monotonic() >= deadline:
            stop_dispatch = True
            if any(queues):
                if result["status"] == "COMPLETE":
                    result["status"] = "DEADLINE"
                result["stop_reason"] = "SOFT_SESSION_DEADLINE"

    def timeline():
        running = [item for item in active if item]
        result["concurrency_timeline"].append(
            dict(
                elapsed_s=time.perf_counter() - began,
                utc=utc_now(),
                concurrency=len(running),
                task_ids=[x["task"]["task_id"] for x in running],
                pids=[x["process"].pid for x in running],
            )
        )

        atomic_json(
            control_dir / "progress.json", {k: v for k, v in result.items() if k != "results"}
        )

    def complete(index, interrupted=False):
        item = active[index]
        process, task, directory = item["process"], item["task"], item["directory"]
        process.join()

        exit_record = dict(
            task_id=task["task_id"],
            lane=index,
            pid=process.pid,
            exit_code=process.exitcode,
            finished_utc=utc_now(),
            interrupted=interrupted,
        )

        # Capture OS exit before any result parsing.
        atomic_json(directory / "exit.json", exit_record)
        if (directory / "result.json").is_file():
            value = read(directory / "result.json")
            if value.get("task_id") != task["task_id"]:
                raise ValueError("child result task identity mismatch")
        else:
            value = dict(
                task_id=task["task_id"],
                status="INTERRUPTED" if interrupted else "FAILED_INFRASTRUCTURE",
                error="child_result_unavailable",
            )

        value["process_exit"] = exit_record
        if process.exitcode != 0 or interrupted:
            value["status"] = "INTERRUPTED" if interrupted else "FAILED_INFRASTRUCTURE"
        result["results"].append(value)
        active[index] = None
        timeline()

        return value

    try:
        while any(queues) or any(active):
            for index, item in enumerate(active):
                if item and not item["process"].is_alive():
                    value = complete(index)
                    if value["status"] != "COMPLETED":
                        stop_dispatch = True
                        result["status"] = "FAILED_INFRASTRUCTURE"

            check_deadline()
            if stop_dispatch and not any(active):
                break

            for index, queue in enumerate(queues):
                check_deadline()
                if stop_dispatch or active[index] is not None or not queue:
                    continue

                task = dict(queue.pop(0))
                task["queue_wait_s"] = time.perf_counter() - began
                directory = control_dir / task["task_id"]
                directory.mkdir(exist_ok=False)

                started = dict(
                    task_id=task["task_id"],
                    lane=index,
                    core=cores[index],
                    started_utc=utc_now(),
                    task_sha256=digest(task),
                    queue_wait_s=task["queue_wait_s"],
                )

                atomic_json(directory / "start.json", started)
                process = context.Process(
                    target=_child_entry, args=(target, task, directory, cores[index])
                )
                process.start()
                active[index] = dict(task=task, process=process, directory=directory)
                timeline()

            time.sleep(0.02)
    except BaseException:
        result["status"] = "INTERRUPTED"
        for item in active:
            if item and item["process"].pid:
                terminate_tree(item["process"].pid)

        for index in range(len(active)):
            if active[index]:
                complete(index, interrupted=True)

        result.update(finished_utc=utc_now(), wall_s=time.perf_counter() - began)
        atomic_json(control_dir / "summary.json", result)
        raise

    result.update(
        finished_utc=utc_now(),
        wall_s=time.perf_counter() - began,
        max_concurrency=max((x["concurrency"] for x in result["concurrency_timeline"]), default=0),
    )
    if deadline is not None:
        result["unstarted_task_ids"] = [task["task_id"] for queue in queues for task in queue]
    atomic_json(control_dir / "summary.json", result)

    return result


def raw_inventory(directory):
    return {
        path.relative_to(directory).as_posix(): file_hash(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name not in ("validation.json", "raw_inventory.json")
    }


def _verify_inputs(info):
    for key in ("map", "cloud"):
        if file_hash(info[key + "_path"]) != info[key + "_sha256"]:
            raise ValueError("frozen input changed: " + key)

    if (
        info.get("metadata_sha256")
        and file_hash(Path(info["map_path"]).with_suffix(".json")) != info["metadata_sha256"]
    ):
        raise ValueError("frozen map metadata changed")


def _sample_rss():
    import psutil

    process = psutil.Process()
    rss = 0
    for item in [process, *process.children(recursive=True)]:
        try:
            rss += item.memory_info().rss
        except psutil.NoSuchProcess:
            pass

    return rss


def collect_trial(task, *, request_builder, is_native, field_exchange):
    """One fresh spawn process; own field build and one actual planner process.

    `is_native(entry)` selects the trials run by the native worker. `field_exchange(entry)`
    may return another (file name, builder) for that trial's planner SEM field.
    """
    import psutil
    from safe_length_field import build_field_file

    directory, info, entry = Path(task["directory"]), task["info"], task["entry"]
    directory.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter()

    execution = dict(
        status="STARTED",
        field_build_s=0.0,
        command=None,
        exit_code=None,
        started_utc=utc_now(),
        launched=False,
        collection_pid=os.getpid(),
        collection_process_created=psutil.Process().create_time(),
        cpu_affinity=psutil.Process().cpu_affinity(),
        thread_environment={key: os.environ[key] for key in THREAD_ENV},
        queue_wait_s=task.get("queue_wait_s"),
        peak_process_tree_rss_bytes=_sample_rss(),
    )

    atomic_json(directory / "execution.json", execution)
    process = None
    try:
        _verify_inputs(info)
        if file_hash(task["worker"]) != task["binary_sha256"]:
            raise ValueError("frozen worker changed")

        native = is_native(entry)
        metadata = None
        name, build = field_exchange(entry) or ("planner_sem_field.txt", build_field_file)
        field_path = directory / name

        if native:
            if not task.get("bridge") or file_hash(task["bridge"]) != task["bridge_sha256"]:
                raise ValueError("native bridge missing or changed")
        else:
            # Loading the library is process start-up, not
            # field construction: it happens before the clock.
            from scipy import ndimage  # noqa: F401

            started = time.perf_counter()
            metadata = build(info["cloud_path"], info["map_path"], info["bounds"], field_path)
            execution["field_build_s"] = time.perf_counter() - started
            if file_hash(field_path) != metadata["field_sha256"]:
                raise ValueError("field hash mismatch before launch")

        request = request_builder(
            entry, info, task["config"], task["profile"], field_path, metadata, task.get("bridge")
        )
        atomic_json(directory / "request.json", request)
        execution["request_sha256"] = file_hash(directory / "request.json")
        command = (
            [task["sem_python"], str(ROOT / "tools/native_paper_worker.py")]
            if native
            else [task["worker"]]
        ) + [str(directory / "request.json"), str(directory)]
        environment = os.environ.copy()

        if os.name == "nt":
            environment["PATH"] = os.pathsep.join(
                (
                    str(Path(task["worker"]).parent),
                    str(ROOT / ".deps/install/lib"),
                    "C:/mingw64/bin",
                    str(Path(task["sem_python"]).parent / "Library/bin"),
                    environment.get("PATH", ""),
                )
            )

        execution.update(command=command, launch_utc=utc_now(), status="RUNNING")
        atomic_json(directory / "execution.json", execution)
        launched = time.perf_counter()

        with (
            (directory / "stdout.log").open("wb") as stdout,
            (directory / "stderr.log").open("wb") as stderr,
        ):
            process = subprocess.Popen(
                command, stdout=stdout, stderr=stderr, env=environment, cwd=ROOT
            )

            try:
                process_created = psutil.Process(process.pid).create_time()
            except psutil.NoSuchProcess:
                process_created = None

            execution.update(launched=True, pid=process.pid, process_created=process_created)
            atomic_json(directory / "execution.json", execution)
            while process.poll() is None:
                execution["peak_process_tree_rss_bytes"] = max(
                    execution["peak_process_tree_rss_bytes"], _sample_rss()
                )

                if (
                    time.perf_counter() - launched
                    > task["config"]["execution"]["process_watchdog_s"]
                ):
                    execution.update(
                        status="WATCHDOG", reason="registered process watchdog exceeded"
                    )
                    terminate_tree(process.pid)
                    break

                time.sleep(0.02)

            code = process.wait()
            execution.update(
                exit_code=code,
                process_wall_s=time.perf_counter() - launched,
                process_finished_utc=utc_now(),
            )
            if execution["status"] != "WATCHDOG":
                execution["status"] = "COMPLETED" if code == 0 else "CRASH"

            # Durable actual subprocess exit proof before inventories,
            # result IPC or any independent verification.
            atomic_json(
                directory / "process_exit.json",
                dict(
                    pid=process.pid,
                    exit_code=code,
                    process_created=execution["process_created"],
                    status=execution["status"],
                    process_wall_s=execution["process_wall_s"],
                    finished_utc=execution["process_finished_utc"],
                ),
            )

            atomic_json(directory / "execution.json", execution)

        record = directory / "worker.json"
        if record.is_file() and read(record).get("status") == "BLOCKED_DEPENDENCY":
            execution.update(status="BLOCKED", reason=read(record).get("error"))
        if not native and file_hash(field_path) != metadata["field_sha256"]:
            raise ValueError("field changed during trial")
        if file_hash(directory / "request.json") != execution["request_sha256"]:
            raise ValueError("request changed during trial")
    except Exception as error:
        execution.update(status="FAILED", reason=str(error), traceback=traceback.format_exc())
    finally:
        if process is not None and process.poll() is None:
            terminate_tree(process.pid)
            execution.update(exit_code=process.wait())

    execution.update(
        finished_utc=utc_now(),
        attempt_wall_before_validation_s=time.perf_counter() - began,
        resource_measurement="sampled_20ms_collection_process_tree; short_lived_processes_may_be_missed",
    )
    atomic_json(directory / "execution.json", execution)
    inventory = raw_inventory(directory)
    atomic_json(directory / "raw_inventory.json", inventory)

    return dict(
        trial_id=entry["trial_id"],
        execution_sha256=file_hash(directory / "execution.json"),
        raw_inventory_sha256=digest(inventory),
        execution=execution,
    )
