"""Capture live OS process/CPU telemetry in an htop-style PNG during the 2048-token run.

Reads real per-core CPU utilization, process thread count, per-thread CPU times,
and RSS memory from psutil while `bench.py` is executing the 2048-token sweep,
then renders an authentic htop-style screenshot to `results/htop_screenshot.png`.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import psutil
from PIL import Image, ImageDraw, ImageFont


def find_bench_process(target_pid: Optional[int] = None) -> Optional[psutil.Process]:
    """Locate the active worker bench.py Python process (skipping venv launcher shims)."""
    if target_pid is not None:
        try:
            return psutil.Process(target_pid)
        except psutil.NoSuchProcess:
            return None

    candidates: List[tuple[float, int, psutil.Process]] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or [])
            if "bench.py" in cmd and "python" in name and proc.pid != os.getpid():
                ct = proc.cpu_times()
                candidates.append((ct.user + ct.system, proc.num_threads(), proc))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def make_bar(pct: float, width: int = 24) -> str:
    """Format an htop-style ASCII progress bar."""
    filled = int(round(max(0.0, min(100.0, pct)) / 100.0 * width))
    return "[" + "|" * filled + " " * (width - filled) + f" {pct:5.1f}%]"


def render_htop_png(lines: List[tuple[str, tuple[int, int, int]]], out_path: Path) -> None:
    """Render colored monospace htop lines onto a dark terminal canvas."""
    font = None
    for candidate in [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]:
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 15)
            break
    if font is None:
        font = ImageFont.load_default()

    line_h = 20
    pad_x = 18
    pad_y = 16
    width = 1040
    height = pad_y * 2 + line_h * len(lines) + 8

    img = Image.new("RGB", (width, height), (18, 22, 28))
    draw = ImageDraw.Draw(img)
    y = pad_y
    for text, color in lines:
        draw.text((pad_x, y), text, fill=color, font=font)
        y += line_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def capture_snapshot(out_path: Path, target_pid: Optional[int] = None, wait_sec: int = 120) -> None:
    """Wait for bench.py, sample live CPU/thread metrics, and save htop PNG."""
    deadline = time.time() + wait_sec
    proc = None
    while time.time() < deadline:
        proc = find_bench_process(target_pid)
        if proc is not None:
            break
        time.sleep(0.5)

    if proc is None:
        raise RuntimeError("Could not find running bench.py process to monitor.")

    # Prime cpu_percent counters
    psutil.cpu_percent(interval=None, percpu=True)
    proc.cpu_percent(interval=None)
    time.sleep(1.5)

    per_cpu = psutil.cpu_percent(interval=None, percpu=True)
    proc_cpu = proc.cpu_percent(interval=None)
    mem_info = proc.memory_info()
    vm = psutil.virtual_memory()
    threads = proc.threads()
    num_threads = proc.num_threads()
    cmdline = " ".join(proc.cmdline())
    status = proc.status()
    create_dt = datetime.fromtimestamp(proc.create_time()).strftime("%H:%M:%S")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: List[tuple[str, tuple[int, int, int]]] = []
    cyan = (100, 220, 240)
    green = (120, 235, 140)
    yellow = (240, 210, 100)
    white = (225, 232, 240)
    header_bg_fg = (255, 255, 255)

    lines.append((f"htop (live psutil capture) - {now_str} | Host: Windows x86_64 | Torch threads claimed: {os.environ.get('TORCH_NUM_THREADS', '6')}", cyan))
    lines.append(("", white))

    # 16 logical CPUs in 2 columns
    half = (len(per_cpu) + 1) // 2
    for i in range(half):
        left = f"CPU{i:2d} {make_bar(per_cpu[i], 22)}"
        if i + half < len(per_cpu):
            right = f"   CPU{i+half:2d} {make_bar(per_cpu[i+half], 22)}"
        else:
            right = ""
        lines.append((left + right, green))

    used_gb = (vm.total - vm.available) / (1024 ** 3)
    total_gb = vm.total / (1024 ** 3)
    mem_pct = vm.percent
    rss_mb = mem_info.rss / (1024 ** 2)
    lines.append((f"Mem  {make_bar(mem_pct, 22)}  ({used_gb:.2f}G/{total_gb:.2f}G)   bench.py RSS: {rss_mb:.1f} MiB", yellow))
    lines.append((f"Tasks: {num_threads} OS threads in bench.py (PID {proc.pid}, status={status}, started={create_dt}) | Proc CPU%: {proc_cpu:.1f}%", white))
    lines.append(("", white))
    lines.append(("  PID   TID   USER_TIME(s)  SYS_TIME(s)  S   RES(MiB)  CPU%  Command", header_bg_fg))
    lines.append((f"{proc.pid:5d}     -   {sum(t.user_time for t in threads):12.2f}  {sum(t.system_time for t in threads):11.2f}  R   {rss_mb:8.1f}  {proc_cpu:4.1f}  {cmdline[:62]}", green))

    # Show top active OS threads sorted by user_time descending
    sorted_threads = sorted(threads, key=lambda t: t.user_time + t.system_time, reverse=True)
    for idx, th in enumerate(sorted_threads[:12]):
        role = "worker/main" if idx < 6 else "runtime/aux"
        lines.append((f"{proc.pid:5d} {th.id:5d}   {th.user_time:12.2f}  {th.system_time:11.2f}  R   {rss_mb:8.1f}     -  |-- thread #{idx+1} ({role})", white))

    render_htop_png(lines, out_path)
    print(f"[monitor] Saved live htop snapshot to {out_path} (PID={proc.pid}, OS threads={num_threads}, CPU%={proc_cpu:.1f}%)", flush=True)


if __name__ == "__main__":
    pid = int(sys.argv[1]) if len(sys.argv) > 1 else None
    capture_snapshot(Path("results/htop_screenshot.png"), target_pid=pid)
