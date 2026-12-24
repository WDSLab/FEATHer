# -*- coding: utf-8 -*-
"""Run worker commands on GPUs from one shared queue: a worker takes the next job as soon as it is free.

Worker output goes straight to the console (lines of concurrent workers interleave).  Each worker gets
OMP / MKL threads = cpu_count // number of workers (env FORCE_OMP overrides), so the processes do not thrash the cores.
"""
import os
import queue
import shlex
import subprocess
import sys
import threading
import time


def free_gb(gpu, field="free"):
    """Free (or total) memory of a visible GPU (nvidia-smi counts every process on it), None if it cannot be read."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    idx = vis.split(",")[gpu] if vis else str(gpu)
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu=memory.{field}", "--format=csv,noheader,nounits", "-i", idx],
                             capture_output=True, text=True, timeout=30).stdout
        return float(out.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def run_on_gpus(jobs, ngpu, base_gpu=0, jobs_per_gpu=1, need=None, margin=8.0):
    """jobs = [(label, argv without --gpu)]; ngpu * jobs_per_gpu workers, worker i on GPU base_gpu + i % ngpu.
    need(label) = GB a job takes: a worker starts it only when the GPU has that much free + margin, counting jobs
    started in the last 3 minutes as not yet allocated; a job larger than the whole GPU starts once none of ours runs on it.
    Returns the labels whose command failed (their cells stay missing, so a re-run retries exactly those).
    One Ctrl+C stops the queue and kills the running children."""
    q = queue.Queue()
    for job in jobs:
        q.put(job)
    failed, live = [], set()
    lock = threading.Lock()
    stop = threading.Event()
    started = []                                       # (time, gpu, GB) of recent launches
    busy = {}                                          # gpu -> our jobs running on it

    def wait_for_memory(gpu, gb):
        total = free_gb(gpu, "total")
        too_big = total is not None and gb + margin > total
        while not stop.is_set():
            free = free_gb(gpu)
            with lock:
                pending = sum(g for t, u, g in started if u == gpu and time.time() - t < 180)
                if free is None or free - pending >= gb + margin or too_big and not busy.get(gpu):
                    started.append((time.time(), gpu, gb))
                    busy[gpu] = busy.get(gpu, 0) + 1
                    return
            time.sleep(30)
    n_workers = max(1, int(ngpu)) * max(1, int(jobs_per_gpu))
    omp = os.environ.get("FORCE_OMP", str(max(1, (os.cpu_count() or n_workers) // n_workers)))
    env = {**os.environ, "OMP_NUM_THREADS": omp, "MKL_NUM_THREADS": omp}

    def worker(gpu):
        while not stop.is_set():
            try:
                label, cmd = q.get_nowait()
            except queue.Empty:
                return
            if need is not None:
                wait_for_memory(gpu, need(label))
            else:
                with lock:
                    busy[gpu] = busy.get(gpu, 0) + 1
            cmd = list(cmd) + ["--gpu", str(gpu)]
            with lock:
                print(f"\n>>> [gpu{gpu}] {label}\n  CMD: " + " ".join(shlex.quote(c) for c in cmd), flush=True)
            try:
                p = subprocess.Popen(cmd, env=env)
            except OSError as e:                        # the job is recorded, the worker keeps going
                with lock:
                    print(f"  [WARN] [gpu{gpu}] launch failed for {label}: {e!r}", flush=True)
                    failed.append(label)
                    busy[gpu] -= 1
                continue
            with lock:
                live.add(p)
            if stop.is_set():                           # Ctrl+C came while launching
                p.terminate()
            ret = p.wait()
            with lock:
                live.discard(p)
                busy[gpu] -= 1
                if ret != 0 and not stop.is_set():
                    print(f"  [WARN] [gpu{gpu}] worker returned {ret} for: {label}", flush=True)
                    failed.append(label)

    threads = [threading.Thread(target=worker, args=(base_gpu + i % max(1, int(ngpu)),), daemon=True)
               for i in range(n_workers)]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):       # join with a timeout so Ctrl+C is caught at once
            for t in threads:
                t.join(timeout=0.2)
    except KeyboardInterrupt:
        stop.set()
        with lock:
            for p in live:
                p.terminate()
        print("\n[interrupted] running workers killed; finished runs are in the CSV - re-run to resume.",
              file=sys.stderr)
        raise
    return failed
