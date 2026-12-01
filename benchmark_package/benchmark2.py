#!/usr/bin/env python3
"""Reproducible pWord2Vec single-thread/OpenMP benchmark with host/VM metadata."""
from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, json, os, platform, random, re, shlex, shutil, socket, subprocess, sys, time
from pathlib import Path
from typing import Sequence

CSV_FIELDS = [
    "timestamp", "run_id", "repeat", "threads", "mode", "elapsed_seconds",
    "estimated_tokens_per_run", "estimated_tokens_per_second", "train_file",
    "train_file_bytes", "iterations", "vector_size", "window", "negative",
    "sample", "min_count", "batch_size", "disk_streaming", "command"
]

def cmd_output(command: Sequence[str], timeout: int = 8) -> str | None:
    try:
        p = subprocess.run(list(command), capture_output=True, text=True, timeout=timeout, check=False)
        if p.returncode == 0:
            return (p.stdout or p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None

def read_first_match(path: Path, pattern: str) -> str | None:
    try:
        rx = re.compile(pattern)
        for line in path.read_text(errors="replace").splitlines():
            m = rx.match(line)
            if m:
                return m.group(1).strip()
    except OSError:
        pass
    return None

def get_cpu_info() -> dict:
    cpuinfo = Path('/proc/cpuinfo')
    model = read_first_match(cpuinfo, r'^(?:model name|Hardware)\s*:\s*(.+)$')
    lscpu = cmd_output(['lscpu'])
    parsed = {}
    if lscpu:
        for line in lscpu.splitlines():
            if ':' in line:
                k, v = line.split(':', 1)
                parsed[k.strip()] = v.strip()
    model = model or parsed.get('Model name') or platform.processor() or 'Unknown (not exposed to guest)'
    def int_field(*keys):
        for key in keys:
            try: return int(parsed[key].split()[0])
            except (KeyError, ValueError, IndexError): pass
        return None
    flags = read_first_match(cpuinfo, r'^(?:flags|Features)\s*:\s*(.+)$')
    affinity = None
    try: affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError): pass
    governor = None
    for p in Path('/sys/devices/system/cpu').glob('cpu[0-9]*/cpufreq/scaling_governor'):
        try:
            governor = p.read_text().strip(); break
        except OSError: pass
    return {
        'model_name_guest_visible': model,
        'architecture': platform.machine(),
        'sockets': int_field('Socket(s)'),
        'cores_per_socket': int_field('Core(s) per socket'),
        'physical_cores_visible': int_field('Core(s)'),
        'threads_per_core': int_field('Thread(s) per core'),
        'logical_cpus_visible': os.cpu_count(),
        'cpus_allowed_by_affinity': affinity,
        'max_mhz_reported': parsed.get('CPU max MHz'),
        'min_mhz_reported': parsed.get('CPU min MHz'),
        'virtualization_vendor': parsed.get('Virtualization'),
        'hypervisor_vendor': parsed.get('Hypervisor vendor'),
        'cpu_flags': flags,
        'frequency_governor': governor,
        'lscpu_summary': parsed,
    }

def get_memory_info() -> dict:
    values = {}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            k, v = line.split(':', 1)
            if k in {'MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'}:
                values[k] = int(v.strip().split()[0]) * 1024
    except (OSError, ValueError): pass
    # cgroup v2 limits can be lower than the VM's reported RAM/CPU.
    cgroup = {}
    for key, p in [('memory_max', Path('/sys/fs/cgroup/memory.max')), ('cpu_max', Path('/sys/fs/cgroup/cpu.max'))]:
        try: cgroup[key] = p.read_text().strip()
        except OSError: pass
    return {'bytes': values, 'cgroup_limits': cgroup}

def get_os_info() -> dict:
    release = {}
    try:
        for line in Path('/etc/os-release').read_text().splitlines():
            if '=' in line:
                k, v = line.split('=', 1); release[k] = v.strip().strip('"')
    except OSError: pass
    return {
        'name': release.get('PRETTY_NAME', platform.platform()),
        'id': release.get('ID'), 'version_id': release.get('VERSION_ID'),
        'kernel': platform.release(), 'platform': platform.platform(),
        'architecture': platform.machine(),
    }

def get_system_metadata() -> dict:
    virt = cmd_output(['systemd-detect-virt']) or 'unknown'
    return {
        'captured_at': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'hostname': socket.gethostname(), 'virtualization': virt,
        'os': get_os_info(), 'cpu': get_cpu_info(), 'memory': get_memory_info(),
        'python': sys.version.split()[0],
    }

def parse_threads(value: str) -> list[int]:
    try: values = [int(x.strip()) for x in value.split(',') if x.strip()]
    except ValueError as e: raise argparse.ArgumentTypeError('Threads must be comma-separated positive integers') from e
    if not values or any(x < 1 for x in values): raise argparse.ArgumentTypeError('Provide positive thread counts')
    if 1 not in values: values.insert(0, 1)
    return list(dict.fromkeys(values))

def count_vocab_tokens(path: Path) -> int:
    total = 0
    with path.open(encoding='utf-8', errors='replace') as f:
        for n, line in enumerate(f, 1):
            parts = line.rsplit(maxsplit=1)
            if len(parts) == 2:
                try: total += int(parts[1])
                except ValueError as e: raise ValueError(f'Invalid vocabulary count at line {n}: {line.rstrip()}') from e
    if total <= 0: raise ValueError(f'No token counts found in {path}')
    return total

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def run(command: Sequence[str], log_path: Path, cwd: Path, env: dict[str, str]) -> float:
    start = time.perf_counter()
    with log_path.open('w', encoding='utf-8', errors='replace') as log:
        p = subprocess.run(list(command), cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    elapsed = time.perf_counter() - start
    if p.returncode:
        try: tail = '\n'.join(log_path.read_text(errors='replace').splitlines()[-30:])
        except OSError: tail = ''
        raise RuntimeError(f'Command failed ({p.returncode}): {shlex.join(command)}\nLog: {log_path}\n{tail}')
    return elapsed

def main() -> int:
    ap = argparse.ArgumentParser(description='Benchmark pWord2Vec across OpenMP thread counts and record VM hardware metadata.')
    ap.add_argument('--binary', required=True); ap.add_argument('--train', required=True)
    ap.add_argument('--threads', type=parse_threads, default=parse_threads('1,2,4,8'))
    ap.add_argument('--repeats', type=int, default=5); ap.add_argument('--warmups', type=int, default=1)
    ap.add_argument('--iterations', type=int, default=2); ap.add_argument('--size', type=int, default=100)
    ap.add_argument('--window', type=int, default=5); ap.add_argument('--negative', type=int, default=5)
    ap.add_argument('--sample', default='1e-4'); ap.add_argument('--min-count', type=int, default=5)
    ap.add_argument('--alpha', default='0.025'); ap.add_argument('--batch-size', type=int, default=11)
    ap.add_argument('--vocab'); ap.add_argument('--output-dir', default='benchmark_results')
    ap.add_argument('--seed', type=int, default=20261201); ap.add_argument('--no-shuffle', action='store_true')
    ap.add_argument('--disk', action='store_true'); ap.add_argument('--rebuild-vocab', action='store_true')
    ap.add_argument('--compiler', default='icpx', help='Compiler executable used to build pWord2Vec, e.g. icpx or g++')
    ap.add_argument('--compiler-flags', default='-O3 -qopenmp -qmkl=sequential', help='Build flags, recorded as supplied')
    ap.add_argument('--build-command', default='', help='Optional exact build command for provenance')
    ap.add_argument('--host-cpu-model', default='', help='Physical CPU model of Windows host; not visible reliably from Ubuntu guest')
    ap.add_argument('--host-vcpu', type=int, help='Number of vCPUs assigned to this VMware guest')
    ap.add_argument('--host-memory-gib', type=float, help='RAM assigned to this VMware guest in GiB')
    ap.add_argument('--omp-proc-bind', default='close', help='OMP_PROC_BIND setting; use false to disable')
    ap.add_argument('--omp-places', default='cores', help='OMP_PLACES setting; use threads, cores, sockets or leave empty')
    a = ap.parse_args()
    if a.repeats < 1 or a.warmups < 0 or a.iterations < 1: ap.error('--repeats and --iterations must be >=1; --warmups >=0')
    if min(a.size, a.window, a.batch_size, a.min_count) < 1 or a.negative < 0: ap.error('Invalid model parameters')
    binary, train = Path(a.binary).expanduser().resolve(), Path(a.train).expanduser().resolve()
    out = Path(a.output_dir).expanduser().resolve(); logs = out / 'logs'; logs.mkdir(parents=True, exist_ok=True)
    if not binary.is_file(): ap.error(f'Binary not found: {binary}')
    if not train.is_file(): ap.error(f'Training file not found: {train}')
    vocab = Path(a.vocab).expanduser().resolve() if a.vocab else out / 'vocab.txt'
    common = ['-train', str(train), '-size', str(a.size), '-window', str(a.window), '-negative', str(a.negative), '-sample', str(a.sample), '-min-count', str(a.min_count), '-alpha', str(a.alpha), '-batch-size', str(a.batch_size), '-binary', '1', '-debug', '0']
    diskflag = ['-disk'] if a.disk else []
    env = os.environ.copy(); env.update({'OMP_DYNAMIC':'FALSE', 'MKL_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1'})
    env['OMP_PROC_BIND'] = a.omp_proc_bind
    if a.omp_places: env['OMP_PLACES'] = a.omp_places
    if a.vocab and not vocab.is_file(): ap.error(f'Vocabulary not found: {vocab}')
    if not a.vocab and (a.rebuild_vocab or not vocab.is_file()):
        print(f'[setup] generating vocabulary: {vocab}')
        cmd = [str(binary), *common, '-output', os.devnull, '-save-vocab', str(vocab), '-threads', '1', '-iter', '1', *diskflag]
        run(cmd, logs/'vocab_generation.log', Path.cwd(), env)
        if not vocab.is_file(): raise RuntimeError(f'Vocabulary not created; inspect {logs / "vocab_generation.log"}')
    token_count = count_vocab_tokens(vocab); est_tokens = token_count * a.iterations
    compiler_version = cmd_output([a.compiler, '--version']) if shutil.which(a.compiler) else None
    system = get_system_metadata()
    metadata = {
        'created_at': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'system': system,
        'vmware_host_inputs': {'physical_host_cpu_model': a.host_cpu_model or None, 'vcpus_assigned_by_user': a.host_vcpu, 'ram_gib_assigned_by_user': a.host_memory_gib},
        'binary': {'path': str(binary), 'size_bytes': binary.stat().st_size, 'sha256': sha256(binary)},
        'compiler': {'command': a.compiler, 'version': compiler_version, 'flags': a.compiler_flags, 'build_command': a.build_command or None},
        'dataset': {'path': str(train), 'size_bytes': train.stat().st_size, 'vocabulary_path': str(vocab), 'vocabulary_tokens_after_min_count': token_count, 'estimated_tokens_per_run': est_tokens},
        'experiment': {'threads': a.threads, 'repeats': a.repeats, 'warmups_per_thread_count': a.warmups, 'iterations': a.iterations, 'vector_size': a.size, 'window': a.window, 'negative': a.negative, 'sample': a.sample, 'min_count': a.min_count, 'alpha': a.alpha, 'batch_size': a.batch_size, 'disk_streaming': a.disk, 'seed_for_order_shuffle': a.seed},
        'environment': {k: env.get(k) for k in ['OMP_DYNAMIC','OMP_PROC_BIND','OMP_PLACES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},
        'measurement': {'timer':'time.perf_counter wall-clock around complete process', 'scope':'process runtime including cached-vocabulary read, model initialization, corpus loading/training and output to OS null device', 'baseline':'same OpenMP-enabled binary with -threads 1; not a separately compiled serial-only binary', 'throughput_note':'estimated token throughput = sum of vocabulary counts after min-count × iterations divided by runtime; not exact non-subsampled SGD update count'},
    }
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    csvpath = out/'results.csv'
    if csvpath.exists(): csvpath.unlink()
    print('\nBenchmark setup')
    print(f" CPU seen by guest: {system['cpu']['model_name_guest_visible']}")
    print(f" CPU visible/allowed: {system['cpu']['logical_cpus_visible']}/{system['cpu']['cpus_allowed_by_affinity']}")
    print(f" RAM visible: {system['memory']['bytes'].get('MemTotal', 0)/1024**3:.2f} GiB")
    print(f' VM type: {system["virtualization"]}; threads: {a.threads}; warmups: {a.warmups}; repeats: {a.repeats}')
    rng = random.Random(a.seed); run_id = 0
    def command_for(t: int) -> list[str]:
        return [str(binary), *common, '-output', os.devnull, '-read-vocab', str(vocab), '-threads', str(t), '-iter', str(a.iterations), *diskflag]
    # Unmeasured warmups, one per thread count, before measured randomized rounds.
    for t in a.threads:
        for w in range(1, a.warmups + 1):
            print(f'[warmup {w}/{a.warmups}] threads={t}')
            run(command_for(t), logs/f'warmup_threads_{t}_{w}.log', Path.cwd(), env)
    for repeat in range(1, a.repeats + 1):
        order = list(a.threads)
        if not a.no_shuffle: rng.shuffle(order)
        print(f'[round {repeat}/{a.repeats}] order={order}')
        for t in order:
            run_id += 1; cmd = command_for(t)
            elapsed = run(cmd, logs/f'run_{run_id:03d}_threads_{t}_repeat_{repeat}.log', Path.cwd(), env)
            row = {'timestamp':dt.datetime.now().astimezone().isoformat(timespec='seconds'), 'run_id':run_id, 'repeat':repeat, 'threads':t, 'mode':'single-thread' if t == 1 else 'openmp-parallel', 'elapsed_seconds':f'{elapsed:.6f}', 'estimated_tokens_per_run':est_tokens, 'estimated_tokens_per_second':f'{est_tokens/elapsed:.3f}' if elapsed else '0', 'train_file':str(train), 'train_file_bytes':train.stat().st_size, 'iterations':a.iterations, 'vector_size':a.size, 'window':a.window, 'negative':a.negative, 'sample':a.sample, 'min_count':a.min_count, 'batch_size':a.batch_size, 'disk_streaming':int(a.disk), 'command':shlex.join(cmd)}
            new = not csvpath.exists()
            with csvpath.open('a', newline='', encoding='utf-8') as f:
                wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                if new: wr.writeheader()
                wr.writerow(row)
            print(f' threads={t}: {elapsed:.3f}s')
    print(f'\nResults: {csvpath}\nMetadata: {out / "metadata.json"}\nNext: python3 analyze.py --input {csvpath}')
    return 0

if __name__ == '__main__':
    try: raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as e:
        print(f'ERROR: {e}', file=sys.stderr); raise SystemExit(1)

