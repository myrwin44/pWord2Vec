#!/usr/bin/env python3
"""Analyze pWord2Vec timing data and generate a richer set of plots/reports."""
from __future__ import annotations
import argparse, csv, json, math, statistics
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path):
    with path.open('r', newline='', encoding='utf-8') as f: rows = list(csv.DictReader(f))
    if not rows: raise ValueError(f'No rows in {path}')
    required = {'threads','elapsed_seconds'}
    if not required.issubset(rows[0]): raise ValueError(f'CSV requires columns: {sorted(required)}')
    return rows

def load_json(path: Path):
    try: return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError): return {}

def g(obj, *keys, default='Not recorded'):
    for k in keys:
        if not isinstance(obj, dict) or k not in obj: return default
        obj = obj[k]
    return default if obj is None or obj == '' else obj

def human_bytes(n):
    try: n=float(n)
    except (TypeError, ValueError): return 'Not recorded'
    for unit in ['B','KiB','MiB','GiB','TiB']:
        if n < 1024 or unit == 'TiB': return f'{n:.2f} {unit}'
        n /= 1024

def main():
    ap=argparse.ArgumentParser(description='Generate speed, scaling, variability and hardware reports from pWord2Vec benchmark results.')
    ap.add_argument('--input', default='benchmark_results/results.csv'); ap.add_argument('--metadata', help='metadata.json; defaults to input directory/metadata.json')
    ap.add_argument('--output-dir'); a=ap.parse_args()
    ip=Path(a.input).expanduser().resolve(); out=Path(a.output_dir).expanduser().resolve() if a.output_dir else ip.parent; out.mkdir(parents=True,exist_ok=True)
    mp=Path(a.metadata).expanduser().resolve() if a.metadata else ip.parent/'metadata.json'
    rows=read_csv(ip); meta=load_json(mp)
    times=defaultdict(list); throughput=defaultdict(list); by_repeat=defaultdict(dict)
    for r in rows:
        t=int(r['threads']); sec=float(r['elapsed_seconds'])
        if sec <= 0: raise ValueError('elapsed_seconds must be > 0')
        times[t].append(sec)
        if r.get('estimated_tokens_per_second'): throughput[t].append(float(r['estimated_tokens_per_second']))
        by_repeat[r.get('repeat','')][t]=sec
    if 1 not in times: raise ValueError('Need -threads 1 runs as the speedup baseline')
    base=statistics.mean(times[1]); summary=[]
    for t in sorted(times):
        xs=times[t]; mean=statistics.mean(xs); med=statistics.median(xs); sd=statistics.stdev(xs) if len(xs)>1 else 0.0
        sp=base/mean; eff=sp/t; cv=sd/mean*100 if mean else 0
        tok=statistics.mean(throughput[t]) if throughput[t] else float('nan')
        summary.append({'threads':t,'runs':len(xs),'mean_seconds':mean,'median_seconds':med,'stddev_seconds':sd,'min_seconds':min(xs),'max_seconds':max(xs),'coefficient_of_variation_percent':cv,'speedup_vs_1_thread':sp,'parallel_efficiency_percent':eff*100,'runtime_reduction_percent':(1-mean/base)*100,'mean_estimated_tokens_per_second':tok})
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    # Hardware/software profile (clearly distinguish guest-visible CPU vs physical host input).
    sysmeta=meta.get('system',{}) if isinstance(meta,dict) else {}; cpu=sysmeta.get('cpu',{}); mem=sysmeta.get('memory',{}).get('bytes',{})
    host=meta.get('vmware_host_inputs',{}) if isinstance(meta,dict) else {}; exp=meta.get('experiment',{}) if isinstance(meta,dict) else {}
    compiler=meta.get('compiler',{}) if isinstance(meta,dict) else {}; binary=meta.get('binary',{}) if isinstance(meta,dict) else {}; dataset=meta.get('dataset',{}) if isinstance(meta,dict) else {}
    profile=[('# System and benchmark configuration',''),('Hostname',sysmeta.get('hostname','Not recorded')),('Virtualization',sysmeta.get('virtualization','Not recorded')),('Guest OS',g(sysmeta,'os','name')),('Kernel',g(sysmeta,'os','kernel')),('Architecture',g(sysmeta,'os','architecture')),('CPU model visible inside guest',cpu.get('model_name_guest_visible','Not recorded')),('Guest-visible sockets',cpu.get('sockets','Not recorded')),('Guest-visible physical cores',cpu.get('physical_cores_visible','Not recorded')),('Guest-visible logical CPUs',cpu.get('logical_cpus_visible','Not recorded')),('CPUs allowed by process affinity',cpu.get('cpus_allowed_by_affinity','Not recorded')),('CPU governor',cpu.get('frequency_governor','Not recorded')),('Guest RAM total',human_bytes(mem.get('MemTotal'))),('Guest RAM available at capture',human_bytes(mem.get('MemAvailable'))),('Windows host physical CPU (user supplied)',host.get('physical_host_cpu_model') or 'Not supplied'),('VM vCPU allocation (user supplied)',host.get('vcpus_assigned_by_user') or 'Not supplied'),('VM RAM allocation (user supplied)',f"{host['ram_gib_assigned_by_user']} GiB" if host.get('ram_gib_assigned_by_user') else 'Not supplied'),('Compiler',compiler.get('command','Not recorded')),('Compiler version',compiler.get('version','Not recorded')),('Compiler flags',compiler.get('flags','Not recorded')),('Build command',compiler.get('build_command') or 'Not recorded'),('Binary SHA-256',binary.get('sha256','Not recorded')),('Dataset',dataset.get('path','Not recorded')),('Dataset size',human_bytes(dataset.get('size_bytes'))),('Threads',', '.join(map(str,exp.get('threads',[]))) if exp.get('threads') else 'Not recorded'),('Warmups per thread count',exp.get('warmups_per_thread_count','Not recorded')),('Measured repeats',exp.get('repeats','Not recorded')),('Iterations',exp.get('iterations','Not recorded')),('Vector size',exp.get('vector_size','Not recorded')),('Window',exp.get('window','Not recorded')),('Negative samples',exp.get('negative','Not recorded')),('Batch size',exp.get('batch_size','Not recorded')),('Disk streaming',exp.get('disk_streaming','Not recorded'))]
    hw_lines=['# Hardware and experiment configuration','', '| Item | Recorded value |','|---|---|']+[f'| {k} | {str(v).replace("|", "\\|")} |' for k,v in profile]
    (out/'system_profile.md').write_text('\n'.join(hw_lines)+'\n',encoding='utf-8')
    # Report
    best=min(summary,key=lambda x:x['mean_seconds'])
    lines=['# pWord2Vec performance benchmark','',f'- Raw samples: `{ip.name}` ({len(rows)} measured runs).',f'- Thread configurations: {", ".join(str(x["threads"]) for x in summary)}.',f'- Baseline: mean runtime at 1 thread = **{base:.3f} s**.','', '## Results','', '| Threads | Runs | Mean (s) | Median (s) | SD (s) | CV (%) | Speedup | Efficiency (%) | Reduction (%) | Est. tokens/s |','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        lines.append(f"| {s['threads']} | {s['runs']} | {s['mean_seconds']:.3f} | {s['median_seconds']:.3f} | {s['stddev_seconds']:.3f} | {s['coefficient_of_variation_percent']:.2f} | {s['speedup_vs_1_thread']:.2f}x | {s['parallel_efficiency_percent']:.1f} | {s['runtime_reduction_percent']:.1f} | {s['mean_estimated_tokens_per_second']:,.0f} |")
    lines += ['', '## Initial interpretation','',f"- Fastest tested point: **{best['threads']} threads**, mean runtime **{best['mean_seconds']:.3f} s**.",f"- Speedup at that point: **{best['speedup_vs_1_thread']:.2f}x**; parallel efficiency: **{best['parallel_efficiency_percent']:.1f}%**.",f"- Runtime coefficient of variation for the fastest point: **{best['coefficient_of_variation_percent']:.2f}%**.",'- A low efficiency at higher thread counts can indicate synchronization/contention, memory-bandwidth limits, oversubscription, or a workload too small to amortize parallel overhead; runtime plots alone do not identify which cause applies.','- The CPU model detected inside a VM is the guest-visible virtual CPU description, not necessarily the exact physical processor installed in the Windows host.','', '## Measurement caveats','', '- `-threads 1` is the one-thread configuration of the same OpenMP-enabled binary, not a separately compiled serial-only binary.', '- Wall-clock timing covers the complete process, not only the SGD kernel.', '- Throughput is estimated from vocabulary counts × iterations; it is not an exact count of tokens surviving subsampling or SGD updates.', '- For a defensible comparison, use the same binary, compiler flags, dataset, hyperparameters, VM vCPU/RAM allocation, OMP settings and host power profile across all runs.', '- Compare means together with standard deviation/CV and the individual-run plots. A single fastest run is not a reliable estimate.','', '## Hardware/configuration','', 'See `system_profile.md` for the collected guest CPU, RAM, OS, virtualization, compiler, binary hash and experiment settings.','', '## Generated figures','', '- `runtime_mean_sd.png`: mean runtime with standard-deviation error bars.','- `runtime_boxplot.png`: runtime distribution per thread count.','- `runtime_per_run.png`: each measured sample, grouped by repeat.','- `speedup.png`: measured speedup vs ideal linear scaling.','- `efficiency.png`: parallel efficiency vs thread count.','- `throughput.png`: estimated tokens per second.','- `runtime_reduction.png`: percentage runtime reduction vs one thread.','- `variability_cv.png`: coefficient of variation by thread count.','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('Matplotlib not installed; CSV/report generated, plots skipped. Install: python3 -m pip install matplotlib')
        print(f'Summary: {out / "summary.csv"}\nReport: {out / "report.md"}')
        return 0
    x=[s['threads'] for s in summary]
    # 1) Average runtime with SD error bars
    plt.figure(figsize=(8,5)); plt.errorbar(x,[s['mean_seconds'] for s in summary],yerr=[s['stddev_seconds'] for s in summary],marker='o',capsize=5); plt.xlabel('OpenMP threads'); plt.ylabel('Wall-clock time (s)'); plt.title('Mean runtime ± standard deviation'); plt.xticks(x); plt.grid(True,alpha=.3); plt.tight_layout(); plt.savefig(out/'runtime_mean_sd.png',dpi=180); plt.close()
    # 2) Distribution box plot
    plt.figure(figsize=(8,5)); plt.boxplot([times[t] for t in x],tick_labels=[str(t) for t in x],showmeans=True); plt.xlabel('OpenMP threads'); plt.ylabel('Wall-clock time (s)'); plt.title('Runtime distribution by thread count'); plt.grid(True,axis='y',alpha=.3); plt.tight_layout(); plt.savefig(out/'runtime_boxplot.png',dpi=180); plt.close()
    # 3) Raw per-run observations
    plt.figure(figsize=(8,5))
    for t in x:
        ys=times[t]; plt.scatter([t]*len(ys),ys,label=f'{t} thread(s)')
    plt.xlabel('OpenMP threads'); plt.ylabel('Wall-clock time (s)'); plt.title('Individual benchmark runs'); plt.xticks(x); plt.grid(True,alpha=.3); plt.tight_layout(); plt.savefig(out/'runtime_per_run.png',dpi=180); plt.close()
    # 4) Speedup vs ideal
    sp=[s['speedup_vs_1_thread'] for s in summary]; plt.figure(figsize=(8,5)); plt.plot(x,sp,marker='o',label='Measured'); plt.plot(x,x,linestyle='--',label='Ideal linear'); plt.xlabel('OpenMP threads'); plt.ylabel('Speedup'); plt.title('Parallel speedup'); plt.xticks(x); plt.grid(True,alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(out/'speedup.png',dpi=180); plt.close()
    # 5) Parallel efficiency
    eff=[s['parallel_efficiency_percent'] for s in summary]; plt.figure(figsize=(8,5)); plt.plot(x,eff,marker='o'); plt.axhline(100,linestyle='--'); plt.xlabel('OpenMP threads'); plt.ylabel('Efficiency (%)'); plt.title('Parallel efficiency'); plt.xticks(x); plt.grid(True,alpha=.3); plt.tight_layout(); plt.savefig(out/'efficiency.png',dpi=180); plt.close()
    # 6) Estimated throughput
    thr=[s['mean_estimated_tokens_per_second'] for s in summary]; plt.figure(figsize=(8,5)); plt.plot(x,thr,marker='o'); plt.xlabel('OpenMP threads'); plt.ylabel('Estimated tokens/s'); plt.title('Estimated training throughput'); plt.xticks(x); plt.grid(True,alpha=.3); plt.tight_layout(); plt.savefig(out/'throughput.png',dpi=180); plt.close()
    # 7) Runtime reduction
    red=[s['runtime_reduction_percent'] for s in summary]; plt.figure(figsize=(8,5)); plt.bar([str(i) for i in x],red); plt.xlabel('OpenMP threads'); plt.ylabel('Runtime reduction vs 1 thread (%)'); plt.title('Runtime reduction'); plt.grid(True,axis='y',alpha=.3); plt.tight_layout(); plt.savefig(out/'runtime_reduction.png',dpi=180); plt.close()
    # 8) Run-to-run coefficient of variation
    cv=[s['coefficient_of_variation_percent'] for s in summary]; plt.figure(figsize=(8,5)); plt.plot(x,cv,marker='o'); plt.xlabel('OpenMP threads'); plt.ylabel('Coefficient of variation (%)'); plt.title('Run-to-run variability'); plt.xticks(x); plt.grid(True,alpha=.3); plt.tight_layout(); plt.savefig(out/'variability_cv.png',dpi=180); plt.close()
    print('Plots saved: runtime_mean_sd.png, runtime_boxplot.png, runtime_per_run.png, speedup.png, efficiency.png, throughput.png, runtime_reduction.png, variability_cv.png')
    print(f'Summary: {out / "summary.csv"}\nReport: {out / "report.md"}\nSystem profile: {out / "system_profile.md"}')
    return 0
if __name__=='__main__':
    try: raise SystemExit(main())
    except (OSError,ValueError,KeyError) as e: raise SystemExit(f'ERROR: {e}')

