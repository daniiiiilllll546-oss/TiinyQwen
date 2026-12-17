#!/usr/bin/env bash
set -euo pipefail
export HOUMO_SDK_PATH="${HOUMO_SDK_PATH:-/data/houmo-drv-xh2_v1.4.1}"
export TCIM_BACKEND=Xh2HalBackend
export LD_LIBRARY_PATH="$HOUMO_SDK_PATH/hal/lib${TCIM_RUNTIME_PATH:+:$TCIM_RUNTIME_PATH/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python3 - "$@" <<'PY'
import argparse, csv, ctypes, glob, json, os, platform, shutil, subprocess, threading, time, urllib.parse, urllib.request
from pathlib import Path
from collections import defaultdict
p=argparse.ArgumentParser()
p.add_argument('--dry-run',action='store_true')
p.add_argument('--baseline-url')
p.add_argument('--model',default='Qwen4-35B-A3B')
p.add_argument('--bin',type=Path,default=Path('build/release'))
p.add_argument('--out',type=Path,default=Path('tiiny-'+time.strftime('%Y%m%d-%H%M%S')))
a=p.parse_args()
if a.baseline_url:
    url=urllib.parse.urlsplit(a.baseline_url)
    if url.hostname not in ('127.0.0.1','localhost','::1') or url.scheme!='http':p.error('expected local HTTP endpoint')
cores=sorted(os.sched_getaffinity(0))
big=[];little=[]
for i in cores:
    f=Path('/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq'%i)
    if f.exists():(big if int(f.read_text())>=2200000 else little).append(i)
sdk=Path(os.environ['HOUMO_SDK_PATH'])
smi=shutil.which('hm_smi') or next((str(x) for x in sdk.glob('**/hm_smi') if os.access(x,os.X_OK)),None)
libc=ctypes.CDLL(None,use_errno=True)
ring=libc.syscall(425,2,ctypes.create_string_buffer(256)) if platform.machine() in ('aarch64','x86_64') else -1
if ring>=0:os.close(ring)
print(platform.machine(),'allowed',cores,'big',big,'little',little,'io_uring',ring>=0,'errno',ctypes.get_errno() if ring<0 else 0)
print('devices',glob.glob('/dev/xh2a*'),'SDK',sdk,sdk.is_dir(),'hm_smi',smi)
if not a.dry_run:
    if platform.machine()=='aarch64' and len(big)!=8:p.error('A720 group not identified')
    a.out.mkdir(parents=True,exist_ok=False)
big=big or cores
def mask(c):return ','.join(map(str,c))
measurements=defaultdict(list)
stop=threading.Event()
def monitor():
    with (a.out/'hm_smi.log').open('w') as f:
        while not stop.is_set():
            print(time.time(),file=f,flush=True)
            try:subprocess.run([smi],stdout=f,stderr=f,timeout=5)
            except subprocess.TimeoutExpired:print('timeout',file=f)
            stop.wait(1)
def bench(label,exe,cpus,*args,**env):
    file=a.out/(label+'.csv')
    cmd=['taskset','-c',mask(cpus),str((a.bin/exe).resolve()),*[str(x) for x in args]]
    print(label,' '.join(cmd))
    if a.dry_run:return
    opts=dict(os.environ,SAMPLES=str(file))
    if Path('/data').is_dir() and os.access('/data',os.W_OK):opts['TMPDIR']='/data'
    opts.update(env)
    with (a.out/(label+'.log')).open('w') as log:
        subprocess.run(cmd,env=opts,stdout=log,stderr=subprocess.STDOUT,check=True)
    with file.open() as f:
        for r in csv.DictReader(f):
            measurements[label+' '+r.get('name','')].append(int(r.get('ns') or r['derive_plus_gather_ns'])/1e6)
thread=None
if smi and not a.dry_run:
    thread=threading.Thread(target=monitor);thread.start()
try:
    bench('big','audit-host',big)
    bench('all','audit-host',cores,TAIL_ONLY='1',BENCH_INHERIT_MASK='1')
    bench('hc','audit-hc',big,a.out/'hc.csv')
    for mode in ['mmap','q4','q8','iq4']+(['uring'] if ring>=0 else []):
        bench(mode,'audit-ple',cores,101,a.out/(mode+'.csv'),mode)
    if a.baseline_url:
        endpoint=a.baseline_url.rstrip('/').removesuffix('/v1')+'/v1/chat/completions'
        for n in (1500,12000,47000,146000):
            print('baseline',endpoint,n)
            if a.dry_run:continue
            body=dict(model=a.model,messages=[dict(role='user',content=' x'*n+' Summarize.')],temperature=0,max_tokens=128)
            req=urllib.request.Request(endpoint,json.dumps(body).encode(),{'Content-Type':'application/json'})
            t=time.perf_counter()
            with urllib.request.urlopen(req,timeout=1800) as response:data=json.load(response)
            ms=(time.perf_counter()-t)*1000
            usage=data.get('usage',{})
            label=f"baseline target {n} actual {usage.get('prompt_tokens','unknown')} completion {usage.get('completion_tokens','unknown')}"
            measurements[label].append(ms)
finally:
    stop.set()
    if thread:thread.join()
if a.dry_run:
    print('dry-run PASS')
else:
    lines=['| Test | n | Median ms | p99 ms |','|---|---:|---:|---:|']
    with (a.out/'raw.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['name','sample','ms'])
        for name,v in measurements.items():
            w.writerows((name,i,t) for i,t in enumerate(v))
            s=sorted(v)
            lines.append(f'| {name} | {len(v)} | {s[(len(s)-1)//2]:.6f} | {s[(99*len(s)-1)//100]:.6f} |')
    text='\n'.join(lines)+'\n'
    (a.out/'comparison.md').write_text(text);print(text)
PY
