"""Generate the portable/native release table from the audit CSV files."""
from pathlib import Path
import csv
from collections import defaultdict
root=Path(__file__).parent
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
def quant(v,places=6):
    v=sorted(v)
    n=len(v)
    assert n in (101,1001)
    return ' / '.join(f'{v[(n*q+99)//100-1]:.{places}f}' for q in (50,99))
def kernels(path):
    data=defaultdict(list)
    for r in read(path):
        ns=int(r['ns']);name=r['name'];b=int(r['bytes'])
        label=name.split('_')[0] if name.startswith(('Candidate','QSA')) else name
        if not b and name.startswith('Candidate'):
            data[label+' µs'].append(ns/1000)
        else:
            data[label+' ms'].append(ns/1e6)
            if name.startswith('HC_'):continue
            data[label+' GB/s'].append(b/ns)
            if name.endswith(('B4','B8')):
                data[label+' GFLOP/s'].append(2*640*2560*int(name[-1])/ns)
    return data
print('# TiinyQwen v2.1 host benchmark results')
print('Median / p99 by nearest rank. Each rate is computed per call before sorting. The selector has 1,001 samples and every other kernel has 101. Blank comparisons indicate new paths.\n')
print('| Projection or scan | v2 portable | v2.1 portable | v2 native | v2.1 native |')
print('|---|---:|---:|---:|---:|')
tables=[]
for m in ('release','native'):
    tables.append(kernels('v2/'+m+'.csv'))
    tables.append(kernels('host/'+m+'.csv'))
    tables[-1].update(kernels('host/hc-'+m+'.csv'))
for k in tables[1]:
    print('|',k,'|',' | '.join(quant(t[k]) if k in t else '—' for t in tables),'|')
print('\nThe 78-site benchmark uses B=1, H=2048 and reused rank-256 weights. Explicit temporary array accesses total 12,779,520 bytes for the unfused implementation and zero for the fused version. This is source-level accounting excluding common streams, parameters and cache behavior.\n')
print('| PLE format and path | v2 µs | v2.1 µs | Native µs | v2 MB/s | v2.1 MB/s | Native MB/s |')
print('|---|---:|---:|---:|---:|---:|---:|')
for mode,label in [('mmap','Q4 mapped'),('q4','Q4 direct'),('q8mmap','Q8 mapped'),('q8','Q8 direct'),('iq4mmap','IQ4 mapped'),('iq4','IQ4 direct')]:
    def ple(folder):
        p=root/folder/(mode+'.csv')
        if not p.exists():return '—','—'
        r=read(p)
        ns=[int(x['derive_plus_gather_ns']) for x in r]
        bytes_=[int(x['pread_returned_bytes']) or 128*(136 if mode.startswith('q8') else 72) for x in r]
        return quant([v/1000 for v in ns],3),quant([b*1000/t for b,t in zip(bytes_,ns)])
    a,b=ple('v2');c,d=ple('ple');e,f=ple('ple/native')
    print('|',label,'|',a,'|',c,'|',e,'|',b,'|',d,'|',f,'|')
print('\nMapped reads count packed payload for warmed sectors. Direct reads count actual aligned bytes. All figures come from the x86 host. No M50 timings were collected.')
