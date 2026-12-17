"""Recompute v2.1 gates from unrounded, independently sorted samples."""
import csv
from collections import defaultdict
from pathlib import Path
if not __debug__:raise RuntimeError('Assertions required')
root=Path(__file__).parent
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
def grouped(name):
    result=defaultdict(list)
    for r in read(name):result[r['name']].append(int(r['ns']))
    return result
def quant(v,p=50):
    a=sorted(v)
    assert len(a) in (101,1001) and min(a)>0
    return a[(p*len(a)+99)//100-1]
def pair(v):
    return '/'.join(f'{quant(v,p):.6f}' for p in (50,99))
def timing(v,unit=1e6):return pair([x/unit for x in v])
failed=[]
def gate(ok,what):
    print(what,'PASS' if ok else 'FAIL')
    if not ok:failed.append(what)
scan={}
for mode in ('release','native'):
    print(mode,'latency median/p99 ms (selector us), packed GB/s median/p99')
    old=grouped('v2/'+mode+'.csv')
    data=grouped('host/'+mode+'.csv')
    assert len(data)==8
    for key,v in data.items():
        sel=key.startswith('Candidate')
        assert len(v)==(1001 if sel else 101)
        size=0 if sel else 83886080 if key.startswith('QSA') else {'Q2':460800,'Q4':921600,'Q8':1740800}[key[:2]]
        def show(t):
            if not t:return 'new'
            return timing(t,1000 if sel else 1e6)+('' if sel else ' '+pair([size/x for x in t]))
        print(key,show(old[key]),'->',show(v))
        if key.startswith('QSA'):scan[mode]=quant(v)
    for kind in ('Q2_0_routed','Q4_0_shared','Q8_0_shared'):
        times=[data[kind+'_B'+str(b)] for b in (4,8)]
        rates=[[2*640*2560*b/x for x in t] for t,b in zip(times,(4,8))]
        ratio=quant(times[1])/quant(times[0])
        gate(ratio<1.6 and quant(rates[1])>quant(rates[0]),f'{kind} B8/B4={ratio:.6f} GFLOP/s {pair(rates[0])} -> {pair(rates[1])}')
    for name,v in grouped('host/hc-'+mode+'.csv').items():
        assert len(v)==101
        print(name,'78 sites ms',timing(v),'logical intermediate bytes',0 if name=='HC_fused' else 78*8192*4*5)
gate(scan['native']<min(67800000,scan['release']),'QSA native < portable and 67.8 ms')
for mode in ('mmap','q4','q8mmap','q8','iq4mmap','iq4'):
    def ple(directory):
        if not (root/directory/(mode+'.csv')).exists():return 'new'
        rows=read(directory+'/'+mode+'.csv')
        assert len(rows)==101
        ns=[];rates=[]
        for r in rows:
            ram=mode.endswith('mmap')
            assert int(r['pread_count'])==(0 if ram else 128)
            assert int(r['proc_read_bytes'])==int(r['pread_returned_bytes'])
            ns.append(int(r['derive_plus_gather_ns']))
            size=128*(136 if mode.startswith('q8') else 72) if ram else int(r['pread_returned_bytes'])
            rates.append(size*1000/ns[-1])
        return timing(ns,1e3)+' '+pair(rates)
    print(mode,'us MB/s',ple('v2'),'->',ple('ple'),'native',ple('ple/native'))
if failed:raise SystemExit('Failed: '+str(failed))
print('Host performance gates PASS')
