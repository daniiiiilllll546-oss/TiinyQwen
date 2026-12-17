"""Loopback-only SSE protocol, backlog and sanitizer audit for the byte demo."""
import concurrent.futures as cf
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
from collections import Counter

chat = "/v1/chat/completions"
messages = "/v1/messages"
prompts = {"A": "What is TiinyQwen?", "B": "What is the next step?"}
here = Path(__file__).parent
exe = "build/asan/tiinyqwen-serve"
model = "examples/byte-demo.json"
host = "127.0.0.1"
with socket.socket() as test:
    test.bind((host, 0))
    endpoint = test.getsockname()
port = endpoint[1]
env = dict(os.environ, 
           ASAN_OPTIONS="detect_leaks=1:halt_on_error=1:abort_on_error=1",
           UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1", LSAN_OPTIONS="exitcode=23")
all_results = []

def request(path, label):
    body = json.dumps(dict(model="tiinyqwen-byte", stream=True, temperature=0,
                           messages=[dict(role="user",content=prompts[label])],
                           max_tokens=96)).encode()
    return (f"POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n").encode() + body

def receive(sock, i, path, label):
    sock.settimeout(120)
    r = http.client.HTTPResponse(sock)
    r.begin()
    row = dict(client=i, path=path, prefix=label, status=r.status, retry_after=r.getheader("Retry-After"))
    if r.status != 200:
        assert r.status==429 and int(row["retry_after"])>=1
        doc=json.loads(r.read())
        assert doc["error"]["type"]=="rate_limit_error"
        if path==messages: assert doc["type"]=="error"
        else: assert doc["error"]["code"]=="rate_limit_exceeded"
        row["error"]=doc
        return row
    assert r.getheader("Content-Type").startswith("text/event-stream")
    row["hit"]=int(r.getheader("X-Tiiny-Prefix-Hit"))
    row["wait_ms"]=int(r.getheader("X-Tiiny-Queue-Wait-Ms"))
    assert row["hit"] in (0,1) and row["wait_ms"]>=0
    lines = [line[6:].strip() for line in r if line.startswith(b'data: ')]
    assert lines
    if path == chat:
        assert lines[-1] == b"[DONE]"
        data = [json.loads(d) for d in lines[:-1]]
        uid = data[0]["id"]
        assert all(m["id"] == uid for m in data)
        assert data[-1]["choices"][0]["finish_reason"] in ("stop", "length")
        text = "".join(m["choices"][0]["delta"].get("content","") for m in data)
    else:
        data = [json.loads(d) for d in lines]
        assert data[0]["type"] == "message_start" and data[-1]["type"] == "message_stop"
        uid = data[0]["message"]["id"]
        text = "".join(m["delta"]["text"] for m in data if m["type"]=="content_block_delta")
    assert text and len(text.encode()) <= 96
    row.update(serial=int(uid.rsplit("-",1)[-1].rsplit("_",1)[-1]), events=len(data), text=text)
    return row

def summarize(tag, rows):
    rows.sort(key=lambda r:r.get("serial",10**6))
    for row in rows:
        row['batch'] = tag
    order = " ".join(f"{r['serial']}{r['prefix']}/{r['client']}" for r in rows if "serial" in r)
    print(tag, "attempts", len(rows), "statuses", dict(Counter(r['status'] for r in rows)))
    print("  serial+prompt/client:",order)
    print("  hit/wait_ms:", " ".join(f"{r['hit']}/{r['wait_ms']}" for r in rows if "hit" in r))
    all_results.extend(rows)

def wave(tag, routes):
    barrier = threading.Barrier(len(routes),timeout=10)
    def client(i):
        route = routes[i]
        label = "ABBA"[i % 4]
        try:
            conn=socket.create_connection(endpoint,timeout=.75)
        except TimeoutError:
            barrier.wait()
            return dict(client=i,path=route,prefix=label,status="connect_timeout")
        with conn as sock:
            data=request(route,label)
            if tag=="backlog" and i==0:
                sock.sendall(data[:-1])
                barrier.wait()
                time.sleep(.05)
                sock.sendall(data[-1:])
            else:
                barrier.wait()
                sock.sendall(data)
            return receive(sock,i,route,label)
    with cf.ThreadPoolExecutor(len(routes)) as pool:
        summarize(tag,list(pool.map(client,range(len(routes)))))

def main():
    print("ASAN_OPTIONS="+env["ASAN_OPTIONS"],"UBSAN_OPTIONS="+env["UBSAN_OPTIONS"])
    print("Prompt labels",prompts)
    print("Service order from response IDs, hit and wait from SSE headers")
    print("mixed clients 0..7 use chat, 8..15 use messages; backlog clients even chat, odd messages")
    log = here / "server.stderr"
    with log.open("wb") as err:
        server = subprocess.Popen([exe,"--model",model,"--host",host,"--port",str(port),"--max-queue","16"],env=env,stderr=err)
        try:
            for _ in range(500):
                if b"listening" in log.read_bytes():break
                assert server.poll() is None
                time.sleep(.01)
            wave(chat,[chat]*8)
            wave(messages,[messages]*8)
            wave("mixed",[chat]*8+[messages]*8)
            print("backlog probe: 1 partial POST + 24 synchronized requests, max_queue=16")
            wave("backlog",[messages if i%2 else chat for i in range(25)])
            print("alive after load",server.poll() is None)
            server.terminate()
            code=server.wait(timeout=30)
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=5)
            print(log.read_text(),end="")
    print("server return code",code)
    (here/"requests.json").write_text(json.dumps(all_results,indent=2)+"\n")
    served = [r for r in all_results if r['status']==200]
    print("total attempts",len(all_results),"valid streams",len(served),"by path",dict(Counter(r['path'] for r in served)))
    print("HTTP 429",sum(r["status"]==429 for r in all_results),
          "Retry-After headers",sum(r.get("retry_after") is not None for r in all_results))
    assert code==0
    timeouts=sum(r['status']=='connect_timeout' for r in all_results)
    hits=sum(r["hit"] for r in served)
    print("connect_timeout",timeouts,"prefix_hits",hits,"of",len(served))
    assert len(all_results)==57 and timeouts==0
    assert all(r["status"]==200 for r in all_results[:32])
    rejected=[r for r in all_results if r["status"]==429]
    assert rejected and all(int(r["retry_after"])>=1 for r in rejected)
    skips=[int(s) for s in re.findall(r"promotions=(\d+)",log.read_text())]
    assert len(skips)==len(served) and max(skips)<=4 and max(skips)>0
    print("Maximum consecutive promotions",max(skips))
    print("429 payloads verified",dict(Counter(r['path'] for r in rejected)))
    assert hits>0 and f"prefix_hits={hits} " in log.read_text()
    assert all(r["hit"]==int(i>0 and r["prefix"]==served[i-1]["prefix"]) for i,r in enumerate(served))
    assert any(len(set(r["prefix"] for r in served[i:i+4]))==1 for i in range(len(served)-3))
    assert not any(w in log.read_text() for w in ("runtime error:", "ERROR:", "SUMMARY:", "DEADLYSIGNAL"))
    assert len(set(r['serial'] for r in served))==len(served)
    for label in prompts:
        assert len(set(r["text"] for r in served if r["prefix"]==label))==1
    print("crashes=0 ASan/UBSan diagnostics=0 LSan detected leaks=0")
if __name__=="__main__":
    main()
