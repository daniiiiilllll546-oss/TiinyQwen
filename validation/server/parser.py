from stress import chat,messages,port,host,env,model
import http.client,json,subprocess,time,tempfile
with tempfile.TemporaryFile() as logs:
    server=subprocess.Popen(["build/asan/replay","--session",model,"--port",str(port)],stderr=logs,env=env)
    try:
        for i in range(500):
            if logs.tell():break
            time.sleep(.01)
        for route in (chat,messages):
            for prompt,effort,expected in (("normal","medium","work"),("immediate","high",""),("code","low","```<think></think>```"),("normal","off",""),("normal",False,"")):
                c=http.client.HTTPConnection(host,port,timeout=10)
                c.request("POST",route,json.dumps(dict(stream=True,reasoning_effort=effort,messages=[dict(role="user",content=prompt)])),{"Content-Type":"application/json"})
                r=c.getresponse()
                assert r.status==200
                thoughts=[];text=[]
                for line in r:
                    if not line.startswith(b"data: ") or line.strip()==b"data: [DONE]":continue
                    event=json.loads(line[6:])
                    if route==chat:
                        delta=event["choices"][0]["delta"]
                        if "reasoning_content" in delta:thoughts.append(delta["reasoning_content"])
                        if "content" in delta:text.append(delta["content"])
                    elif event["type"]=="content_block_delta":
                        delta=event["delta"]
                        if delta["type"]=="thinking_delta":thoughts.append(delta["thinking"])
                        else:text.append(delta["text"])
                c.close()
                assert all(thoughts) and "".join(thoughts)==expected and "".join(text)=="answer",(thoughts,text)
            print(route,"HTTP 200 normal, immediate close, literal tags, medium/off/false PASS")
    finally:
        server.terminate()
        status=server.wait(timeout=10)
        logs.seek(0)
        log=logs.read()
        if status:print(log)
        assert not status and b"runtime error" not in log and b"ERROR:" not in log
print("Qwen4 token replay SSE PASS")
