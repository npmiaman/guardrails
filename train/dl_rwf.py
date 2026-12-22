import subprocess, os, urllib.request, urllib.parse, time
from concurrent.futures import ThreadPoolExecutor
root="data/crime/raw_rwf"
files=[l.strip() for l in open("train/rwf_files.txt",encoding="utf-8")]
def get(f):
    o=os.path.join(root,f[len("data/"):]); 
    if os.path.exists(o) and os.path.getsize(o)>0: return 1
    os.makedirs(os.path.dirname(o),exist_ok=True)
    u="https://huggingface.co/datasets/A1mal/RWF-2000-Dataset/resolve/main/"+urllib.parse.quote(f)
    for k in range(6):
        try:
            subprocess.run(["curl","-sL","--fail","--max-time","120","-o",o+".part",u],check=True); os.replace(o+".part",o); return 1
        except Exception as e: time.sleep(2*(k+1))
    return 0
with ThreadPoolExecutor(4) as ex: r=list(ex.map(get,files))
print("ok",sum(r),"of",len(r))
open("data/crime/dl_done_rwf.txt","w").write("ok %d\n"%sum(r))
