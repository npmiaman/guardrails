import sys, os, glob, json, numpy as np
sys.path.insert(0,'train')
import feats
R="data/crime"
os.makedirs(R+"/feats",exist_ok=True)
m,d=feats.load_backbone()
meta=[]
n=0
for p in sorted(glob.glob(R+"/raw_rwf/RWF-2000 Sliced/*/*/*.avi")):
    p=p.replace(os.sep,"/"); parts=p.split("/"); split=parts[-3]; cls=parts[-2]; name=os.path.basename(p)[:-4]
    vid=f"rwf_{split}_{cls}_{name}"
    o=f"{R}/feats/{vid}.npy"
    grp=name.rsplit("_",1)[0]
    meta.append(dict(id=vid,source="rwf",split=split,label="fight" if cls=="Fight" else "normal",group="rwf_"+grp,orig=cls))
    if os.path.exists(o): continue
    fr=feats.read_frames(p)
    if len(fr)<4: continue
    np.save(o,feats.embed(fr,m,d)); n+=1
print("new",n,"total",len(meta))
json.dump(meta,open(R+"/meta_rwf.json","w",encoding="utf-8"))
