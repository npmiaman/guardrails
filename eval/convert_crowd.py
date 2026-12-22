"""Re-save the published crowd person detector (YOLO26s trained on CrowdHuman, MOT17 and MOT20, Rokayya/Crowd_Tracking_yolo26s_detector,
best.pt) as plain tensors, so that the app never unpickles it. Only PyTorch, Ultralytics and container types are let through.
usage: convert_crowd.py <best.pt>      writes weights/crowd_yolo26s_safe.pt"""
import pickle, sys, types
import torch

OK = {("collections", "OrderedDict"), ("collections", "defaultdict"), ("__builtin__", "set"), ("builtins", "set"), ("builtins", "dict"), ("ultralytics.utils", "IterableSimpleNamespace")}
class Safe(pickle.Unpickler):
    def find_class(self, mod, name):
        if (mod, name) in OK or mod.startswith(("torch.nn.modules.", "ultralytics.nn.", "ultralytics.utils.loss", "ultralytics.utils.tal")) or \
           (mod == "torch._utils" and name.startswith("_rebuild_")) or (mod == "torch" and (name.endswith("Storage") or name in ("Size", "device", "dtype"))):
            return super().find_class(mod, name)
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")


mod = types.ModuleType("safe_pickle"); mod.Unpickler = Safe; mod.load = lambda f, **k: Safe(f, **k).load()
d = torch.load(sys.argv[1], map_location="cpu", pickle_module=mod, weights_only=False)
net = (d.get("ema") or d["model"]).float()
print("classes", list(net.names.values()), "end2end", getattr(net, "end2end", None), "yaml", net.yaml.get("yaml_file"), "scale", net.yaml.get("scale"))
torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, "weights/crowd_yolo26s_safe.pt")
