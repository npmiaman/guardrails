"""Re-save IISc's published UVH-26 YOLO11-S checkpoint as plain tensors, so that the app never unpickles it.

The file must match the checksum in get_weights.sh. Only PyTorch, Ultralytics and container types are let through."""
import collections, pickle, types
import torch

OK = {("collections", "OrderedDict"), ("collections", "defaultdict"), ("__builtin__", "set"), ("builtins", "set"), ("builtins", "dict"), ("ultralytics.utils", "IterableSimpleNamespace")}
class Safe(pickle.Unpickler):
    def find_class(self, mod, name):
        if (mod, name) in OK or mod.startswith(("torch.nn.modules.", "ultralytics.nn.", "ultralytics.utils.loss", "ultralytics.utils.tal")) or \
           (mod == "torch._utils" and name.startswith("_rebuild_")) or (mod == "torch" and (name.endswith("Storage") or name in ("Size", "device", "dtype"))):
            return super().find_class(mod, name)
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")


mod = types.ModuleType("safe_pickle"); mod.Unpickler = Safe; mod.load = lambda f, **k: Safe(f, **k).load()
d = torch.load("weights/uvh26_yolo11s.pt", map_location="cpu", pickle_module=mod, weights_only=False)
net = (d.get("ema") or d["model"]).float()
print("types", list(net.names.values()))
torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, "weights/uvh26_yolo11s_safe.pt")
