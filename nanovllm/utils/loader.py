import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})

    def load_weights(weights: dict[str, torch.Tensor]):
        for weight_name, loaded_weight in weights.items():
            for k in packed_modules_mapping:
                if k in weight_name:
                    v, shard_id = packed_modules_mapping[k]
                    param_name = weight_name.replace(k, v)
                    param = model.get_parameter(param_name)
                    weight_loader = getattr(param, "weight_loader")
                    weight_loader(param, loaded_weight, shard_id)
                    break
            else:
                param = model.get_parameter(weight_name)
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)

    safetensors_files = glob(os.path.join(path, "*.safetensors"))
    if safetensors_files:
        for file in safetensors_files:
            with safe_open(file, "pt", "cpu") as f:
                load_weights({name: f.get_tensor(name) for name in f.keys()})
    elif os.path.exists(os.path.join(path, "pytorch_model.bin")):
        state_dict = torch.load(
            os.path.join(path, "pytorch_model.bin"),
            map_location="cpu",
            weights_only=True,
        )
        load_weights(state_dict)
    else:
        raise FileNotFoundError(f"No weight files found in {path}")
