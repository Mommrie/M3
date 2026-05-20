import os
from config.config_utils import print_config
import json
from types import SimpleNamespace

num_epoch = 'best'
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

if __name__ == "__main__":
    method_path = 'logs/Mureg/segmet_cycle_full'
    config_path = os.path.join(method_path, 'config.txt')
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = json.load(f)
        config = SimpleNamespace(**config_dict)
        print_config(config)

    if not hasattr(config, 'patched'):
        config.patched = 0

    if config.project == "mpmrireg":
        from src.model.archs.mpmrireg import mpmrireg
        model = mpmrireg(config)
    else:
        raise NotImplementedError

    model.load_epoch_origin(num_epoch=num_epoch, method_path=method_path)
    model.inference()
