import argparse

import json
from types import SimpleNamespace
from torch.utils.data import DataLoader
import torch
import numpy as np

from utils.base import set_seed
from utils.shapenet_velocity_all import DrivAerNet_Dataset_v

from PatchGTO import PatchGTO

from utils.train import infer

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json', type=str, help='Path to config file')

    parser.add_argument('--device', default=None)
    parser.add_argument('--data-path', default=None)
    parser.add_argument('--split', choices=['cali', 'test'], required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--interval-alpha', type=float, default=None)

    cli = parser.parse_args()
    args = cli
    with open(args.config, 'r') as f:
        config = json.load(f)

    args = SimpleNamespace(**config)

    if cli.device is not None:
        args.device = cli.device
    if cli.data_path is not None:
        args.dataset['data_path'] = cli.data_path
    args.split = cli.split
    args.check_point_path = cli.checkpoint
    args.output_dir = cli.output_dir
    interval_alpha = cli.interval_alpha if cli.interval_alpha is not None else args.interval_alpha
    if not 0 < interval_alpha < 1:
        raise ValueError('interval alpha must be between zero and one')
    if abs(interval_alpha - args.train['alpha']) > 1e-12:
        raise ValueError('QR inference must use the alpha used during training')

    return args

def get_model(args):
    patch_shape_cfg = args.model.get("patch_shape", [25, 20, 2])
    patch_shape = tuple(int(v) for v in patch_shape_cfg)
    max_patch_tokens = int(args.model.get("max_patch_tokens", 1024))

    model = PatchGTO(
        N_block = args.model["N_block"],
        state_size = args.model["state_size"],
        state_embedding_dim = args.model["state_embedding_dim"],
        att_embedding_dim = args.model["att_embedding_dim"],
        n_head = args.model["n_head"],
        n_token = args.model["n_token"],
        patch_shape = patch_shape,
        max_patch_tokens = max_patch_tokens,
        ).to(device)
    return model

def main(args, device):
    model = get_model(args)
    model.load_state_dict(torch.load(args.check_point_path, map_location=device)["state_dict"])
    model = model.to(device)

    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])

    test_dataset = DrivAerNet_Dataset_v(
        data_path = args.dataset["data_path"],
        mode=args.split,
        N_target = args.dataset["test"]["N_target"],
        E_target = args.dataset["test"]["E_target"],
        adj_num= args.dataset["test"]["adj_num"],
        sample = args.dataset["test"].get("sample", False)
        )

    test_dataloader = DataLoader(test_dataset,
                            batch_size=args.dataset["test"]["batchsize"],
                            shuffle=args.dataset["test"]["shuffle"],
                            num_workers=args.dataset["test"]["num_workers"],
                            )

    print("***"+"测试数据加载完成！！！"+"***\n")

    print("#############")
    print("#params:", params)
    print(f"model name: {args.model['name']}")
    print(f"No. of test samples: {len(test_dataloader)}")
    print("#############")

    infer(args, model, test_dataloader, device=device)

if __name__ == "__main__":
    args = parse_args()
    print(args)

    device = args.device
    if 'cuda' in device:
        assert torch.cuda.is_available()
        if device == 'cuda' and torch.cuda.device_count() > 1 and args.train["if_multi_gpu"]:
            use_multi_gpu = True
            print(f"lets use {torch.cuda.device_count()} gpus!")
        else:
            use_multi_gpu = False
            print(f"lets use 1 gpu!")
    else:
        use_multi_gpu = False
        print(f"lets use cpu!")
    device = torch.device(device)

    print('device:', device)

    set_seed(args.seed)

    print("#*"*10 + "  begin the main:")
    main(args, device)
    print("#*"*10 + "  end the main!")
