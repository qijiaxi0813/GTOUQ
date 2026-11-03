from utils.base import set_seed
import argparse

import json
from types import SimpleNamespace

import time
from torch.utils.data import DataLoader
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch
import numpy as np
import os
from tensorboardX import SummaryWriter
from torch.nn import DataParallel

from utils.shapenet_velocity_all import DrivAerNet_Dataset_v

from PatchGTO import PatchGTO

from utils.train import train, validate

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json', type=str, help='Path to config file')

    parser.add_argument('--device', default=None)
    parser.add_argument('--data-path', default=None)
    parser.add_argument('--epochs', type=int, default=None)

    cli = parser.parse_args()
    args = cli
    with open(args.config, 'r') as f:
        config = json.load(f)

    args = SimpleNamespace(**config)

    if cli.device is not None:
        args.device = cli.device
    if cli.data_path is not None:
        args.dataset['data_path'] = cli.data_path
    if cli.epochs is not None:
        args.train['epoch'] = cli.epochs

    return args

def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)
    elif isinstance(m, nn.MultiheadAttention):

        torch.nn.init.xavier_uniform_(m.in_proj_weight)
        if m.in_proj_bias is not None:
            m.in_proj_bias.data.fill_(0.01)

        torch.nn.init.xavier_uniform_(m.out_proj.weight)
        if m.out_proj.bias is not None:
            m.out_proj.bias.data.fill_(0.01)

def gather_tensor(tensor):

    tensor = tensor.to(device)

    return tensor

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

def main(args):

    model = get_model(args).to(device)

    if args.model["if_init"]:
        model.apply(init_weights)

    if args.train["if_multi_gpu"]:
        print(f"Let's use {torch.cuda.device_count()} GPUs!")
        model = DataParallel(model)

    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])

    train_dataset = DrivAerNet_Dataset_v(
        data_path = args.dataset["data_path"],
        mode="train",
        N_target = args.dataset["train"]["N_target"],
        E_target = args.dataset["train"]["E_target"],
        adj_num = args.dataset["train"]["adj_num"],
        sample_times = args.dataset["train"]["sample_times"]
        )

    print("数据集位置："+ args.dataset["data_path"])
    print("\n")

    test_dataset = DrivAerNet_Dataset_v(
        data_path = args.dataset["data_path"],
        mode=args.dataset.get("monitor_split", "train"),
        N_target = args.dataset["train"]["N_target"],
        E_target = args.dataset["train"]["E_target"],
        adj_num= args.dataset["test"]["adj_num"]
        )

    train_dataloader = DataLoader(train_dataset,
                        batch_size=args.dataset["train"]["batchsize"],
                        shuffle=args.dataset["train"]["shuffle"],
                        num_workers=args.dataset["train"]["num_workers"],
                        )

    test_dataloader = DataLoader(test_dataset,
                            batch_size=args.dataset["test"]["batchsize"],
                            shuffle=args.dataset["test"]["shuffle"],
                            num_workers=args.dataset["test"]["num_workers"],
                            )
    print("***"+"数据加载完成！！！"+"***\n")

    EPOCH = args.train["epoch"]

    print("#############")
    print("#params:", params)
    print(f"EPOCH: {EPOCH}")
    print(f"model name: {args.model['name']}")

    print(f"No. of train samples: {len(train_dataset)}, No. of test samples: {len(test_dataset)}")
    print(f"No. of train batches: {len(train_dataloader)}, No. of test batches: {len(test_dataloader)}")
    print("#############")

    with open(f"{args.save_path}/record/{args.name}_training_log.txt", "a") as file:
        file.write(f"No. of train samples: {len(train_dataset)}, No. of test samples: {len(test_dataset)}\n")
        file.write(f"No. of train batches: {len(train_dataloader)}, No. of test batches: {len(test_dataloader)}\n")
        file.write(f"Let's use {torch.cuda.device_count()} GPUs!\n")
        file.write(f"{args.name}, #params: {params}\n")
        file.write(f"EPOCH: {EPOCH}\n")
        file.write("*"*16 + "\n")

    log_dir = f"{args.save_path}/logs/{args.name}"
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    real_lr = float(args.train["lr"])
    optim = torch.optim.AdamW(model.parameters(), lr=real_lr)

    scheduler = CosineAnnealingLR(optim, T_max= EPOCH, eta_min = float(args.train["eta_min"]))

    sample = train_dataset[0]
    input_test, _ = sample
    M_test = input_test["node_pos"].size()[0]
    print("node_pos:" + str(M_test) + "\n")

    min_loss = 100

    for epoch in range(EPOCH):
        start_time = time.time()

        train_error = train(args, model, train_dataloader, optim, device)
        end_time = time.time()

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        training_time = (end_time - start_time)
        current_lr = torch.tensor(current_lr, device=device)
        train_loss = torch.tensor(train_error['loss'], device=device)
        L2_v = torch.tensor(train_error['L2_v'], device=device)
        L2_v_norm = torch.tensor(train_error['L2_v_norm'], device=device)
        MSE_loss = torch.tensor(train_error['MSE_loss'], device=device)
        MSE_loss_norm = torch.tensor(train_error['MSE_loss_norm'], device=device)
        mse_mean = torch.tensor(train_error.get('mse_mean', train_error['MSE_loss']), device=device)
        loss_q = torch.tensor(train_error.get('loss_q', train_error['L2_v_norm']), device=device)
        training_time = torch.tensor(training_time, device=device)

        writer.add_scalar('lr/lr', current_lr, epoch)
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('L2/train_L2_v', L2_v, epoch)
        writer.add_scalar('L2/train_L2_v_norm', L2_v_norm, epoch)
        writer.add_scalar('MSE/train_MSE_loss', MSE_loss, epoch)
        writer.add_scalar('MSE/train_MSE_loss_norm', MSE_loss_norm, epoch)
        writer.add_scalar('IQN/train_mse_mean', mse_mean, epoch)
        writer.add_scalar('IQN/train_loss_q', loss_q, epoch)

        with open(f"{args.save_path}/record/{args.name}_training_log.txt", "a") as file:
            file.write(f"Epoch: {epoch + 1}/{EPOCH}, Train Loss: {train_loss:.4f}\n")
            file.write(f"L2_v_norm: {L2_v_norm:.4f}, L2_v: {L2_v:.4f}\n")
            file.write(f"MSE_loss_norm: {MSE_loss_norm:.4f}, MSE_loss: {MSE_loss:.4f}\n")
            file.write(f"IQN mse_mean: {mse_mean:.4f}, loss_q: {loss_q:.4f}\n")
            file.write(f"time pre train epoch/s:{training_time:.2f}, current_lr:{current_lr:.4e}\n")

        if (epoch+1) % 1 == 0 or epoch == 0 or (epoch+1) == EPOCH:
            print(f"Epoch: {epoch + 1}/{EPOCH}, Train Loss: {train_loss:.4f}")
            print(f"L2_v_norm: {L2_v_norm:.4f}, L2_v: {L2_v:.4f}")
            print(f"MSE_loss_norm: {MSE_loss_norm:.4f}, MSE_loss: {MSE_loss:.4f}")
            print(f"IQN mse_mean: {mse_mean:.4f}, loss_q: {loss_q:.4f}")
            print(f"time pre train epoch/s:{training_time:.2f}, current_lr:{current_lr:.4e}")
            print("#################")

        if (epoch+1) % 5 == 0 or epoch == 0 or (epoch+1) == EPOCH:
            start_time = time.time()
            test_error =  validate(args, model, test_dataloader, device=device)
            end_time = time.time()
            training_time1 = (end_time - start_time)

            test_L2_v = torch.tensor(test_error['L2_v'], device=device)
            test_L2_v_norm = torch.tensor(test_error['L2_v_norm'], device=device)
            test_MSE_loss = torch.tensor(test_error['MSE_loss'], device=device)
            test_MSE_loss_norm = torch.tensor(test_error['MSE_loss_norm'], device=device)

            test_L2_v = gather_tensor(test_L2_v)
            test_L2_v_norm = gather_tensor(test_L2_v_norm)
            test_MSE_loss = gather_tensor(test_MSE_loss)
            test_MSE_loss_norm = gather_tensor(test_MSE_loss_norm)

            print(f"Epoch: {epoch + 1}/{EPOCH}, test_L2_v_norm: {test_L2_v_norm:.4f}, test_L2_v: {test_L2_v:.4f}\n")
            print(f"test_MSE_loss_norm: {test_MSE_loss_norm:.4f}, test_MSE_loss: {test_MSE_loss:.4f}\n")
            print(f"time pre test epoch/s:{training_time1:.2f}")
            print("#################")

            writer.add_scalar('L2/test_L2_v', test_L2_v, epoch)
            writer.add_scalar('L2/test_L2_v_norm', test_L2_v_norm, epoch)
            writer.add_scalar('MSE/test_MSE_loss', test_MSE_loss, epoch)
            writer.add_scalar('MSE/test_MSE_loss_norm', test_MSE_loss_norm, epoch)

            with open(f"{args.save_path}/record/{args.name}_training_log.txt", "a") as file:
                file.write(f"Epoch: {epoch + 1}/{EPOCH}, test_L2_v_norm: {test_L2_v_norm:.4f}, test_L2_v: {test_L2_v:.4f}\n")
                file.write(f"test_MSE_loss_norm: {test_MSE_loss_norm:.4f}, test_MSE_loss: {test_MSE_loss:.4f}\n")
                file.write(f"time pre test epoch/s:{training_time1:.2f}\n")

        if (epoch+1) % 5 == 0 or epoch == 0 or (epoch+1) == EPOCH:
            if args.if_save:
                checkpoint = {
                    'epoch': epoch + 1,
                    'state_dict': model.module.state_dict() if args.train["if_multi_gpu"] else model.state_dict(),
                    'optimizer': optim.state_dict(),
                    'learning_rate': scheduler.get_last_lr()[0],
                }
                nn_save_path = os.path.join(args.save_path, "nn")
                os.makedirs(nn_save_path, exist_ok=True)
                torch.save(checkpoint, f"{nn_save_path}/{args.name}_{epoch+1}.nn")

        if min_loss > test_L2_v:
            min_loss = test_L2_v
            if args.if_save:
                checkpoint = {
                    'epoch': epoch + 1,
                    'state_dict': model.module.state_dict() if args.train["if_multi_gpu"] else model.state_dict(),
                    'optimizer': optim.state_dict(),
                    'learning_rate': scheduler.get_last_lr()[0],
                }
                nn_save_path = os.path.join(args.save_path, "nn")
                os.makedirs(nn_save_path, exist_ok=True)
                torch.save(checkpoint, f"{nn_save_path}/{args.name}_best.nn")

    writer.close()

if __name__ == "__main__":
    args = parse_args()
    print(args)
    print(f"args.device:{args.device}")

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

    if not os.path.exists(f"{args.save_path}/record/"):
        os.makedirs(f"{args.save_path}/record/")
    with open(f"{args.save_path}/record/{args.name}_training_log.txt", "w") as file:
        file.write(str(args) + "\n")
        file.write("=="*10 + "\n")
        file.write(f"the begin time is {time.asctime(time.localtime(time.time()))}\n")
        file.write("=="*10 + "\n")

    print("#*"*10 + "  begin the main:")

    set_seed(args.seed)
    main(args)

    print("#*"*10 + "  end the main!")
    with open(f"{args.save_path}/record/{args.name}_training_log.txt", "a") as file:
        file.write("=="*10 + "\n")
        file.write(f"the end time is {time.asctime(time.localtime(time.time()) )}\n")
        file.write("=="*10 + "\n")
