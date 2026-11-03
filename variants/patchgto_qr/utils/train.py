import torch
from tqdm import tqdm
import torch.nn as nn
import numpy as np
import os

import torch

import numpy as np

from utils.loss import TestLoss

def pinball_loss(pred, target, quantile):
    diff = target - pred
    return torch.maximum((quantile - 1) * diff, quantile * diff).mean()
def get_val_loss(output_v_hat, v, if_rescale, info):
    device = output_v_hat.device
    v_mean = torch.tensor(info['v_mean']).to(device)
    v_std = torch.tensor(info['v_std']).to(device)

    v_hat_p50 = output_v_hat[..., [1]]

    loss_fn = TestLoss(d = len(v_std))
    v_target = v.to(device)

    losses = {}
    criterion = nn.MSELoss()

    losses['L2_v_norm'] = loss_fn(v_hat_p50, (v_target - v_mean) / v_std).item()
    losses["MSE_loss_norm"] = criterion(v_hat_p50, (v_target - v_mean) / v_std)

    if if_rescale:
        v_hat_p50 = v_hat_p50 * v_std + v_mean
    else:
        v_hat_p50 = v_hat_p50

    losses['L2_v'] = loss_fn(v_hat_p50, v_target).item()
    losses["MSE_loss"] = criterion(v_hat_p50, v_target).item()

    ss_res = torch.sum((v_hat_p50 - v_target) ** 2)
    ss_tot = torch.sum((v_target - torch.mean(v_target)) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    losses["R2_v"] = r2.item()

    return losses

def get_train_loss(output_v_hat, v, loss_flag, if_rescale, info, alpha):
    device = output_v_hat.device
    v_mean = torch.tensor(info['v_mean']).to(device)
    v_std = torch.tensor(info['v_std']).to(device)

    v_std_all = torch.stack([
        v_std[0], v_std[0], v_std[0],
    ])

    v_mean_all = torch.stack([
        v_mean[0], v_mean[0], v_mean[0],
    ])

    v_std_all = v_std_all.view(1, 1, -1)
    v_mean_all = v_mean_all.view(1, 1, -1)

    loss_fn = TestLoss(d = len(v_std))
    v_target = v.to(device)

    losses = {}
    criterion = nn.MSELoss()

    v_hat_p50 = output_v_hat[..., [1]]

    if loss_flag == 'L2_loss_norm':
        losses['loss'] = loss_fn(output_v_hat, (v_target - v_mean) / v_std)
    elif loss_flag == 'MSE_loss_norm':
        losses['loss'] = criterion(output_v_hat, (v_target - v_mean) / v_std)

    losses['L2_v_norm'] = loss_fn(v_hat_p50, (v_target - v_mean) / v_std).item()
    losses["MSE_loss_norm"] = criterion(v_hat_p50, (v_target - v_mean) / v_std).item()

    if if_rescale:
        v_hat = output_v_hat * v_std_all + v_mean_all
        v_hat_p50 = v_hat[..., [1]]
        v_hat_p05 = v_hat[..., [0]]
        v_hat_p95 = v_hat[..., [2]]
    else:
        v_hat = output_v_hat
        v_hat_p50 = v_hat[..., [1]]
        v_hat_p05 = v_hat[..., [0]]
        v_hat_p95 = v_hat[..., [2]]

    if loss_flag == 'L2_loss':

        losses['loss'] = 10*loss_fn(v_hat, v_target)
    elif loss_flag == 'MSE_loss':

        losses['loss'] = 10*criterion(v_hat, v_target)
    elif loss_flag == 'pinball_loss':
        loss_q05 = pinball_loss(v_hat_p05, v_target, alpha/2)
        loss_q95 = pinball_loss(v_hat_p95, v_target, 1 - alpha/2)
        loss_mse = criterion(v_hat_p50, v_target)

        losses['loss'] = loss_mse + 0.5 * (loss_q05 + loss_q95)

    losses['L2_v'] = loss_fn(v_hat_p50, v_target).item()
    losses["MSE_loss"] = criterion(v_hat_p50, v_target).item()

    return losses

def train(args, model, train_dataloader, optim, device):

    model.train()
    loss = 0
    L2_v = 0
    L2_v_norm = 0
    MSE_loss = 0
    MSE_loss_norm = 0

    num = 0
    for i, [input, t] in enumerate(tqdm(train_dataloader, desc="Training")):
        optim.zero_grad()

        v = input['pressure'].unsqueeze(-1)
        node_pos = input['node_pos']
        edges = input['edges']

        output_v_hat = model(node_pos.to(device), edges.to(device))

        costs = get_train_loss(
            output_v_hat,
            v,
            args.train["loss_flag"],
            args.train["if_rescale"],
            args.train["info"],
            args.train["alpha"]
            )

        costs['loss'].backward()
        optim.step()

        loss = loss + costs['loss'].item()
        L2_v = L2_v + costs['L2_v']
        L2_v_norm = L2_v_norm + costs['L2_v_norm']
        MSE_loss =  MSE_loss + costs['MSE_loss']
        MSE_loss_norm =  MSE_loss_norm + costs['MSE_loss_norm']

        num = num + 1

    batch_error = {}
    batch_error['loss'] = loss / num
    batch_error['L2_v'] = L2_v / num
    batch_error['L2_v_norm'] = L2_v_norm / num
    batch_error['MSE_loss'] = MSE_loss / num
    batch_error['MSE_loss_norm'] = MSE_loss_norm / num

    return batch_error

def validate(args, model, val_dataloader, device):
    model.eval()

    L2_v = 0
    L2_v_norm = 0
    MSE_loss = 0
    MSE_loss_norm = 0

    num = 0
    with torch.no_grad():

        for i, [input, t] in enumerate(tqdm(val_dataloader, desc="Validation")):

            v = input['pressure'].unsqueeze(-1)
            node_pos = input['node_pos']
            edges = input['edges']

            output_v_hat = model(node_pos.to(device), edges.to(device))

            costs = get_val_loss(
                output_v_hat,
                v,
                args.train["if_rescale"],
                args.train["info"]
                )

            L2_v = L2_v + costs['L2_v']
            L2_v_norm = L2_v_norm + costs['L2_v_norm']
            MSE_loss =  MSE_loss + costs['MSE_loss']
            MSE_loss_norm =  MSE_loss_norm + costs['MSE_loss_norm']

            num = num + 1

    batch_error = {}

    batch_error['L2_v'] = L2_v / num
    batch_error['L2_v_norm'] = L2_v_norm / num
    batch_error['MSE_loss'] = MSE_loss / num
    batch_error['MSE_loss_norm'] = MSE_loss_norm / num

    return batch_error

def infer(args, model, test_dataloader, device):
    v_mean = torch.tensor(args.train["info"]['v_mean']).to(device)
    v_std = torch.tensor(args.train["info"]['v_std']).to(device)

    v_std_all = torch.stack([
        v_std[0], v_std[0], v_std[0],
    ])

    v_mean_all = torch.stack([
        v_mean[0], v_mean[0], v_mean[0],
    ])

    v_std_all = v_std_all.view(1, 1, -1)
    v_mean_all = v_mean_all.view(1, 1, -1)

    model.to(device)
    model.eval()

    L2_v = 0
    L2_v_norm = 0
    MSE_loss = 0
    MSE_loss_norm = 0
    R2_v = 0

    num = 0
    with torch.no_grad():
        for i, [input, name] in enumerate(tqdm(test_dataloader, desc="testing")):
            node_pos = input['node_pos']
            edges = input['edges']
            v = input['pressure'].unsqueeze(-1)

            batch_size = args.dataset["test"]["N_target"]//4

            v_hat_all = infer_large_sample3(model, node_pos, edges, batch_size, device).to(device)

            costs = get_val_loss(
                v_hat_all,
                v,
                args.train["if_rescale"],
                args.train["info"]
                )

            L2_v = L2_v + costs['L2_v']
            L2_v_norm = L2_v_norm + costs['L2_v_norm']
            MSE_loss =  MSE_loss + costs['MSE_loss']
            MSE_loss_norm =  MSE_loss_norm + costs['MSE_loss_norm']
            R2_v = R2_v + costs['R2_v']

            num = num + 1

            if args.train["if_rescale"]:
                v_hat = v_hat_all * v_std_all + v_mean_all
            else:
                v_hat = v_hat_all


            noscale_node_pos = node_pos

            filename = os.path.splitext(os.path.basename(name[0]))[0]

            output_dir = args.output_dir
            os.makedirs(output_dir, exist_ok=True)

            print(f"the test is {filename}", end = " ")

            print("shape",node_pos.shape, v.shape, v_hat.shape)
            print(costs)

            xyz = noscale_node_pos[..., :3]

            output = torch.cat([xyz.to(device), v.to(device), v_hat.to(device)], dim=-1)

            output = output.squeeze(0)

            output_np = output.cpu().numpy()

            np.save(f"{output_dir}/{filename}.npy", output_np)

            print("✅ 已保存为 output_combined.npy，shape:", output_np.shape)

    batch_error = {}

    batch_error['L2_v'] = L2_v / num
    batch_error['L2_v_norm'] = L2_v_norm / num
    batch_error['MSE_loss'] = MSE_loss / num
    batch_error['MSE_loss_norm'] = MSE_loss_norm / num
    batch_error['R2_v'] = R2_v / num
    print(batch_error)
    print("Finished!")

def infer_large_sample3(model, node_pos, edges, batch_size, device, extra_rounds=2):
    N = node_pos.shape[1]
    v_hat_sum = torch.zeros((1, N, 3), device=device)
    vote_count = torch.zeros((1, N, 1), device=device)

    node_pos = node_pos.to(device)
    edges = edges.to(device).long()

    full_indices = torch.randperm(N, device=device)
    groups = torch.split(full_indices, batch_size)

    for indices in groups:
        indices_sorted, _ = torch.sort(indices)
        mask = torch.zeros(N, dtype=torch.bool, device=device)
        mask[indices_sorted] = True

        edges = edges.squeeze(0)

        mask_edges = mask[edges[:, 0]] & mask[edges[:, 1]]
        sampled_edges = edges[mask_edges]

        idx_map = {old.item(): new for new, old in enumerate(indices_sorted)}
        remapped_edges = torch.stack([
            torch.tensor([idx_map[i.item()] for i in sampled_edges[:, 0]], device=device, dtype=torch.long),
            torch.tensor([idx_map[i.item()] for i in sampled_edges[:, 1]], device=device, dtype=torch.long)
        ], dim=1)
        edges = edges.unsqueeze(0)

        sampled_node_pos = node_pos[:, indices_sorted, :]

        with torch.no_grad():
            v_hat_chunk = model(sampled_node_pos, remapped_edges)

        v_hat_sum[:, indices_sorted, :] += v_hat_chunk
        vote_count[:, indices_sorted, :] += 1

    for _ in range(extra_rounds):
        indices = torch.randperm(N, device=device)[:batch_size]
        indices_sorted, _ = torch.sort(indices)
        mask = torch.zeros(N, dtype=torch.bool, device=device)
        mask[indices_sorted] = True

        edges = edges.squeeze(0)
        mask_edges = mask[edges[:, 0]] & mask[edges[:, 1]]
        sampled_edges = edges[mask_edges]

        idx_map = {old.item(): new for new, old in enumerate(indices_sorted)}
        remapped_edges = torch.stack([
            torch.tensor([idx_map[i.item()] for i in sampled_edges[:, 0]], device=device, dtype=torch.long),
            torch.tensor([idx_map[i.item()] for i in sampled_edges[:, 1]], device=device, dtype=torch.long)
        ], dim=1)
        edges = edges.unsqueeze(0)

        sampled_node_pos = node_pos[:, indices_sorted, :]

        with torch.no_grad():
            v_hat_chunk = model(sampled_node_pos, remapped_edges)

        v_hat_sum[:, indices_sorted, :] += v_hat_chunk
        vote_count[:, indices_sorted, :] += 1

    vote_count = torch.clamp(vote_count, min=1.0)
    v_hat_avg = v_hat_sum / vote_count

    return v_hat_avg
