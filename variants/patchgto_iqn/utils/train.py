import torch
from tqdm import tqdm
import random
import torch.nn as nn
import numpy as np
import os

import torch

import numpy as np

from utils.loss import TestLoss

def pinball_loss(pred: torch.Tensor,
                 target: torch.Tensor,
                 tau: torch.Tensor) -> torch.Tensor:

    if tau.dim() == 1:
        tau = tau.view(-1, 1, 1)
    elif tau.dim() == 2:
        tau = tau.view(tau.size(0), 1, 1)

    e = target - pred

    loss = torch.maximum(tau * e, (tau - 1.0) * e)

    return loss.mean()
def get_val_loss(output_v_hat, v, tau,
                if_rescale, info):
    device = output_v_hat.device

    v_target = v.to(device)
    d = v_target.shape[-1]

    v_mean_stats = torch.tensor(info['v_mean'], device=device)
    v_std_stats  = torch.tensor(info['v_std'],  device=device)

    v_mean_stats = v_mean_stats.view(1, 1, d)
    v_std_stats  = v_std_stats.view(1, 1, d)

    v_mean_head = output_v_hat[..., :d]
    v_tau_head  = output_v_hat[..., d:]

    loss_fn = TestLoss(d=d)
    criterion = nn.MSELoss()
    losses = {}

    v_target_norm     = (v_target - v_mean_stats) / v_std_stats
    v_mean_hat_norm   = v_mean_head

    losses["MSE_loss_norm"] = criterion(v_mean_hat_norm, v_target_norm).item()

    if if_rescale:
        v_mean_phys = v_mean_head * v_std_stats + v_mean_stats
        v_tau_phys  = v_tau_head  * v_std_stats + v_mean_stats
    else:
        v_mean_phys = v_mean_head
        v_tau_phys  = v_tau_head

    losses['L2_v']     = loss_fn(v_mean_phys, v_target).item()
    losses["MSE_loss"] = criterion(v_mean_phys, v_target).item()

    ss_res = torch.sum((v_mean_phys - v_target) ** 2)
    ss_tot = torch.sum((v_target - torch.mean(v_target)) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    losses["R2_v"] = r2.item()

    if tau.dim() == 1:
        tau_b = tau.view(-1, 1, 1)
    else:
        tau_b = tau.view(tau.size(0), 1, 1)

    pin_loss = pinball_loss(v_tau_phys, v_target, tau_b)
    losses['L2_v_norm'] = pin_loss.item()

    return losses

def get_train_loss(output_v_hat, v, tau,
                   loss_flag, if_rescale, info, lambda_q):

    device = output_v_hat.device
    v_target = v.to(device)

    v_mean_stats = torch.as_tensor(info['v_mean'], device=device)
    v_std_stats  = torch.as_tensor(info['v_std'],  device=device)

    d = v_target.shape[-1]
    v_mean_stats = v_mean_stats.view(1, 1, d)
    v_std_stats  = v_std_stats.view(1, 1, d)

    v_mean_head = output_v_hat[..., :d]
    v_tau_head  = output_v_hat[..., d:]

    if if_rescale:

        v_mean_all = torch.cat([v_mean_stats, v_mean_stats], dim=-1)
        v_std_all  = torch.cat([v_std_stats,  v_std_stats],  dim=-1)

        v_hat_all_phys = output_v_hat * v_std_all + v_mean_all
        v_mean_phys = v_hat_all_phys[..., :d]
        v_tau_phys  = v_hat_all_phys[..., d:]
    else:
        v_mean_phys = v_mean_head
        v_tau_phys  = v_tau_head

    v_target_norm = (v_target - v_mean_stats) / v_std_stats
    v_mean_norm   = (v_mean_phys - v_mean_stats) / v_std_stats

    losses = {}
    criterion = nn.MSELoss()
    loss_fn = TestLoss(d=d)

    if loss_flag == 'pinball_loss':

        mse_mean = criterion(v_mean_phys, v_target)

        tau_b = tau.to(device).view(-1, 1, 1)
        loss_q = pinball_loss(v_tau_phys, v_target, tau_b)

        losses['loss'] = mse_mean + lambda_q * loss_q

        losses['L2_v'] = loss_fn(v_mean_phys, v_target).item()
        losses['MSE_loss'] = mse_mean.item()

        losses['L2_v_norm'] = loss_q
        losses['MSE_loss_norm'] = criterion(v_mean_norm, v_target_norm).item()
        losses['mse_mean'] = mse_mean.item()
        losses['loss_q'] = loss_q.item()

    else:

        if loss_flag in ['L2_loss_norm', 'MSE_loss_norm']:
            pred = v_mean_norm
            target = v_target_norm
        else:
            pred = v_mean_phys
            target = v_target

        if loss_flag in ['L2_loss', 'L2_loss_norm']:
            losses['loss'] = loss_fn(pred, target)
        elif loss_flag in ['MSE_loss', 'MSE_loss_norm']:
            losses['loss'] = criterion(pred, target)
        else:

            losses['loss'] = criterion(pred, target)

        losses['L2_v'] = loss_fn(v_mean_phys, v_target).item()
        losses['MSE_loss'] = criterion(v_mean_phys, v_target).item()
        losses['L2_v_norm'] = loss_fn(v_mean_norm, v_target_norm).item()
        losses['MSE_loss_norm'] = criterion(v_mean_norm, v_target_norm).item()
        losses['mse_mean'] = losses['MSE_loss']
        losses['loss_q'] = 0.0

    return losses

def train(args, model, train_dataloader, optim, device):

    model.train()
    loss = 0
    L2_v = 0
    L2_v_norm = 0
    MSE_loss = 0
    MSE_loss_norm = 0
    mse_mean = 0
    loss_q = 0

    num = 0
    for i, [input, t] in enumerate(tqdm(train_dataloader, desc="Training")):
        optim.zero_grad()

        v = input['pressure'].unsqueeze(-1)
        node_pos = input['node_pos']
        edges = input['edges']

        B = node_pos.size(0)

        # Fresh continuous quantile levels for each vehicle at every update.
        tau = torch.rand(B, 1, device=device)

        output_v_hat = model(node_pos.to(device), edges.to(device), tau)

        lambda_q = args.train.get("lambda_q", 10.0)
        costs = get_train_loss(
            output_v_hat,
            v,
            tau,
            args.train["loss_flag"],
            args.train["if_rescale"],
            args.train["info"],
            lambda_q
            )

        costs['loss'].backward()
        optim.step()

        loss = loss + costs['loss'].item()
        L2_v = L2_v + costs['L2_v']
        L2_v_norm = L2_v_norm + costs['L2_v_norm']
        MSE_loss =  MSE_loss + costs['MSE_loss']
        MSE_loss_norm =  MSE_loss_norm + costs['MSE_loss_norm']
        mse_mean = mse_mean + costs['mse_mean']
        loss_q = loss_q + costs['loss_q']

        num = num + 1

    batch_error = {}
    batch_error['loss'] = loss / num
    batch_error['L2_v'] = L2_v / num
    batch_error['L2_v_norm'] = L2_v_norm / num
    batch_error['MSE_loss'] = MSE_loss / num
    batch_error['MSE_loss_norm'] = MSE_loss_norm / num
    batch_error['mse_mean'] = mse_mean / num
    batch_error['loss_q'] = loss_q / num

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

            B = node_pos.size(0)

            tau = torch.rand(B, 1, device=device)

            output_v_hat = model(node_pos.to(device), edges.to(device), tau)

            costs = get_val_loss(
                output_v_hat,
                v,
                tau,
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

    infer_seed = 2026
    random.seed(infer_seed)
    np.random.seed(infer_seed)
    torch.manual_seed(infer_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(infer_seed)
        torch.cuda.manual_seed_all(infer_seed)

    v_mean_stats = torch.tensor(args.train["info"]['v_mean']).to(device)
    v_std_stats  = torch.tensor(args.train["info"]['v_std']).to(device)
    d = v_mean_stats.numel()

    v_mean_stats_3d = v_mean_stats.view(1, 1, d)
    v_std_stats_3d  = v_std_stats.view(1, 1, d)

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
            node_pos = input['node_pos'].to(device)
            edges    = input['edges'].to(device)
            v        = input['pressure'].unsqueeze(-1).to(device)
            B, N, _  = node_pos.shape
            out_dim  = 2 * d

            batch_size = args.dataset["test"]["N_target"]//4

            infer_taus = args.dataset.get("test", {}).get("infer_taus", [0.475, 0.525])
            tau_grid = torch.tensor(infer_taus, dtype=torch.float32, device=device)

            quantile_list = []
            out_list = []

            for tau_v in tqdm(tau_grid, desc="tauing"):
                tau = torch.full((B, 1), tau_v.item(), device=device)

                out_tau = infer_large_sample3_IQN(
                    model, node_pos, edges, batch_size, device, tau, out_dim
                )
                v_mean_norm = out_tau[..., :d]
                v_tau_norm = out_tau[..., d:]

                quantile_list.append(v_tau_norm)
                out_list.append(out_tau)

            tau_abs = torch.abs(tau_grid - 0.05)
            idx_lo = int(torch.argmin(tau_abs).item())
            tau_abs = torch.abs(tau_grid - 0.95)
            idx_hi = int(torch.argmin(tau_abs).item())

            out_lo = out_list[idx_lo]
            out_hi = out_list[idx_hi]
            out_metric = out_lo.clone()
            out_metric[..., :d] = 0.5 * (out_lo[..., :d] + out_hi[..., :d])
            out_metric[..., d:] = 0.5 * (out_lo[..., d:] + out_hi[..., d:])

            tau_metric = torch.full((B, 1), 0.5, device=device)
            costs = get_val_loss(
                out_metric,
                v,
                tau_metric,
                args.train["if_rescale"],
                args.train["info"]
            )

            L2_v         += costs['L2_v']
            L2_v_norm    += costs['L2_v_norm']
            MSE_loss     += costs['MSE_loss']
            MSE_loss_norm+= costs['MSE_loss_norm']
            R2_v         += costs['R2_v']
            num += 1

            print(costs)

            q_all_norm = torch.stack(quantile_list, dim=-1)

            if args.train["if_rescale"]:

                v_mean_phys_from_meanhead = out_metric[..., :d] * v_std_stats_3d + v_mean_stats_3d
                v_mean_stats_4d = v_mean_stats_3d.view(1, 1, d, 1)
                v_std_stats_4d  = v_std_stats_3d.view(1, 1, d, 1)
                q_all_phys    = q_all_norm    * v_std_stats_4d + v_mean_stats_4d
            else:
                v_mean_phys_from_meanhead = out_metric[..., :d]
                q_all_phys    = q_all_norm


            xyz = node_pos[..., :3]

            q_all_phys_2d = q_all_phys.squeeze(0).squeeze(1)
            q_all_phys_2d = q_all_phys_2d.sort(dim=-1).values
            mean_phys_2d = v_mean_phys_from_meanhead.squeeze(0)
            xyz_2d = xyz.squeeze(0)
            v_true_2d = v.squeeze(0)

            output = torch.cat(
                [xyz_2d, v_true_2d, mean_phys_2d, q_all_phys_2d],
                dim=-1
            )

            output_np = output.cpu().numpy()

            filename = os.path.splitext(os.path.basename(name[0]))[0]

            output_dir = args.output_dir
            os.makedirs(output_dir, exist_ok=True)

            print(f"the test is {filename}", end=" ")
            print("shape", node_pos.shape, v.shape, output.shape)

            np.save(f"{output_dir}/{filename}.npy", output_np)

            print("✅ 已保存为", f"{output_dir}/{filename}.npy，shape:", output_np.shape)

    batch_error = {}

    batch_error['L2_v'] = L2_v / num
    batch_error['L2_v_norm'] = L2_v_norm / num
    batch_error['MSE_loss'] = MSE_loss / num
    batch_error['MSE_loss_norm'] = MSE_loss_norm / num
    batch_error['R2_v'] = R2_v / num
    print(batch_error)
    print("Finished!")

def infer_large_sample3_IQN(model, node_pos, edges, batch_size, device, tau, out_dim, extra_rounds=2):
    N = node_pos.shape[1]

    v_hat_sum = torch.zeros((1, N, out_dim), device=device)
    vote_count = torch.zeros((1, N, 1), device=device)

    node_pos = node_pos.to(device)
    edges_full = edges.to(device).long().squeeze(0)

    full_indices = torch.randperm(N, device=device)
    groups = torch.split(full_indices, batch_size)

    for indices in groups:
        indices_sorted, _ = torch.sort(indices)
        mask = torch.zeros(N, dtype=torch.bool, device=device)
        mask[indices_sorted] = True

        mask_edges = mask[edges_full[:, 0]] & mask[edges_full[:, 1]]
        sampled_edges = edges_full[mask_edges]

        idx_map = {old.item(): new for new, old in enumerate(indices_sorted)}
        remapped_edges = torch.stack([
            torch.tensor([idx_map[i.item()] for i in sampled_edges[:, 0]], device=device, dtype=torch.long),
            torch.tensor([idx_map[i.item()] for i in sampled_edges[:, 1]], device=device, dtype=torch.long)
        ], dim=1)

        sampled_node_pos = node_pos[:, indices_sorted, :]

        with torch.no_grad():
            out_chunk = model(
                sampled_node_pos,
                remapped_edges.unsqueeze(0),
                tau
            )

        v_hat_sum[:, indices_sorted, :] += out_chunk
        vote_count[:, indices_sorted, :] += 1

    for _ in range(extra_rounds):
        indices = torch.randperm(N, device=device)[:batch_size]
        indices_sorted, _ = torch.sort(indices)
        mask = torch.zeros(N, dtype=torch.bool, device=device)
        mask[indices_sorted] = True

        mask_edges = mask[edges_full[:, 0]] & mask[edges_full[:, 1]]
        sampled_edges = edges_full[mask_edges]

        idx_map = {old.item(): new for new, old in enumerate(indices_sorted)}
        remapped_edges = torch.stack([
            torch.tensor([idx_map[i.item()] for i in sampled_edges[:, 0]], device=device, dtype=torch.long),
            torch.tensor([idx_map[i.item()] for i in sampled_edges[:, 1]], device=device, dtype=torch.long)
        ], dim=1)

        sampled_node_pos = node_pos[:, indices_sorted, :]

        with torch.no_grad():
            out_chunk = model(
                sampled_node_pos,
                remapped_edges.unsqueeze(0),
                tau
            )

        v_hat_sum[:, indices_sorted, :] += out_chunk
        vote_count[:, indices_sorted, :] += 1

    vote_count = torch.clamp(vote_count, min=1.0)
    v_hat_avg = v_hat_sum / vote_count

    return v_hat_avg
