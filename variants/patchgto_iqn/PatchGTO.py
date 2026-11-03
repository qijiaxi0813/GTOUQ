import torch
import torch.nn as nn
from torch_scatter import scatter_mean
from einops import rearrange

class MLP(nn.Module):
    def __init__(self,
                input_size=128,
                output_size=128,
                layer_norm=True,
                n_hidden=2,
                hidden_size=256,
                act = 'PReLU',
                ):
        super(MLP, self).__init__()
        if act == 'GELU':
            self.act = nn.GELU()
        elif act == 'SiLU':
            self.act = nn.SiLU()
        elif act == 'PReLU':
            self.act = nn.PReLU()

        if hidden_size == 0:
            f = [nn.Linear(input_size, output_size)]
        else:
            f = [nn.Linear(input_size, hidden_size), self.act]
            h = 1
            for i in range(h, n_hidden):
                f.append(nn.Linear(hidden_size, hidden_size))
                f.append(self.act)
            f.append(nn.Linear(hidden_size, output_size))
            if layer_norm:
                f.append(nn.LayerNorm(output_size))

        self.f = nn.Sequential(*f)

    def forward(self, x):
        return self.f(x)

class GNN(nn.Module):
    def __init__(self, n_hidden=1, node_size=128, edge_size=128, output_size=None, layer_norm=False):
        super(GNN, self).__init__()
        output_size = output_size or node_size

        self.f_edge = MLP(input_size=edge_size + node_size * 2, n_hidden=n_hidden, layer_norm=layer_norm, act = 'GELU', output_size=edge_size)

        self.f_node = MLP(input_size=edge_size + node_size, n_hidden=n_hidden, layer_norm=layer_norm, act = 'GELU', output_size=output_size)

    def forward(self, V, E, edges):

        edges = edges.long()
        senders = torch.gather(V, -2, edges[..., 0].unsqueeze(-1).repeat(1, 1, V.shape[-1]))
        receivers = torch.gather(V, -2, edges[..., 1].unsqueeze(-1).repeat(1, 1, V.shape[-1]))

        edge_inpt = torch.cat([senders, receivers, E], dim=-1)
        edge_embeddings = self.f_edge(edge_inpt)

        col = edges[..., 1].unsqueeze(-1).repeat(1, 1, edge_embeddings.shape[-1])

        edge_sum = scatter_mean(edge_embeddings, col, dim=-2, dim_size=V.shape[1])

        node_inpt = torch.cat([V, edge_sum], dim=-1)

        node_embeddings = self.f_node(node_inpt)

        return node_embeddings, edge_embeddings

class Encoder(nn.Module):
    def __init__(self,
                 state_embedding_dim = 128,
                 ):
        super(Encoder, self).__init__()

        self.state_embedding_dim = state_embedding_dim
        self.enc_s_dim = 128

        self.enc_s = MLP(input_size = 114, output_size = self.enc_s_dim, act = 'SiLU',layer_norm = False)

        self.fv = MLP(input_size = self.enc_s_dim, output_size=state_embedding_dim, layer_norm = False)

    def FourierEmbedding(self, pos, pos_start, pos_length):

        original_shape = pos.shape
        new_pos = pos.reshape(-1, original_shape[-1])

        index = torch.arange(pos_start, pos_start + pos_length, device=pos.device)
        index = index.float()
        freq = 2 ** index * torch.pi

        cos_feat = torch.cos(freq.view(1, 1, -1) * new_pos.unsqueeze(-1))
        sin_feat = torch.sin(freq.view(1, 1, -1) * new_pos.unsqueeze(-1))
        embedding = torch.cat([cos_feat, sin_feat], dim=-1)
        embedding = embedding.view(*original_shape[:-1], -1)
        all_embeddings = torch.cat([embedding, pos], dim=-1)

        return all_embeddings

    def forward(self, node_pos):

        pos_enc = self.FourierEmbedding(node_pos, -4, 9)

        s_enc = self.enc_s(pos_enc)

        V_in = torch.cat([s_enc], dim=-1)
        V_in = self.fv(V_in)

        return V_in, s_enc

class AttentionBlock(nn.Module):
    def __init__(self,
                n_token = 64,
                w_size = 128,
                n_heads = 4,
                ):
        super(AttentionBlock, self).__init__()

        self.channel_dim = w_size
        self.n_token = n_token

        self.softmax = nn.Softmax(dim=-1)
        self.scale = self.channel_dim ** -0.5
        self.n_heads = n_heads

        self.Q = nn.Parameter(torch.randn(self.n_token, self.channel_dim), requires_grad=True)

        self.to_q_1 = nn.Linear(self.channel_dim, self.channel_dim)
        self.to_k_1 = nn.Linear(self.channel_dim, self.channel_dim)
        self.to_v_1 = nn.Linear(self.channel_dim, self.channel_dim)

        self.attention2 = nn.MultiheadAttention(embed_dim=w_size, num_heads=n_heads, batch_first=True)

        self.to_q_2 = nn.Linear(self.channel_dim, self.channel_dim)
        self.to_k_2 = nn.Linear(self.channel_dim, self.channel_dim)
        self.to_v_2 = nn.Linear(self.channel_dim, self.channel_dim)

    def forward(self, W_0):

        B = W_0.shape[0]
        learned_Q = self.Q.unsqueeze(0).expand(B, -1, -1)

        Q_1 = self.to_q_1(learned_Q)
        K_1 = self.to_k_1(W_0)
        V_1 = self.to_v_1(W_0)

        attn1 = self.softmax(torch.einsum('bmc, bnc -> bmn', Q_1, K_1) * self.scale)
        W_1 = torch.matmul(attn1, V_1)

        W_2, _ = self.attention2(W_1, W_1, W_1)

        Q_2 = self.to_q_2(W_0)
        K_2 = self.to_k_2(W_2)
        V_2 = self.to_v_2(W_2)

        attn2 = self.softmax(torch.einsum('bnc, bmc -> bnm', Q_2, K_2) * self.scale)
        W_3 = torch.matmul(attn2, V_2)

        return W_3

class StandardAttentionWithSections(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., max_tokens_per_patch=1024):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.max_tokens_per_patch = max_tokens_per_patch

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, sections):
        B, N, C = x.shape

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        batch_outputs = []

        for b in range(B):
            batch_q = q[b:b+1]
            batch_k = k[b:b+1]
            batch_v = v[b:b+1]

            patch_outputs = []
            start = 0

            for n in sections[b]:
                end = start + n

                if n <= self.max_tokens_per_patch:
                    patch_q = batch_q[:, :, start:end, :]
                    patch_k = batch_k[:, :, start:end, :]
                    patch_v = batch_v[:, :, start:end, :]

                    dots = torch.matmul(patch_q, patch_k.transpose(-1, -2)) * self.scale
                    attn = self.softmax(dots)
                    attn = self.dropout(attn)
                    patch_out = torch.matmul(attn, patch_v)
                    patch_outputs.append(patch_out)
                else:
                    seg_start = start
                    while seg_start < end:
                        seg_end = min(seg_start + self.max_tokens_per_patch, end)
                        seg_q = batch_q[:, :, seg_start:seg_end, :]
                        seg_k = batch_k[:, :, seg_start:seg_end, :]
                        seg_v = batch_v[:, :, seg_start:seg_end, :]

                        dots = torch.matmul(seg_q, seg_k.transpose(-1, -2)) * self.scale
                        attn = self.softmax(dots)
                        attn = self.dropout(attn)
                        seg_out = torch.matmul(attn, seg_v)
                        patch_outputs.append(seg_out)
                        seg_start = seg_end

                start = end

            batch_out = torch.cat(patch_outputs, dim=2)
            batch_outputs.append(batch_out)

        out = torch.cat(batch_outputs, dim=0)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class PointVoxelPatcher(nn.Module):
    def __init__(self, patch_shape=(10, 10, 10)):
        super().__init__()
        self.patch_shape = torch.tensor(patch_shape, dtype=torch.long)

    def forward(self, pos: torch.Tensor):
        B, N, _ = pos.shape

        p_min = pos.min(dim=1, keepdim=True)[0]
        p_max = pos.max(dim=1, keepdim=True)[0]
        unit = (p_max - p_min + 1e-6) / self.patch_shape.to(pos.device)

        idx = ((pos - p_min) / unit).floor()

        patch_shape_device = self.patch_shape.to(pos.device)
        for i in range(3):
            idx[..., i] = idx[..., i].clamp(0, patch_shape_device[i] - 1)

        idx = idx.long()
        ix, iy, iz = idx.unbind(-1)

        nx, ny, nz = self.patch_shape.tolist()
        patch_id = ix + nx * iy + nx * ny * iz
        return patch_id

def patch_sort(patch_id):
    B, N = patch_id.shape
    perm, inv_perm, sections = [], [], []
    for b in range(B):
        order = torch.argsort(patch_id[b])
        perm.append(order)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(N, device=order.device)
        inv_perm.append(inv)

        uniq, counts = torch.unique(patch_id[b, order], return_counts=True)
        sections.append(counts.tolist())
    return torch.stack(perm), torch.stack(inv_perm), sections

class MixerBlock(nn.Module):
    def __init__(self, state_embedding_dim, att_embedding_dim, n_head, n_token, enc_s_dim=0, idx = 0, n_blocks = 4, patch_shape=(25, 20, 2), max_patch_tokens=1024):
        super(MixerBlock, self).__init__()
        self.enc_s_dim = enc_s_dim
        node_size = state_embedding_dim if enc_s_dim == 0 else state_embedding_dim + enc_s_dim
        self.gnn = GNN(node_size=node_size, edge_size=state_embedding_dim, output_size=state_embedding_dim, layer_norm=True)

        self.ln1 = nn.LayerNorm(att_embedding_dim)
        self.ln2 = nn.LayerNorm(att_embedding_dim)
        self.linear = nn.Linear(att_embedding_dim, att_embedding_dim)
        self.MHA = AttentionBlock(n_token=n_token, w_size=att_embedding_dim, n_heads=n_head)

        self.idx = idx
        self.n_blocks = n_blocks
        self.act = nn.SiLU()

        self.patch_attn = StandardAttentionWithSections(
            dim=att_embedding_dim,
            heads=n_head,
            dim_head=att_embedding_dim // n_head,
            max_tokens_per_patch=max_patch_tokens
        )
        self.fixed_patch_shape = tuple(patch_shape)

        self.gate = nn.Parameter(torch.zeros(1))
        self.ln_local = nn.LayerNorm(att_embedding_dim)
        self.ln_global = nn.LayerNorm(att_embedding_dim)

    def forward(self, V, E, edges, s_enc, node_pos):

        if self.enc_s_dim > 0:
            V_in = torch.cat([V, s_enc], dim=-1)
        else:
            V_in = V

        v, e = self.gnn(V_in, E, edges)

        V = V + v

        if self.idx < self.n_blocks:
            E = E + e
        else:
            E = E + e

        V_ln = self.ln1(V)

        patch_id = PointVoxelPatcher(patch_shape=self.fixed_patch_shape)(node_pos[..., :3])
        perm, inv_perm, sections = patch_sort(patch_id)
        V_sorted = V_ln.gather(1, perm[..., None].expand(-1, -1, V_ln.size(-1)))
        V_patch_attn = self.patch_attn(V_sorted, sections)
        V_patch_attn = V_patch_attn.gather(1, inv_perm[..., None].expand(-1, -1, V_patch_attn.size(-1)))

        V_global_attn = self.MHA(V_ln)

        local_n = self.ln_local(V_patch_attn)
        global_n = self.ln_global(V_global_attn)
        alpha = torch.sigmoid(self.gate)
        W_1 = alpha * local_n + (1 - alpha) * global_n

        W_2 = V + W_1

        W_3 = W_2 + self.linear(self.ln2(W_2))

        return W_3, E

class Mixer(nn.Module):
    def __init__(self, N, state_embedding_dim, att_embedding_dim, n_head, n_token, patch_shape=(25, 20, 2), max_patch_tokens=1024):
        super(Mixer, self).__init__()

        self.fe = MLP(input_size=3, output_size=state_embedding_dim, n_hidden=1, act = 'SiLU', layer_norm=False)

        self.blocks = nn.ModuleList([
            MixerBlock(state_embedding_dim=state_embedding_dim, att_embedding_dim=att_embedding_dim,
                       n_head=n_head, n_token=n_token, enc_s_dim=0 if i > 0 else 128, idx = int(i), n_blocks = N-1, patch_shape=patch_shape, max_patch_tokens=max_patch_tokens)
            for i in range(N)
        ])

    def forward(self, V, edges, node_pos, s_enc):
        edges = edges.long()

        senders = torch.gather(node_pos, -2, edges[..., 0].unsqueeze(-1).repeat(1, 1, 2))
        receivers = torch.gather(node_pos, -2, edges[..., 1].unsqueeze(-1).repeat(1, 1, 2))

        distance = receivers - senders

        norm = torch.sqrt((distance ** 2).sum(-1, keepdims=True))

        E = torch.cat([distance, norm], dim=-1)

        E = self.fe(E)

        for block in self.blocks:
            V, E = block(V, E, edges, s_enc, node_pos)

        return V

class Decoder(nn.Module):
    def __init__(self,
                 state_embedding_dim = 128,
                 state_size = 4,
                 ):
        super(Decoder, self).__init__()

        self.final_mlp_node = nn.Sequential(
            nn.Linear(state_embedding_dim, state_embedding_dim), nn.PReLU(),
            nn.Linear(state_embedding_dim, state_embedding_dim), nn.PReLU(),
            nn.Linear(state_embedding_dim, state_embedding_dim)
        )

    def forward(self, V):

        V_in = torch.cat([V],dim=-1)
        final_state_node = self.final_mlp_node(V_in)

        return final_state_node

class time_stepping(nn.Module):
    def __init__(self,
                N_block =4,
                state_size = 3,
                state_embedding_dim = 128,
                att_embedding_dim = 128,
                n_head = 4,
                n_token = 64,
                patch_shape = (25, 20, 2),
                max_patch_tokens = 1024,
                ):

        super(time_stepping, self).__init__()

        self.encoder = Encoder(
            state_embedding_dim = state_embedding_dim
            )

        self.mixer = Mixer(
            N= N_block,
            state_embedding_dim = state_embedding_dim,
            att_embedding_dim = att_embedding_dim,
            n_head = n_head,
            n_token = n_token,
            patch_shape = patch_shape,
            max_patch_tokens = max_patch_tokens
        )

        self.decoder = Decoder(
            state_embedding_dim = state_embedding_dim,
            state_size = state_size
            )

    def forward(self, node_pos, edges):

        V, s_enc = self.encoder(node_pos)

        V = self.mixer(V, edges, node_pos, s_enc)

        final_state_node = self.decoder(V)

        return final_state_node

class PatchGTO(nn.Module):
    def __init__(self,
                N_block = 4,
                state_size = 3,
                state_embedding_dim = 128,
                att_embedding_dim = 128,
                n_head = 4,
                n_token = 64,
                patch_shape = (25, 20, 2),
                max_patch_tokens = 1024,
                ):
        super(PatchGTO, self).__init__()

        self.time_stepping = time_stepping(
            N_block = N_block,
            state_size = state_size,
            state_embedding_dim = state_embedding_dim,
            att_embedding_dim = att_embedding_dim,
            n_head = n_head,
            n_token = n_token,
            patch_shape = patch_shape,
            max_patch_tokens = max_patch_tokens,
        )

        self.feature_dim = state_embedding_dim
        self.state_size = state_size
        self.mean_head = nn.Linear(self.feature_dim, state_size)
        self.tau_mlp = MLP(
            input_size=1,
            output_size=self.feature_dim,
            n_hidden=1,
            hidden_size=self.feature_dim,
            act='SiLU',
            layer_norm=False
        )
        self.quantile_head = nn.Linear(self.feature_dim, state_size)

    def forward(self, node_pos, edges, tau):
        f_t = self.time_stepping(node_pos, edges)
        B, N, D = f_t.shape

        v_mean = self.mean_head(f_t)

        tau_feat = self.tau_mlp(tau)
        tau_feat = tau_feat.view(B, 1, D).expand(B, N, D)
        f_tau = f_t * tau_feat
        v_tau = self.quantile_head(f_tau)

        return torch.cat([v_mean, v_tau], dim=-1)

AeroGTO = PatchGTO
