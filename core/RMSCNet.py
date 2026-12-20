import torch
import torch.nn as nn
from loss import batch_episym
import torch.nn.functional as F
from torch.nn import Conv2d
from mamba_ssm.modules.mamba_simple import Mamba


@torch.no_grad()
def _quantize01(x, grid=256):
    """Map roughly [-0.5, 0.5] coordinates into integer bins [0, grid-1]."""
    x01 = torch.clamp(x + 0.5, 0.0, 1.0)
    return torch.floor(x01 * (grid - 1)).to(torch.int32)


@torch.no_grad()
def hilbert2d(ix, iy, side):
    """
    2D Hilbert code from quantized integer coordinates.
    ix, iy: int tensors in [0, side-1], shape [B, N]
    side: Hilbert grid side length, must be power-of-two.
    """
    x = ix.to(torch.int64).clone()
    y = iy.to(torch.int64).clone()
    d = torch.zeros_like(x, dtype=torch.int64)
    side_m1 = torch.full_like(x, side - 1, dtype=torch.int64)
    s = side >> 1
    while s > 0:
        rx = ((x & s) > 0).to(torch.int64)
        ry = ((y & s) > 0).to(torch.int64)
        d = d + (s * s) * ((3 * rx) ^ ry)

        # Rotate/flip according to Hilbert rules when ry == 0.
        mask = (ry == 0)
        flip = mask & (rx == 1)
        x_rot = torch.where(flip, side_m1 - x, x)
        y_rot = torch.where(flip, side_m1 - y, y)
        x = torch.where(mask, y_rot, x_rot)
        y = torch.where(mask, x_rot, y_rot)
        s >>= 1

    return d


@torch.no_grad()
def invert_permutation(order):
    """Build inverse permutation for batched permutation indices [B, N]."""
    order = order.to(torch.int64)
    bsz, num_points = order.shape
    inv = torch.empty_like(order)
    arange = torch.arange(num_points, device=order.device, dtype=torch.int64).unsqueeze(0).expand(bsz, num_points)
    inv.scatter_(dim=1, index=order, src=arange)
    return inv


@torch.no_grad()
def make_orders_from_xs(xs, grid=256):
    """
    Build two global orders from left/right image coordinates.
    xs: [B, 1, N, 4] with (x1, y1, x2, y2)
    Returns order1, inv1, order2, inv2, each [B, N].
    """
    assert xs.dim() == 4 and xs.size(1) == 1 and xs.size(-1) == 4
    x1y1 = xs[:, 0, :, 0:2]
    x2y2 = xs[:, 0, :, 2:4]
    lx, ly = x1y1[..., 0], x1y1[..., 1]
    rx, ry = x2y2[..., 0], x2y2[..., 1]

    # Hilbert code requires power-of-two side length.
    side = max(2, 1 << (int(grid) - 1).bit_length())
    ilx = _quantize01(lx, grid=side)
    ily = _quantize01(ly, grid=side)
    irx = _quantize01(rx, grid=side)
    iry = _quantize01(ry, grid=side)

    key1 = hilbert2d(ilx, ily, side)  # left-image order
    key2 = hilbert2d(irx, iry, side)  # right-image order

    order1 = torch.argsort(key1, dim=1).to(torch.int64)
    order2 = torch.argsort(key2, dim=1).to(torch.int64)
    inv1 = invert_permutation(order1)
    inv2 = invert_permutation(order2)
    return order1, inv1, order2, inv2


def gather_seq(x, order):
    """Gather batched sequence x [B, N, C] by permutation order [B, N]."""
    bsz, num_points, channels = x.shape
    idx = order.unsqueeze(-1).expand(bsz, num_points, channels)
    return x.gather(dim=1, index=idx)


def ungather_seq(x_sorted, inv):
    """Restore original order for x_sorted [B, N, C] with inverse index [B, N]."""
    bsz, num_points, channels = x_sorted.shape
    idx = inv.unsqueeze(-1).expand(bsz, num_points, channels)
    return x_sorted.gather(dim=1, index=idx)


class SE(nn.Module):
    def __init__(self, num_channels, reduction_ratio=2):
        super(SE, self).__init__()
        num_channels_reduced = num_channels // reduction_ratio
        self.conv0 = Conv2d(num_channels, num_channels,
                            kernel_size=1, stride=1, bias=True)
        self.in0 = nn.InstanceNorm2d(num_channels)
        self.bn0 = nn.BatchNorm2d(num_channels)
        self.reduction_ratio = reduction_ratio
        self.fc1 = nn.Linear(num_channels, num_channels_reduced, bias=True)
        self.fc2 = nn.Linear(num_channels_reduced, num_channels, bias=True)
        self.relu = nn.GELU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_tensor):
        batch_size, num_channels, H, W = input_tensor.size()
        x = self.in0(input_tensor)
        x = self.bn0(x)
        x = self.relu(x)
        input_tensor = self.conv0(x)
        squeeze_tensor = input_tensor.view(
            batch_size, num_channels, -1).mean(dim=2)

        fc_out_1 = self.relu(self.fc1(squeeze_tensor))
        fc_out_2 = self.sigmoid(self.fc2(fc_out_1))
        a, b = squeeze_tensor.size()

        output_tensor = torch.mul(input_tensor, fc_out_2.view(a, b, 1, 1))
        return output_tensor


class MBSE(nn.Module):
    expansion = 2

    def __init__(self, inplanes, planes, stride=1, bottleneck_width=64):
        super(MBSE, self).__init__()
        SE_channel = int(planes * (bottleneck_width / 64.))
        self.shot_cut = None
        if planes * 2 != inplanes:
            self.shot_cut = nn.Conv2d(inplanes, planes * 2, kernel_size=1)
        self.conv1 = nn.Conv2d(inplanes, SE_channel, kernel_size=1, bias=True)
        self.in1 = nn.InstanceNorm2d(inplanes, eps=1e-5)
        self.bn1 = nn.BatchNorm2d(inplanes)
        self.conv2 = SE(SE_channel)
        self.conv3 = nn.Conv2d(SE_channel, planes * 2, kernel_size=1, bias=True)
        self.in3 = nn.InstanceNorm2d(SE_channel, eps=1e-5)
        self.bn3 = nn.BatchNorm2d(SE_channel)
        self.conv_branch1_1 = nn.Sequential(
            nn.InstanceNorm2d(inplanes, eps=1e-3),
            nn.BatchNorm2d(inplanes),
            nn.GELU(),
            nn.Conv2d(inplanes, planes * 2, kernel_size=1),
        )
        self.conv_merge = nn.Sequential(
            nn.InstanceNorm2d(planes * 2, eps=1e-3),
            nn.BatchNorm2d(planes * 2),
            nn.GELU(),
            nn.Conv2d(planes * 2, planes * 2, kernel_size=1),
        )
        self.gelu = nn.GELU()

    def forward(self, x):

        out = self.in1(x)
        out = self.bn1(out)
        out = self.gelu(out)
        out = self.conv1(out)
        out = self.conv2(out)
        out = self.in3(out)
        out = self.bn3(out)
        out = self.conv3(out)
        branch_out = self.conv_branch1_1(x)

        if self.shot_cut:
            residual = self.shot_cut(x)
        else:
            residual = x
        out = out + branch_out + residual
        out = self.conv_merge(out)
        return out


def down_sampling(x, indices, features=None):
    """Keep the top half of correspondences for weighted eight-point estimation."""
    B, _, N, _ = x.size()

    indices = indices[:, :int(N * 0.5)]
    indices = indices.view(B, 1, -1, 1)

    with torch.no_grad():
        x_out = torch.gather(x[:, :, :, :4], dim=2, index=indices.repeat(1, 1, 1, 4))
    feature_out = torch.gather(features, dim=2, index=indices.repeat(1, 128, 1, 1))
    return x_out, feature_out


def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx[:, :, :]


class MLPs(nn.Module):
    def __init__(self, channels, out_channels=None):
        nn.Module.__init__(self)
        self.conv = nn.Sequential(
            nn.InstanceNorm2d(channels, eps=1e-3),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, out_channels, kernel_size=1),
        )

    def forward(self, x):
        out = self.conv(x)
        return out


def get_graph_feature(x, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx_out = knn(x, k=k)
    else:
        idx_out = idx
    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx_out + idx_base
    idx = idx.view(-1)
    _, num_dims, _ = x.size()
    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    feature = torch.cat((x, x - feature), dim=3).permute(0, 3, 1, 2).contiguous()
    return feature


class AFF(nn.Module):
    def __init__(self, channels=64, r=4):
        super(AFF, self).__init__()
        inter_channels = int(channels // r)
        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, residual):
        xa = x + residual
        xl = self.local_att(xa)
        xg = self.global_att(xa)
        xlg = xl + xg
        wei = self.sigmoid(xlg)
        xo = 2 * x * wei + 2 * residual * (1 - wei)
        return xo


class GNN(nn.Module):
    def __init__(self, knn_num=9, in_channel=128):
        super(GNN, self).__init__()
        self.knn_num = knn_num
        self.in_channel = in_channel
        self.mlp1 = MLPs(2 * in_channel, 2 * in_channel)
        self.change1 = MLPs(2 * in_channel, in_channel)
        self.change2 = MLPs(2 * in_channel, in_channel)
        self.aff = AFF(in_channel, 4)
        assert self.knn_num == 9 or self.knn_num == 6
        if self.knn_num == 9:
            self.conv = nn.Sequential(
                nn.Conv2d(self.in_channel * 2, self.in_channel * 2, (1, 3), stride=(1, 3)),
                nn.BatchNorm2d(self.in_channel * 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.in_channel * 2, self.in_channel * 2, (1, 3)),
                nn.BatchNorm2d(self.in_channel * 2),
                nn.ReLU(inplace=True),
            )
        if self.knn_num == 6:
            self.conv = nn.Sequential(
                nn.Conv2d(self.in_channel * 2, self.in_channel * 2, (1, 3), stride=(1, 3)),
                nn.BatchNorm2d(self.in_channel * 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.in_channel * 2, self.in_channel * 2, (1, 2)),
                nn.BatchNorm2d(self.in_channel * 2),
                nn.ReLU(inplace=True),
            )

    def forward(self, features):

        B, _, N, _ = features.shape
        out = get_graph_feature(features, k=self.knn_num)
        out_an = self.conv(out)
        out_an = self.change1(out_an)
        out_max = self.mlp1(out)
        out_max = out_max.max(dim=-1, keepdim=False)[0]
        out_max = out_max.unsqueeze(3)
        out_max = self.change2(out_max)
        out = self.aff(out_max, out_an)
        return out


class PointCN(nn.Module):
    def __init__(self, channels, out_channels=None):
        nn.Module.__init__(self)
        if not out_channels:
            out_channels = channels
        self.shot_cut = None
        if out_channels != channels:
            self.shot_cut = nn.Conv2d(channels, out_channels, kernel_size=1)
        self.conv = nn.Sequential(
            nn.InstanceNorm2d(channels, eps=1e-3),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, out_channels, kernel_size=1),
            nn.InstanceNorm2d(out_channels, eps=1e-3),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):

        out = self.conv(x)
        if self.shot_cut:
            out = out + self.shot_cut(x)
        else:
            out = out + x
        return out


class GDMHSA(nn.Module):
    def __init__(self, in_channels, out_channels, heads=4, sparse_ratio=0.5):
        super(GDMHSA, self).__init__()
        assert in_channels % heads == 0, "in_channels must be divisible by heads"
        self.heads = heads
        self.head_dim = in_channels // heads
        self.sparse_ratio = sparse_ratio
        self.temperature = nn.Parameter(torch.zeros(heads, 1, 1))

        self.graph1_conv = nn.Conv2d(2, in_channels, kernel_size=1)
        self.graph2_conv = nn.Conv2d(2, in_channels, kernel_size=1)

        self.q = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.k = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.v = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )
        self.sparse_gate = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, heads, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, PointCN1, x):
        q = self.q(PointCN1).squeeze(3)
        k = self.k(PointCN1).squeeze(3)
        v = self.v(PointCN1).squeeze(3)

        b, c, n = q.shape
        q = q.view(b, self.heads, self.head_dim, n)
        k = k.view(b, self.heads, self.head_dim, n)
        v = v.view(b, self.heads, self.head_dim, n)

        graph_1_coordinates = x[:, :2, :, :]
        graph_2_coordinates = x[:, 2:4, :, :]
        graph_1 = self.graph1_conv(graph_1_coordinates)
        graph_2 = self.graph2_conv(graph_2_coordinates)
        graph_context = (graph_1 + graph_2).squeeze(3).view(b, self.heads, self.head_dim, n)

        scale = self.head_dim ** -0.5
        temp = F.softplus(self.temperature) + 1e-6
        graph_context_position = torch.matmul(q, graph_context.transpose(-1, -2))
        attn = torch.matmul(q, k.transpose(-1, -2))
        attn = (attn + graph_context_position) * scale * temp

        if self.sparse_ratio is not None and self.sparse_ratio < 1.0:
            gate = self.sparse_gate(PointCN1).squeeze(3).mean(dim=-1)
            gate = 0.2 + 0.8 * gate
            min_k = 4 if self.head_dim >= 4 else self.head_dim
            k_top = (self.head_dim * self.sparse_ratio * gate).clamp(min=min_k, max=self.head_dim).long()

            if (k_top < self.head_dim).any():
                max_k = int(k_top.max().item())
                max_k = max(1, min(max_k, self.head_dim))
                _, idx_max = torch.topk(attn, k=max_k, dim=-1, largest=True, sorted=True)
                ranks = torch.arange(max_k, device=attn.device).view(1, 1, 1, -1)
                keep_src = (ranks < k_top.unsqueeze(-1).unsqueeze(-1))
                mask = torch.zeros_like(attn, dtype=torch.bool)
                mask.scatter_(-1, idx_max, keep_src.expand_as(idx_max))
                attn = torch.where(mask, attn, torch.full_like(attn, float('-inf')))

        attn = F.softmax(attn, dim=-1)
        output = torch.matmul(attn, v).reshape(b, c, n).unsqueeze(3)
        return output


class MSFFN(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=4):
        super(MSFFN, self).__init__()
        inter_channels = int(in_channels // reduction)

        self.conv_in = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.local_att = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels,
                      kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.GELU(),
            nn.Conv2d(inter_channels, in_channels,
                      kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(in_channels),
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, inter_channels,
                      kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.GELU(),
            nn.Conv2d(inter_channels, in_channels,
                      kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(in_channels),
        )
        self.global_att_max = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(in_channels, inter_channels,
                      kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.GELU(),
            nn.Conv2d(inter_channels, in_channels,
                      kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(in_channels),
        )
        self.global_att_topk = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels,
                      kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.GELU(),
            nn.Conv2d(inter_channels, in_channels,
                      kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(in_channels),
        )
        self.sigmoid = nn.Sigmoid()

        self.conv_out = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        input_conv = self.conv_in(x)

        scale1 = self.local_att(input_conv)
        scale2 = self.global_att(input_conv)
        scale3 = self.global_att_max(input_conv)
        stat_src = input_conv.squeeze(3)
        k = max(1, int(stat_src.shape[2] * 0.25))
        topk_vals = torch.topk(stat_src, k=k, dim=2, largest=True, sorted=False)[0]
        pool_topk = topk_vals.mean(dim=2, keepdim=True).unsqueeze(3)
        scale4 = self.global_att_topk(pool_topk)
        scale_out = scale1 + scale2 + scale3 + scale4
        scale_out = self.sigmoid(scale_out)
        output_conv = self.conv_out(scale_out)
        out = output_conv + input_conv
        out = out + x
        return out


class GroupBiMamba(nn.Module):
    """Process each channel group in the Hilbert order of its corresponding image."""

    def __init__(self, d_model, d_state=8, expand=1):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for two-way grouping"
        self.half = d_model // 2
        self.mamba_f = Mamba(d_model=self.half, d_state=d_state, expand=expand)
        self.mamba_b = Mamba(d_model=self.half, d_state=d_state, expand=expand)

    def forward(self, seq, order1=None, inv1=None, order2=None, inv2=None):

        bsz, num_points, _ = seq.shape
        identity = torch.arange(num_points, device=seq.device, dtype=torch.int64).unsqueeze(0).expand(bsz, num_points)
        if order1 is None:
            order1 = identity
        if order2 is None:
            order2 = identity
        if inv1 is None:
            inv1 = invert_permutation(order1)
        if inv2 is None:
            inv2 = invert_permutation(order2)

        half1, half2 = torch.split(seq, self.half, dim=-1)

        half1_sorted = gather_seq(half1, order1)
        half2_sorted = gather_seq(half2, order2)
        y_f = self.mamba_f(half1_sorted)
        y_b = self.mamba_b(half2_sorted)
        y_f = ungather_seq(y_f, inv1)
        y_b = ungather_seq(y_b, inv2)
        y = torch.cat([y_f, y_b], dim=-1)
        return y


class GDoMambaBlock(nn.Module):
    """Grouped dual-order Mamba block; inputs are [B, C, N, 1]."""

    def __init__(self, channels, d_state=8, expand=1):
        super(GDoMambaBlock, self).__init__()
        self.norm = nn.LayerNorm(channels)
        self.mamba = GroupBiMamba(
            d_model=channels,
            d_state=d_state,
            expand=expand
        )

    def forward(self, x, order1=None, inv1=None, order2=None, inv2=None):
        residual = x.transpose(1, 2).squeeze(-1).contiguous()
        seq = self.norm(residual)
        out = self.mamba(seq, order1, inv1, order2, inv2)
        out = (residual + out).transpose(1, 2).unsqueeze(-1)
        return out


class CMMF(nn.Module):
    """Reusable multi-branch fusion: base concat path + adaptive gated mix."""

    def __init__(self, in_channels, out_channels, max_branches, projector_branch_counts,
                 d_state=8, expand=1,
                 residual_source_idx=None, query_source_idx=-1):
        super(CMMF, self).__init__()
        assert max_branches > 0, "max_branches must be > 0"
        self.max_branches = max_branches
        self.residual_source_idx = residual_source_idx
        self.query_source_idx = query_source_idx
        self.mamba_branches = nn.ModuleList([
            GDoMambaBlock(
                in_channels, d_state=d_state, expand=expand
            )
            for _ in range(max_branches)
        ])
        self.projectors = nn.ModuleDict()
        self.gates = nn.ModuleDict()
        for branch_count in projector_branch_counts:
            in_dim = in_channels * branch_count
            self.projectors[str(branch_count)] = nn.Sequential(
                nn.Conv2d(in_dim, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            self.gates[str(branch_count)] = nn.Sequential(
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, branch_count, kernel_size=1, bias=True),
            )
            nn.init.zeros_(self.gates[str(branch_count)][-1].weight)
            nn.init.zeros_(self.gates[str(branch_count)][-1].bias)

        if in_channels != out_channels:
            self.mix_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        else:
            self.mix_proj = nn.Identity()

        self.mix_refine = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.mix_alpha = nn.Parameter(torch.full((1,), 0.1))

        self.mamba_fuse_refine = GDoMambaBlock(
            out_channels, d_state=d_state, expand=expand
        )

    def forward(self, features, order1=None, inv1=None, order2=None, inv2=None):
        branch_count = len(features)
        if branch_count == 0 or branch_count > self.max_branches:
            raise ValueError(f"invalid branch_count={branch_count}, max_branches={self.max_branches}")
        projector_key = str(branch_count)
        if projector_key not in self.projectors:
            raise ValueError(f"no projector configured for branch_count={branch_count}")

        fused_inputs = []
        for idx, feat in enumerate(features):
            fused_inputs.append(self.mamba_branches[idx](feat, order1, inv1, order2, inv2))

        if self.query_source_idx < 0:
            query_idx = branch_count - 1
        else:
            query_idx = self.query_source_idx
        if query_idx >= branch_count:
            raise ValueError(f"query_source_idx={query_idx} out of range for branch_count={branch_count}")
        query = fused_inputs[query_idx]

        fused_base = self.projectors[projector_key](torch.cat(fused_inputs, dim=1))
        weights = torch.softmax(self.gates[projector_key](query), dim=1)
        fused_mix = torch.zeros_like(fused_inputs[0])
        for idx, feat in enumerate(fused_inputs):
            fused_mix = fused_mix + weights[:, idx:idx + 1] * feat
        fused_mix = self.mix_proj(fused_mix)

        delta = self.mix_refine(torch.cat([fused_base, fused_mix], dim=1))
        fused = fused_base + self.mix_alpha * delta
        fused = self.mamba_fuse_refine(fused, order1, inv1, order2, inv2)
        if self.residual_source_idx is not None:
            if self.residual_source_idx >= branch_count:
                raise ValueError(
                    f"residual_source_idx={self.residual_source_idx} out of range for branch_count={branch_count}"
                )
            fused = fused + fused_inputs[self.residual_source_idx]
        return fused


class trans(nn.Module):
    def __init__(self, dim1, dim2):
        nn.Module.__init__(self)
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)


class OAFilter(nn.Module):
    def __init__(self, channels, points, out_channels=None):
        nn.Module.__init__(self)
        if not out_channels:
            out_channels = channels
        self.shot_cut = None
        if out_channels != channels:
            self.shot_cut = nn.Conv2d(channels, out_channels, kernel_size=1)
        self.conv1 = nn.Sequential(
            nn.InstanceNorm2d(channels, eps=1e-3),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, out_channels, kernel_size=1),
            trans(1, 2))

        self.conv2 = nn.Sequential(
            nn.BatchNorm2d(points),
            nn.ReLU(),
            nn.Conv2d(points, points, kernel_size=1)
        )
        self.conv3 = nn.Sequential(
            trans(1, 2),
            nn.InstanceNorm2d(out_channels, eps=1e-3),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):

        out = self.conv1(x)
        out = out + self.conv2(out)
        out = self.conv3(out)
        if self.shot_cut:
            out = out + self.shot_cut(x)
        else:
            out = out + x
        return out


class diff_pool(nn.Module):
    def __init__(self, in_channel, output_points):
        nn.Module.__init__(self)
        self.output_points = output_points
        self.conv = nn.Sequential(
            nn.InstanceNorm2d(in_channel, eps=1e-3),
            nn.BatchNorm2d(in_channel),
            nn.ReLU(),
            nn.Conv2d(in_channel, output_points, kernel_size=1))

    def forward(self, x):
        embed = self.conv(x)
        S = torch.softmax(embed, dim=2).squeeze(3)
        out = torch.matmul(x.squeeze(3), S.transpose(1, 2)).unsqueeze(3)
        return out


class diff_unpool(nn.Module):
    def __init__(self, in_channel, output_points):
        nn.Module.__init__(self)
        self.output_points = output_points
        self.conv = nn.Sequential(
            nn.InstanceNorm2d(in_channel, eps=1e-3),
            nn.BatchNorm2d(in_channel),
            nn.ReLU(),
            nn.Conv2d(in_channel, output_points, kernel_size=1))

    def forward(self, x_geo, x_down):
        embed = self.conv(x_geo)
        S = torch.softmax(embed, dim=1).squeeze(3)
        out = torch.matmul(x_down.squeeze(3), S).unsqueeze(3)
        return out


class DP_OA_DOP_block(nn.Module):
    def __init__(self, channels, l2_nums, num):
        nn.Module.__init__(self)
        self.down1 = diff_pool(channels, l2_nums)
        self.l2 = []
        for _ in range(num):
            self.l2.append(OAFilter(channels, l2_nums))
        self.up1 = diff_unpool(channels, l2_nums)
        self.l2 = nn.Sequential(*self.l2)

    def forward(self, pre):
        x_down = self.down1(pre)
        x2 = self.l2(x_down)
        x_up = self.up1(pre, x2)
        return x_up


class GDSC(nn.Module):
    def __init__(self, channels, heads=4, sparse_ratio=0.6):
        super(GDSC, self).__init__()
        self.gdmhsa = GDMHSA(channels, channels, heads=heads, sparse_ratio=sparse_ratio)
        self.ln1 = nn.LayerNorm(channels, eps=1e-6)
        self.msffn = MSFFN(channels, channels)
        self.ln2 = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, feature, Position_feature):
        attn_feature = self.gdmhsa(feature, Position_feature)
        attn_feature = attn_feature + feature

        attn_feature_ln1 = attn_feature.squeeze(3).transpose(-1, -2)
        attn_feature_ln1 = self.ln1(attn_feature_ln1)
        attn_feature_ln1 = attn_feature_ln1.transpose(-1, -2).unsqueeze(3)

        ffn_feature = self.msffn(attn_feature_ln1)
        ffn_feature_ln2 = ffn_feature.squeeze(3).transpose(-1, -2)
        ffn_feature_ln2 = self.ln2(ffn_feature_ln2)
        ffn_feature_ln2 = ffn_feature_ln2.transpose(-1, -2).unsqueeze(3)

        out = attn_feature_ln1 + ffn_feature_ln2

        return out


class StageNet(nn.Module):
    def __init__(self, i, net_channels, input_channel, clusters, isInit=False, knn_num=9,
                 mamba_expand=1):
        nn.Module.__init__(self)
        channels = net_channels
        self.conv1 = nn.Conv2d(input_channel, channels, kernel_size=1)
        if not isInit:
            self.conv641 = nn.Conv2d(channels, channels, kernel_size=1)
            self.conv642 = nn.Conv2d(channels, channels, kernel_size=1)
            self.conv643 = nn.Conv2d(channels, channels, kernel_size=1)
            self.temporal_cmmf = CMMF(
                in_channels=channels,
                out_channels=channels,
                max_branches=3 + i,
                projector_branch_counts=(3 + i,),
                d_state=8,
                expand=mamba_expand,
                query_source_idx=2
            )

            self.PointCN_256_128 = PointCN(256, 128)
            self.conv644 = None
            self.init_se = None
            if i == 1:
                self.conv644 = nn.Conv2d(channels, channels, kernel_size=1)
                self.init_se = SE(channels)

        self.l1_1_1 = PointCN(channels)
        self.gdsc1 = GDSC(channels)

        self.l1_1_2 = PointCN(channels)
        self.l1_1_3 = PointCN(channels)

        self.GNN = GNN(knn_num, channels)
        self.geo = DP_OA_DOP_block(channels, clusters, 3)

        self.l1_2_1 = PointCN(2 * channels, channels)
        self.l1_2_2 = PointCN(channels)

        self.gdsc2 = GDSC(channels)
        self.l1_2_3 = PointCN(channels)

        self.output = nn.Conv2d(channels, 1, kernel_size=1)
        self.linear1 = nn.Conv2d(channels, 2, kernel_size=1)

    def forward(self, data, xs, i, x_last=None, x_last2=None, init_out=None,
                order1=None, inv1=None, order2=None, inv2=None):

        batch_size, num_pts = data.shape[0], data.shape[2]
        x1_1 = self.conv1(data)

        if x_last is not None:

            x1_1_64 = self.conv643(x1_1)
            x_last_64 = self.conv641(x_last)
            x_last2_64 = self.conv642(x_last2)
            fuse_inputs = [x1_1_64, x_last_64, x_last2_64]
            if init_out is not None and i == 1 and self.conv644 is not None:
                init_out_64 = self.conv644(init_out)
                init_out_64 = self.init_se(init_out_64)
                fuse_inputs.append(init_out_64)
            fused = self.temporal_cmmf(
                fuse_inputs, order1=order1, inv1=inv1, order2=order2, inv2=inv2
            )

            x1_1 = torch.cat([x1_1, fused], dim=1)
            x1_1 = self.PointCN_256_128(x1_1)

        x1_1_1 = self.l1_1_1(x1_1)

        x1_1_1 = self.gdsc1(x1_1_1, data)
        x1_1_2 = self.l1_1_2(x1_1_1)
        x1_1_3 = self.l1_1_3(x1_1_2)
        x1_1 = x1_1_3

        x1_1 = self.GNN(x1_1)

        x2 = self.geo(x1_1)
        x2_out = torch.cat([x1_1, x2], dim=1)

        x1_2_1 = self.l1_2_1(x2_out)
        x1_2_2 = self.l1_2_2(x1_2_1)
        x1_2_2 = self.gdsc2(x1_2_2, data)
        x1_2_3 = self.l1_2_3(x1_2_2)
        out = x1_2_3

        logits = torch.squeeze(torch.squeeze(self.output(out), 3), 1)
        _, indices = torch.sort(logits, dim=-1, descending=True)

        x_out, feature_out = down_sampling(xs, indices, out)
        w = self.linear1(feature_out)
        e_hat = weighted_8points(x_out, w)
        x1, x2 = xs[:, 0, :, :2], xs[:, 0, :, 2:4]
        e_hat_norm = e_hat
        residual = batch_episym(x1, x2, e_hat_norm).reshape(
            batch_size, 1, num_pts, 1)

        return logits, e_hat, residual, out, x1_1


class RMSCNet(nn.Module):
    def __init__(self):
        nn.Module.__init__(self)
        self.iter_num = 2
        self.oa_clusters = 150
        stage_expand = 1
        fuse_expand = 2
        self.stage_init = StageNet(
            0, 128, 4, self.oa_clusters, isInit=True, knn_num=6,
            mamba_expand=stage_expand)
        self.stage_iters = [StageNet(
            i_num, 128, 6, self.oa_clusters, isInit=False, knn_num=6,
            mamba_expand=stage_expand
        ) for i_num in range(self.iter_num)]
        self.stage_iters = nn.Sequential(*self.stage_iters)

        self.stage_cmmf = CMMF(
            in_channels=128,
            out_channels=128,
            max_branches=3,
            projector_branch_counts=(3,),
            d_state=8,
            expand=fuse_expand,
            residual_source_idx=2,
            query_source_idx=2
        )
        self.M1 = MBSE(128, 128 // 2, 1)
        self.M2 = MBSE(128, 128 // 2, 1)

        self.covn = nn.Conv2d(128, 1, kernel_size=1)
        self.linear1 = nn.Conv2d(128, 2, kernel_size=1)

    def forward(self, data):
        order1, inv1, order2, inv2 = make_orders_from_xs(data['xs'], grid=256)

        input = data['xs'].transpose(1, 3)
        res_weights, res_e_hat = [], []
        stage_out = []

        logits, e_hat, residual, out, x_last = self.stage_init(
            input, data['xs'], 0, order1=order1, inv1=inv1, order2=order2, inv2=inv2)
        stage_out.append(out)
        init_out = out
        res_weights.append(logits), res_e_hat.append(e_hat)
        for i in range(self.iter_num):
            logits, e_hat, residual, out, x_last = self.stage_iters[i](
                torch.cat([input, residual.detach(), torch.relu(torch.tanh(logits)).reshape(residual.shape).detach()],
                          dim=1), data['xs'], i, x_last, out, init_out,
                order1=order1, inv1=inv1, order2=order2, inv2=inv2)
            res_weights.append(logits), res_e_hat.append(e_hat)
            stage_out.append(out)

        sub_l_input = self.stage_cmmf(
            [stage_out[0], stage_out[1], stage_out[2]],
            order1=order1, inv1=inv1, order2=order2, inv2=inv2
        )
        fused_features = self.M2(self.M1(sub_l_input))
        feature_out = self.covn(fused_features)
        logits = torch.squeeze(torch.squeeze(feature_out, 3), 1)
        _, indices = torch.sort(logits, dim=-1, descending=True)
        x_out, feature_out = down_sampling(data['xs'], indices, fused_features)
        w = self.linear1(feature_out)
        e_hat = weighted_8points(x_out, w)
        res_weights.append(logits), res_e_hat.append(e_hat)
        return res_weights, res_e_hat


def batch_symeig(X):
    X = X.cpu()
    b, d, _ = X.size()
    bv = X.new(b, d, d)
    for batch_idx in range(X.shape[0]):
        e, v = torch.linalg.eigh(X[batch_idx, :, :].squeeze(), UPLO='L')
        bv[batch_idx, :, :] = v
    bv = bv.cuda()
    return bv


def weighted_8points(x_in, logits):
    mask = logits[:, 0, :, 0]
    weights = logits[:, 1, :, 0]

    mask = torch.sigmoid(mask)
    weights = torch.exp(weights) * mask
    weights = weights / (torch.sum(weights, dim=-1, keepdim=True) + 1e-5)

    x_shp = x_in.shape

    x_in = x_in.squeeze(1)

    xx = torch.reshape(x_in, (x_shp[0], x_shp[2], 4)).permute(0, 2, 1)

    X = torch.stack([
        xx[:, 2] * xx[:, 0], xx[:, 2] * xx[:, 1], xx[:, 2],
        xx[:, 3] * xx[:, 0], xx[:, 3] * xx[:, 1], xx[:, 3],
        xx[:, 0], xx[:, 1], torch.ones_like(xx[:, 0])
    ], dim=1).permute(0, 2, 1)
    wX = torch.reshape(weights, (x_shp[0], x_shp[2], 1)) * X
    XwX = torch.matmul(X.permute(0, 2, 1), wX)

    v = batch_symeig(XwX)
    e_hat = torch.reshape(v[:, :, 0], (x_shp[0], 9))

    e_hat = e_hat / torch.norm(e_hat, dim=1, keepdim=True)
    return e_hat
