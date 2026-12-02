
from ..NSFPN.SFS_MSDeformAttn.ops.modules import MSDeformAttn_for_sfs
import torch
import torch.nn as nn
import math
from utils import MODELS

class ConvModule(nn.Module):
    """Simplified ConvModule (Conv -> BN -> ReLU)"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, norm=True, activation=True):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not norm)]
        if norm:
            layers.append(nn.BatchNorm2d(out_channels))
        if activation:
            layers.append(nn.ReLU(inplace=False))
        self.module = nn.Sequential(*layers)

    def forward(self, x):
        return self.module(x)
    
@MODELS.register_module(name="lowSpiralGuidedFuse")
class lowSpiralGuidedFuse(nn.Module):
    def __init__(self, dim, n_heads=8, n_points=4,fuse_mode="freq"):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_points = n_points
        self.fuse_mode=fuse_mode
        self.query_Conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
        self.key_Conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )

        self.shared_offsets_residual = nn.Parameter(torch.zeros(n_heads, n_points, 2))
        # generate uniform spiral-aware sampling pattern, and register it as buffer
        fixed_bias = generate_structured_grid(n_heads, n_points, n_levels=1, base_radius=1.0, radius_step=1.0)
        self.register_buffer("offset_base", fixed_bias.view(1, 1, n_heads, 1, n_points, 2))

        # LayerNorm on flattened features
        self.query_norm = nn.LayerNorm(dim)
        self.key_norm = nn.LayerNorm(dim)
        self.out_norm = nn.LayerNorm(dim)

        self.attn = MSDeformAttn_for_sfs(
            d_model=dim,
            n_levels=1,
            n_heads=n_heads,
            n_points=n_points
        )
        

    def forward(self, query_feat, key_feat):
        """
        low_f: [B, C, H, W]
        high_f: [B, C, H, W]
        输入相同维度的低频和高频的特征图，输出低频特征图的融合结果,由低频引导高频上的的信息
        """
        B, C, H1, W1 = query_feat.shape
        _, _, H2, W2 = key_feat.shape
        
        query_feat = self.query_Conv(query_feat)
        key_feat = self.key_Conv(key_feat)


        offsets_residual = self.shared_offsets_residual

        shared_offsets = self.offset_base.view(self.n_heads, 1, self.n_points, 2) + offsets_residual.view(self.n_heads, 1, self.n_points, 2)
        offsets = shared_offsets.view(1, 1, self.n_heads, 1, self.n_points, 2).expand(B, H1 * W1, -1, -1, -1, -1)

        # flatten & transpose to [B, HW, C]
        query = query_feat.flatten(2).transpose(1, 2)       # [B, H1*W1, C]
        kv = key_feat.flatten(2).transpose(1, 2)            # [B, H2*W2, C]
        query = self.query_norm(query)
        kv = self.key_norm(kv)

        spatial_shapes = torch.tensor([[H2, W2]], device=key_feat.device, dtype=torch.long)
        level_start_index = torch.tensor([0], device=key_feat.device, dtype=torch.long)

        # generate normalized reference points for each query position, both shapes: [H1, W1]
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(0.5 / H1, 1 - 0.5 / H1, H1, device=query_feat.device),
            torch.linspace(0.5 / W1, 1 - 0.5 / W1, W1, device=query_feat.device),
            indexing='ij'
        )
        reference_points = torch.stack((grid_x, grid_y), -1)  # [H1, W1, 2]
        reference_points = reference_points.view(1, H1 * W1, 1, 2).repeat(B, 1, 1, 1)  # [B, H1*W1, 1, 2]

        # run deformable attention
        attn = self.attn(
            query=query,
            reference_points=reference_points,
            input_flatten=kv,
            input_spatial_shapes=spatial_shapes,
            input_level_start_index=level_start_index,
            sampling_offsets=offsets
        )  # [B, H1*W1, C]
        if self.fuse_mode=="freq":
            out = kv + query * attn
            out = self.out_norm(out).transpose(1, 2).reshape(B, C, H1, W1)
        elif self.fuse_mode=="spatial":
            out = query + query * attn
            out = self.out_norm(out).transpose(1, 2).reshape(B, C, H1, W1)
        return out


def generate_structured_grid(n_heads, n_points, n_levels=1, base_radius=1.0, radius_step=1.0):
    """
    Initialization of spiral-aware sampling pattern.

    parameters:
    - n_heads: number of attention heads
    - n_points: number of sampling points of each head
    - n_levels: number of feature levels, default=1
    - base_radius: initial radius of sampling point
    - radius_step: radial step between consecutive points of each head

    return:
    - grid: Tensor, [n_heads, n_levels, n_points, 2]
    """
    offsets = []
    for h in range(n_heads):
        head_offsets = []
        delta_theta = 2 * math.pi * h / n_heads  # initial angle of each head
        for i in range(n_points):
            theta = 2 * math.pi * i / n_points + delta_theta
            r = base_radius + i * radius_step
            dx = r * math.cos(theta)
            dy = r * math.sin(theta)
            head_offsets.append([dx, dy])
        offsets.append(head_offsets)

    grid = torch.tensor(offsets, dtype=torch.float32)
    grid = grid.unsqueeze(1).repeat(1, n_levels, 1, 1)  # [n_heads, n_levels, n_points, 2]
    return grid

def generate_cross_grid(n_heads, n_levels=1, radius=1.0):
    """
    生成十字形（Cross）采样偏移网格

    参数:
    - n_heads: 注意力头数量
    - n_levels: 特征层数量
    - radius: 偏移半径（采样点与中心距离）

    返回:
    - grid: Tensor, [n_heads, n_levels, n_points, 2]
    """
    # 十字结构偏移（中心点 + 上下左右）
    base_offsets = torch.tensor([
        [0.0, 0.0],   # 中心
        [0.0, radius], # 上
        [0.0, -radius],# 下
        [radius, 0.0], # 右
        [-radius, 0.0] # 左
    ], dtype=torch.float32)

    n_points = base_offsets.shape[0]
    
    # 对每个头可以加一个旋转角度偏移（可选）
    offsets = []
    for h in range(n_heads):
        # 可以在这里加入头偏移旋转，如果不需要则直接使用 base_offsets
        offsets.append(base_offsets)

    grid = torch.stack(offsets, dim=0)          # [n_heads, n_points, 2]
    grid = grid.unsqueeze(1).repeat(1, n_levels, 1, 1)  # [n_heads, n_levels, n_points, 2]

    return grid


@MODELS.register_module(name="lowSpiralGuidedFusesSpatialBlock")
class lowSpiralGuidedFusesSpatialBlock(nn.Module):
    def __init__(self, in_channels,out_channels, n_heads=8, n_points=4,fuse_mode="spatial"):
        super().__init__()
        self.crossattn_list = nn.ModuleList()
        self.num_levels=len(in_channels)-1
        self.fpn_conv= nn.ModuleList()
        for i in range(self.num_levels):
            crossattn = lowSpiralGuidedFuse(dim=in_channels[i], n_heads=n_heads, n_points=n_points,fuse_mode=fuse_mode)
            self.crossattn_list.append(crossattn)
        for i in range(self.num_levels+1):
            fpn_conv = ConvModule(out_channels, out_channels, 3, padding=1)
            self.fpn_conv.append(fpn_conv)
    def forward(self, outs):
        for i in range(self.num_levels-1,0,-1):
            outs[i] = self.crossattn_list[i](outs[i+1],outs[i])
        outs = [self.fpn_conv[i](outs[i]) for i in range(len(outs))]
        return outs

