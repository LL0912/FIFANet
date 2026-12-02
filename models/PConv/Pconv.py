"""
MSHNet + PConv
---------------
Integration of Pinwheel-shaped Convolution (PConv) into MSHNet.

Configuration:
    - conv_init: original 1x1 input projection
    - encoder_0 first convolution: PConv(k=4)
    - encoder_0 second convolution: PConv(k=3)
    - all subsequent MSHNet encoder/decoder blocks remain unchanged

This file is intended as a standalone replacement/model definition.
The ChannelAttention and SpatialAttention implementations are included
so that the file can run independently.

Reference:
    MSHNet: https://github.com/BIT-RuiLiu/MSHNet
    PConv:  https://github.com/JN-Yang/PConv-SDloss-Data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import MODELS

# ============================================================
# PConv
# ============================================================

def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else \
            [d * (x - 1) + 1 for x in k]

    if p is None:
        p = k // 2 if isinstance(k, int) else \
            [x // 2 for x in k]

    return p


class Conv(nn.Module):
    """Conv-BN-SiLU block used by the PConv implementation."""

    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None,
                 g=1, d=1, act=True):
        super().__init__()

        self.conv = nn.Conv2d(
            c1, c2, k, s,
            autopad(k, p, d),
            groups=g,
            dilation=d,
            bias=False
        )
        self.bn = nn.BatchNorm2d(c2)

        self.act = (
            self.default_act
            if act is True
            else act
            if isinstance(act, nn.Module)
            else nn.Identity()
        )

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class PConv(nn.Module):
    """
    Pinwheel-shaped Convolution.

    Four asymmetric-padding branches are used:
        horizontal: (1, k)
        vertical:   (k, 1)

    Their outputs are concatenated and fused by a 2x2 convolution.

    Args:
        c1: input channels
        c2: output channels
        k:  kernel/fanleaf length, e.g. 4 or 3
        s:  stride
    """

    def __init__(self, c1, c2, k, s=1):
        super().__init__()

        if c2 % 4 != 0:
            raise ValueError(
                f"PConv requires c2 divisible by 4, got c2={c2}"
            )

        # Four asymmetric padding directions
        p = [
            (k, 0, 1, 0),
            (0, k, 0, 1),
            (0, 1, k, 0),
            (1, 0, 0, k)
        ]

        self.pad = nn.ModuleList([
            nn.ZeroPad2d(padding=p[g])
            for g in range(4)])

        self.cw = Conv(
            c1, c2 // 4, (1, k), s=s, p=0)

        self.ch = Conv(
            c1, c2 // 4, (k, 1), s=s, p=0)

        self.cat = Conv(
            c2, c2, 2, s=1, p=0)

    def forward(self, x):
        yw0 = self.cw(self.pad[0](x))
        yw1 = self.cw(self.pad[1](x))

        yh0 = self.ch(self.pad[2](x))
        yh1 = self.ch(self.pad[3](x))

        out = torch.cat(
            [yw0, yw1, yh0, yh1],
            dim=1
        )

        return self.cat(out)



class ChannelAttention(nn.Module):
    """Channel attention used in MSHNet-style ResNet blocks."""

    def __init__(self, channel, reduction=16):
        super().__init__()

        mid = max(channel // reduction, 1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channel, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.fc(y)
        return y


class SpatialAttention(nn.Module):
    """Spatial attention used in MSHNet-style ResNet blocks."""

    def __init__(self, kernel_size=7):
        super().__init__()

        if kernel_size not in (3, 7):
            raise ValueError(
                "kernel_size must be 3 or 7"
            )

        padding = 3 if kernel_size == 7 else 1

        self.conv = nn.Conv2d(
            2, 1,
            kernel_size,
            padding=padding,
            bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        y = torch.cat([avg_out, max_out], dim=1)

        return self.sigmoid(self.conv(y))


class ResNet(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace = True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None

        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.ca(out) * out
        out = self.sa(out) * out
        out += residual
        out = self.relu(out)
        return out


class ResNet_PConv(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResNet_PConv, self).__init__()

        # 原 conv1 → PConv(k=4)
        self.conv1 = PConv(in_channels,out_channels,k=4,s=stride)
        # 原 conv2 → PConv(k=3)
        self.conv2 = PConv(out_channels,out_channels,k=3,s=1)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                            nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride),
                            nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None
            

        # 完全沿用 MSHNet
        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.ca(out) * out
        out = self.sa(out) * out
        out += residual
        out = self.relu(out)
        return out

@MODELS.register_module(name="PConv")
class MSHNet_PConv(nn.Module):
    def __init__(self,input_channels=1,block=ResNet_PConv,warm_epoch=5):
        super().__init__()
        param_channels = [16, 32, 64, 128, 256]
        param_blocks = [2, 2, 2, 2]
        self.warm_epoch=warm_epoch
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up_4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.up_8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
        self.conv_init = nn.Conv2d(input_channels, param_channels[0], 1, 1)
        self.encoder_0 = ResNet_PConv(param_channels[0],param_channels[0])
        self.encoder_1 = self._make_layer(param_channels[0], param_channels[1], block, param_blocks[0])
        self.encoder_2 = self._make_layer(param_channels[1], param_channels[2], block, param_blocks[1])
        self.encoder_3 = self._make_layer(param_channels[2], param_channels[3], block, param_blocks[2])
        
        self.middle_layer = self._make_layer(param_channels[3], param_channels[4], block, param_blocks[3])
        
        self.decoder_3 = self._make_layer(param_channels[3]+param_channels[4], param_channels[3], block, param_blocks[2])
        self.decoder_2 = self._make_layer(param_channels[2]+param_channels[3], param_channels[2], block, param_blocks[1])
        self.decoder_1 = self._make_layer(param_channels[1]+param_channels[2], param_channels[1], block, param_blocks[0])
        self.decoder_0 = self._make_layer(param_channels[0]+param_channels[1], param_channels[0], block)

        self.output_0 = nn.Conv2d(param_channels[0], 1, 1)
        self.output_1 = nn.Conv2d(param_channels[1], 1, 1)
        self.output_2 = nn.Conv2d(param_channels[2], 1, 1)
        self.output_3 = nn.Conv2d(param_channels[3], 1, 1)
        self.final = nn.Conv2d(4, 1, 3, 1, 1)

    def _make_layer(self, in_channels, out_channels, block, block_num=1):
        layer = []        
        layer.append(block(in_channels, out_channels))
        for _ in range(block_num-1):
            layer.append(block(out_channels, out_channels))
        return nn.Sequential(*layer)

    def forward(self, x, epoch):
        if epoch>=self.warm_epoch:
            warm_flag=True
        else:
            warm_flag=False
        x_e0 = self.encoder_0(self.conv_init(x))
        x_e1 = self.encoder_1(self.pool(x_e0))
        x_e2 = self.encoder_2(self.pool(x_e1))
        x_e3 = self.encoder_3(self.pool(x_e2))

        x_m = self.middle_layer(self.pool(x_e3))

        x_d3 = self.decoder_3(torch.cat([x_e3, self.up(x_m)], 1))
        x_d2 = self.decoder_2(torch.cat([x_e2, self.up(x_d3)], 1))
        x_d1 = self.decoder_1(torch.cat([x_e1, self.up(x_d2)], 1))
        x_d0 = self.decoder_0(torch.cat([x_e0, self.up(x_d1)], 1))

        
        if warm_flag:
            mask0 = self.output_0(x_d0)
            mask1 = self.output_1(x_d1)
            mask2 = self.output_2(x_d2)
            mask3 = self.output_3(x_d3)
            output = self.final(torch.cat([mask0, self.up(mask1), self.up_4(mask2), self.up_8(mask3)], dim=1))
            return [mask0, mask1, mask2, mask3], output
    
        else:
            output = self.output_0(x_d0)
            return [], output


