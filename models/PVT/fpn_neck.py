"""
Independent FPN (Feature Pyramid Network) Neck and FPNHead Decode Head.

Architecture follows the mmseg paradigm:
- FPN: lateral convs + top-down pathway → multi-scale feature pyramid
- FPNHead: feature refinement + classifier on fused multi-scale features

Backbone outputs (PVT-tiny): 4 scales at stride [4, 8, 16, 32], channels [64, 128, 320, 512]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import MODELS


@MODELS.register_module(name="FPN_Neck")
class FPN(nn.Module):
    """
    Feature Pyramid Network.

    Takes backbone multi-scale features and builds a feature pyramid
    with top-down pathway and lateral connections.

    Args:
        in_channels (list[int]): Number of input channels per scale.
        out_channels (int): Number of output channels for all pyramid levels.
        num_outs (int): Number of output scales.
        start_level (int): Index of the smallest backbone feature to use (0-indexed).
        end_level (int): Index of the largest backbone feature to use (exclusive).
        add_extra_convs (bool): Whether to add extra conv layers on top.
        extra_convs_on_inputs (bool): If True, extra convs are on the original
            backbone outputs before lateral convs.
        relu_before_extra (bool): Whether to apply ReLU before extra convs.
        no_norm_on_lateral (bool): Whether to omit BN on lateral convs.
        norm_cfg (dict|None): Normalization config, e.g. dict(type='BN').
        act_cfg (dict|None): Activation config, e.g. dict(type='ReLU').
        upsample_cfg (dict|None): Upsample config, e.g. dict(mode='bilinear').
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_outs,
                 start_level=0,
                 end_level=-1,
                 add_extra_convs=False,
                 extra_convs_on_inputs=False,
                 relu_before_extra=False,
                 no_norm_on_lateral=False,
                 norm_cfg=None,
                 act_cfg=None,
                 upsample_cfg=dict(mode='bilinear')):
        super(FPN, self).__init__()
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.relu_before_extra = relu_before_extra
        self.no_norm_on_lateral = no_norm_on_lateral
        self.upsample_cfg = upsample_cfg

        if end_level == -1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= self.num_ins - start_level
        else:
            self.backbone_end_level = end_level
            assert end_level <= len(in_channels)
            assert num_outs == end_level - start_level

        self.start_level = start_level
        self.end_level = end_level

        # ---- lateral convolutions (1x1 conv) ----
        self.lateral_convs = nn.ModuleList()
        for i in range(self.start_level, self.backbone_end_level):
            l_conv = nn.Conv2d(in_channels[i], out_channels, kernel_size=1)
            self.lateral_convs.append(l_conv)

        # ---- post-hoc 3x3 conv per output level ----
        self.fpn_convs = nn.ModuleList()
        for i in range(self.start_level, self.backbone_end_level):
            fpn_conv = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ) if not no_norm_on_lateral else nn.Conv2d(
                out_channels, out_channels, kernel_size=3, padding=1)

            self.fpn_convs.append(fpn_conv)

        # ---- extra convs for additional output levels ----
        self.add_extra_convs = add_extra_convs
        extra_levels = num_outs - self.backbone_end_level + self.start_level
        if self.add_extra_convs and extra_levels > 0:
            self.extra_convs = nn.ModuleList()
            for i in range(extra_levels):
                if i == 0 and self.extra_convs_on_inputs:
                    in_channels_extra = self.in_channels[self.backbone_end_level - 1]
                else:
                    in_channels_extra = out_channels
                extra_conv = nn.Sequential(
                    nn.Conv2d(in_channels_extra, out_channels, kernel_size=3,
                              stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                self.extra_convs.append(extra_conv)

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, inputs):
        """
        Args:
            inputs (list[Tensor]): Backbone multi-scale features, ordered from
                the largest resolution (earliest stage) to the smallest.

        Returns:
            list[Tensor]: FPN output features, length = num_outs.
        """
        assert len(inputs) == len(self.in_channels)

        # ---- 1. Lateral connections ----
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        # ---- 2. Top-down pathway ----
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=prev_shape, **self.upsample_cfg)

        # ---- 3. Post-hoc 3x3 convs ----
        outs = [
            self.fpn_convs[i](laterals[i])
            for i in range(used_backbone_levels)
        ]

        # ---- 4. Extra output levels (if needed) ----
        if self.num_outs > len(outs):
            if not self.add_extra_convs:
                # Pad with downsampled versions of the last output
                for i in range(self.num_outs - len(outs)):
                    outs.append(F.max_pool2d(outs[-1], kernel_size=1, stride=2))
            else:
                if self.extra_convs_on_inputs:
                    orig = inputs[self.backbone_end_level - 1]
                    outs.append(self.extra_convs[0](orig))
                else:
                    outs.append(self.extra_convs[0](outs[-1]))
                for i in range(1, self.num_outs - len(outs) + 1):
                    if self.relu_before_extra:
                        outs.append(self.extra_convs[i](F.relu(outs[-1])))
                    else:
                        outs.append(self.extra_convs[i](outs[-1]))

        return outs


@MODELS.register_module(name="FPNHead_Neck")
class FPNHead(nn.Module):
    """
    FPN Decode Head.

    Takes FPN outputs, fuses multi-scale features, and produces per-pixel predictions.

    Design follows the mmseg FPNHead but is an independent implementation:
    - Each FPN level goes through a lightweight feature refinement (conv block)
    - All levels are upsampled to the same stride (typically stride 4)
    - Concatenated and passed through a classifier

    Args:
        in_channels (list[int]): Number of input channels from FPN per scale.
        channels (int): Internal feature channels for refinement blocks.
        num_classes (int): Number of segmentation classes.
        dropout_ratio (float): Dropout probability before the classifier.
        norm_cfg (dict|None): Normalization layer config.
        act_cfg (dict|None): Activation config.
        in_index (list[int]): Which FPN indices to use. Default: all.
        input_transform (str): How to combine multi-scale features.
            'multiple_select': process each scale separately, then combine.
        align_corners (bool): Align corners flag for upsample.
    """

    def __init__(self,
                 in_channels,
                 channels,
                 num_classes,
                 dropout_ratio=0.1,
                 norm_cfg=None,
                 act_cfg=None,
                 in_index=None,
                 input_transform='multiple_select',
                 align_corners=False):
        super(FPNHead, self).__init__()
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.channels = channels
        self.num_classes = num_classes
        self.dropout_ratio = dropout_ratio
        self.input_transform = input_transform
        self.align_corners = align_corners

        if in_index is None:
            self.in_index = list(range(len(in_channels)))
        else:
            self.in_index = in_index

        # ---- Per-scale refinement blocks ----
        # Each scale gets: 3x3 Conv → BN → ReLU
        self.convs = nn.ModuleList()
        for i in range(len(in_channels)):
            self.convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels[i], channels, kernel_size=3,
                              padding=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                )
            )

        # ---- Dropout ----
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else nn.Identity()

        # ---- Classifier ----
        num_input_channels = channels * len(self.in_index)
        self.conv_seg = nn.Conv2d(num_input_channels, num_classes, kernel_size=1)

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _transform_inputs(self, inputs):
        """
        Select and combine inputs according to in_index and input_transform.
        """
        if self.input_transform == 'multiple_select':
            # Select specific FPN levels
            selected = [inputs[i] for i in self.in_index]
            return selected
        else:
            raise ValueError(
                f"Unsupported input_transform: {self.input_transform}")

    def forward(self, inputs):
        """
        Args:
            inputs (list[Tensor]): FPN output features (length = num_outs).

        Returns:
            Tensor: Segmentation logits at the largest-resolution scale.
        """
        # ---- 1. Select which FPN levels to use ----
        x = self._transform_inputs(inputs)

        # ---- 2. Per-scale refinement ----
        refined = []
        target_size = x[0].shape[2:]  # largest resolution
        for i, feat in enumerate(x):
            feat = self.convs[i](feat)
            if feat.shape[2:] != target_size:
                feat = F.interpolate(
                    feat, size=target_size, mode='bilinear',
                    align_corners=self.align_corners)
            refined.append(feat)

        # ---- 3. Concatenate multi-scale features ----
        out = torch.cat(refined, dim=1)

        # ---- 4. Dropout + classifier ----
        out = self.dropout(out)
        out = self.conv_seg(out)

        return out
