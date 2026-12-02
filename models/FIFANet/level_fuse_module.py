from .freq_fuse import lowSpiralGuidedFuse
import torch.nn as nn





class LevelFuseModule(nn.Module):
    #级联
    def __init__(self,in_channels,compress_channels,compressed_already=False):
        super().__init__()
        self.compressed_already=compressed_already
        self.crossattn_list = nn.ModuleList()
        self.conv_list = nn.ModuleList()
        if not self.compressed_already:
            self.compressed_layer = nn.ModuleList()
        for i,ich in enumerate(in_channels):
            if not self.compressed_already:
                self.compressed_layer.append(nn.Sequential(
                    nn.Conv2d(ich, compress_channels, 1),
                    nn.BatchNorm2d(compress_channels),
                    nn.ReLU(inplace=False)
                ))
            if i<len(in_channels)-1:
                self.crossattn_list.append(lowSpiralGuidedFuse(compress_channels, n_heads=8, n_points=4,fuse_mode="spatial"))

            self.conv_list.append(nn.Sequential(
                    nn.Conv2d(compress_channels, compress_channels, 1, 1),
                    nn.BatchNorm2d(compress_channels),
                    nn.ReLU(inplace=False)
                ))


    def forward(self, inputs):
        if not self.compressed_already:
            for i in range(len(inputs)):
                inputs[i] = self.compressed_layer[i](inputs[i])
        
        for i in range(len(inputs) - 1, 0, -1):
            inputs[i - 1] = self.crossattn_list[i - 1](inputs[i - 1], inputs[i])
        
        for i in range(len(inputs)):
            inputs[i] = self.conv_list[i](inputs[i])
            
        return inputs