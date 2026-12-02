import torch
import torch.nn as nn
import torch.nn.functional as F




class LowFreqExtractor(nn.Module):
    def __init__(self,out_channels):
        super().__init__()
        self.dwconv = nn.Conv2d(out_channels, out_channels,kernel_size=3,stride=1,padding=1,groups=out_channels,bias=False)
        self.avgpool = nn.AvgPool2d(kernel_size=3,stride=1,padding=1)
        

    def forward(self, x):
        x = self.dwconv(x)
        x = self.avgpool(x)
        return x


class SimpleConvFreqDecomposeBlock(nn.Module):
    def __init__(self, in_channels,compress_channels):
        super().__init__()
        """
        基于卷积的频率分解
        """
        self.level = len(in_channels)
        self.adaptive_module=nn.ModuleList()
        self.conv_module=nn.ModuleList()
        self.freq_att=nn.ModuleList()
        self.attention_modules = nn.ModuleList()
        for i in range(self.level):
            self.adaptive_module.append(nn.Conv2d(in_channels[-1-i], compress_channels, kernel_size=1, bias=False))
            self.conv_module.append(LowFreqExtractor(compress_channels)) 
            
        # Generate channel attention
            self.attention_modules.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(compress_channels,compress_channels // 16, 1, bias=False),
                nn.ReLU(),
                nn.Conv2d(compress_channels // 16, compress_channels, 1, bias=False)))
            

    def forward(self,x):
        fusion_all=[]
        assert len(x)==self.level
        for i in range(self.level):
            x[-1-i] = self.adaptive_module[i](x[-1-i])
            low=self.conv_module[i](x[-1-i])
            high=x[-1-i]-low
            atten_low=self.attention_modules[i](low)
            fuse = high * torch.sigmoid(atten_low)
            fusion_all.append(fuse)
        fusion_all = fusion_all[::-1]
        return fusion_all