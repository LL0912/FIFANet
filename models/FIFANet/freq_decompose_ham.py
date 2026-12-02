import torch.nn as nn
import torch
import numpy as np
import torch.nn.functional as F
from .freq_fuse import lowSpiralGuidedFuse

def carafe(x, normed_mask, kernel_size, group=1, up=1):
            b, c, h, w = x.shape
            _, m_c, m_h, m_w = normed_mask.shape

            # assert m_c == kernel_size ** 2 * up ** 2
            assert m_h == up * h
            assert m_w == up * w
            pad = kernel_size // 2
            # print(pad)
            pad_x = F.pad(x, pad=[pad] * 4, mode='reflect')
            # print(pad_x.shape)
            unfold_x = F.unfold(pad_x, kernel_size=(kernel_size, kernel_size), stride=1, padding=0)
            # unfold_x = unfold_x.reshape(b, c, 1, kernel_size, kernel_size, h, w).repeat(1, 1, up ** 2, 1, 1, 1, 1)
            unfold_x = unfold_x.reshape(b, c * kernel_size * kernel_size, h, w)
            unfold_x = F.interpolate(unfold_x, scale_factor=up, mode='nearest')
            # normed_mask = normed_mask.reshape(b, 1, up ** 2, kernel_size, kernel_size, h, w)
            unfold_x = unfold_x.reshape(b, c, kernel_size * kernel_size, m_h, m_w)
            normed_mask = normed_mask.reshape(b, 1, kernel_size * kernel_size, m_h, m_w)
            res = unfold_x * normed_mask
            # test
            # res[:, :, 0] = 1
            # res[:, :, 1] = 2
            # res[:, :, 2] = 3
            # res[:, :, 3] = 4
            res = res.sum(dim=2).reshape(b, c, m_h, m_w)
            # res = F.pixel_shuffle(res, up)
            # print(res.shape)
            # print(res)
            return res
def hamming2D(M, N):
    """
    生成二维Hamming窗

    参数：
    - M：窗口的行数
    - N：窗口的列数

    返回：
    - 二维Hamming窗
    """
    # 生成水平和垂直方向上的Hamming窗
    # hamming_x = np.blackman(M)
    # hamming_x = np.kaiser(M)
    hamming_x = np.hamming(M)
    hamming_y = np.hamming(N)
    # 通过外积生成二维Hamming窗
    hamming_2d = np.outer(hamming_x, hamming_y)
    return hamming_2d



class convFreqDecompose(nn.Module):
    def __init__(self, compressed_channels,lowpass_kernel=5,highpass_kernel=3,up_group=1,scale_factor=1, encoder_kernel=3,encoder_dilation=1):
        super().__init__()
        self.lowpass_kernel = lowpass_kernel
        self.highpass_kernel = highpass_kernel
        self.scale_factor = scale_factor
        self.up_group = up_group
        self.encoder_kernel=encoder_kernel
        self.encoder_dilation=encoder_dilation
        self.compressed_channels=compressed_channels 
        self.content_encoder = nn.Conv2d( 
            self.compressed_channels,
            lowpass_kernel ** 2 * self.up_group * self.scale_factor * self.scale_factor,
            self.encoder_kernel,
            padding=int((self.encoder_kernel - 1) * self.encoder_dilation / 2),
            dilation=self.encoder_dilation,
            groups=1)#低通滤波
        self.content_encoder2 = nn.Conv2d( 
                self.compressed_channels,
                highpass_kernel ** 2 * self.up_group * self.scale_factor * self.scale_factor,
                self.encoder_kernel,
                padding=int((self.encoder_kernel - 1) * self.encoder_dilation / 2),
                dilation=self.encoder_dilation,
                groups=1)#高通滤波
        lowpass_pad=0
        highpass_pad=0
        self.register_buffer('hamming_lowpass', torch.FloatTensor(hamming2D(lowpass_kernel + 2 * lowpass_pad, lowpass_kernel + 2 * lowpass_pad))[None, None,])
        self.register_buffer('hamming_highpass', torch.FloatTensor(hamming2D(highpass_kernel + 2 * highpass_pad, highpass_kernel + 2 * highpass_pad))[None, None,])
    def kernel_normalizer(self, mask, kernel, scale_factor=None, hamming=1):
        if scale_factor is not None:
            mask = F.pixel_shuffle(mask, self.scale_factor) #scalefactor决定了空间维度的变化
        n, mask_c, h, w = mask.size()
        mask_channel = int(mask_c / float(kernel**2)) # group
        # mask = mask.view(n, mask_channel, -1, h, w)
        # mask = F.softmax(mask, dim=2, dtype=mask.dtype)
        # mask = mask.view(n, mask_c, h, w).contiguous()

        mask = mask.view(n, mask_channel, -1, h, w)
        mask = F.softmax(mask, dim=2, dtype=mask.dtype)
        mask = mask.view(n, mask_channel, kernel, kernel, h, w)
        mask = mask.permute(0, 1, 4, 5, 2, 3).view(n, -1, kernel, kernel)
        # mask = F.pad(mask, pad=[padding] * 4, mode=self.padding_mode) # kernel + 2 * padding
        mask = mask * hamming
        mask /= mask.sum(dim=(-1, -2), keepdims=True)
        # print(hamming)
        # print(mask.shape)
        mask = mask.view(n, mask_channel, h, w, -1)
        mask =  mask.permute(0, 1, 4, 2, 3).view(n, -1, h, w).contiguous()
        return mask
    def forward(self, x):     
        lowpass_mask = self.content_encoder(x)
        mask_low=self.kernel_normalizer(lowpass_mask, self.lowpass_kernel, hamming=self.hamming_lowpass)
        low_feature=carafe(x, mask_low, self.lowpass_kernel, self.up_group, 1)
        highpass_mask = self.content_encoder2(x)
        mask_high=self.kernel_normalizer(highpass_mask, self.highpass_kernel, hamming=self.hamming_highpass)
        high_feature=x+x-carafe(x, mask_high, self.highpass_kernel, self.up_group, 1)
        return low_feature,high_feature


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


class ComplexConvFreqDecomposeSimpleBlock(nn.Module):
    def __init__(self, in_channels,compressed_channels,lowpass_kernel=5,highpass_kernel=3,up_group=1,scale_factor=1, encoder_kernel=3,encoder_dilation=1,atten_type="channel"):
        super().__init__()
        """
        基于卷积的频率分解
        """
        self.level = len(in_channels)
        self.convfreq_decompose=nn.ModuleList()
        self.conv_module=nn.ModuleList()
        self.attention_modules=nn.ModuleList()
        self.atten_type=atten_type
        for i in range(self.level):
            self.conv_module.append(ConvModule(in_channels[-1-i],compressed_channels,1))
            self.convfreq_decompose.append(convFreqDecompose(compressed_channels,lowpass_kernel,highpass_kernel,up_group,scale_factor,encoder_kernel,encoder_dilation))
            if self.atten_type=="channel":
                self.attention_modules.append(nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(compressed_channels,compressed_channels // 16, 1, bias=False),
                    nn.ReLU(),
                    nn.Conv2d(compressed_channels // 16, compressed_channels, 1, bias=False)))
            elif self.atten_type=="spatial":
                self.attention_modules.append(nn.Sequential(
                    nn.Conv2d(2,1,3,padding=1,bias=False),
                    nn.Sigmoid()))

         

    def forward(self,x):
        fusion_all=[]
        assert len(x)==self.level
        for i in range(self.level):
            out=self.conv_module[i](x[-1-i])
            low_f,high_f=self.convfreq_decompose[i](out)
            if self.atten_type=="channel":
                atten_low=self.attention_modules[i](low_f)
                fuse = high_f * torch.sigmoid(atten_low)
                # atten_high=self.attention_modules[i](high_f)
                # fuse = low_f * torch.sigmoid(atten_high)

                # atten_low=self.attention_modules[i](low_f)
                # atten_high=self.attention_modules[i](high_f)
                # fuse = high_f * torch.sigmoid(atten_low) + low_f * torch.sigmoid(atten_high)
            elif self.atten_type=="spatial":
                avg_out = torch.mean(low_f, dim=1, keepdim=True)
                max_out, _ = torch.max(low_f, dim=1, keepdim=True)
                atten_map=self.attention_modules[i](torch.cat([avg_out,max_out],dim=1))
                fuse = high_f * atten_map
            fusion_all.append(fuse)
        fusion_all = fusion_all[::-1]
        return fusion_all


class ComplexConvFreqDecomposeSpiralAttenBlock(nn.Module):
    def __init__(self, in_channels,compressed_channels,lowpass_kernel=5,highpass_kernel=3,up_group=1,scale_factor=1, encoder_kernel=3,encoder_dilation=1,n_heads=8, n_points=4,atten_type="channel"):
        super().__init__()
        """
        基于卷积的频率分解
        """
        self.level = len(in_channels)
        self.convfreq_decompose=nn.ModuleList()
        self.conv_module=nn.ModuleList()
        self.freq_att=nn.ModuleList()
   
        for i in range(self.level):
            self.conv_module.append(ConvModule(in_channels[-1-i],compressed_channels,1))
            self.convfreq_decompose.append(convFreqDecompose(compressed_channels,lowpass_kernel,highpass_kernel,up_group,scale_factor,encoder_kernel,encoder_dilation,atten_type=atten_type))
            self.freq_att.append(lowSpiralGuidedFuse(compressed_channels,n_heads,n_points))

    def forward(self,x):
        fusion_all=[]
        assert len(x)==self.level
        for i in range(self.level):
            out=self.conv_module[i](x[-1-i])
            low_f,high_f=self.convfreq_decompose[i](out)
            fuse=self.freq_att[i](low_f,high_f)
            fusion_all.append(fuse)
        fusion_all = fusion_all[::-1]
        return fusion_all



