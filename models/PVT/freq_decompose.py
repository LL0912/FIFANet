import torch.nn as nn
import torch
import numpy as np
import torch.nn.functional as F
from pytorch_wavelets import DWTForward
from pytorch_wavelets import DWTInverse
from .freq_fuse import lowSpiralGuidedFuse
from utils import MODELS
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


@MODELS.register_module(name="convFreqDecompose")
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

@MODELS.register_module(name="convFreqDecomposeBlock")
class convFreqDecomposeBlock(nn.Module):
    def __init__(self, in_channels,compressed_channels,lowpass_kernel=5,highpass_kernel=3,up_group=1,scale_factor=1, encoder_kernel=3,encoder_dilation=1,n_heads=8, n_points=4):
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
            self.convfreq_decompose.append(convFreqDecompose(compressed_channels,lowpass_kernel,highpass_kernel,up_group,scale_factor,encoder_kernel,encoder_dilation))
            self.freq_att.append(lowSpiralGuidedFuse(compressed_channels,n_heads,n_points))

    def forward(self,x):
        fusion_all=[]
        assert len(x)==self.level
        for i in range(self.level):
            out=self.conv_module[i](x[-1-i])
            low_f,high_f=self.convfreq_decompose[i](out)
            fuse=self.freq_att[i](low_f,high_f)
            fusion_all.append(fuse)
        return fusion_all



class ConvDWT(nn.Module):  # DWT: (B,C,H,W) -> (B,4C,H/2,W/2), no parameters are learnable
    def __init__(self, wave='haar', mode='zero'):
        super(ConvDWT, self).__init__()
        # one-level DWT
        self.dwt_forward = DWTForward(J=1, wave=wave, mode=mode)

    def forward(self, x):
        # input size: x (B, C, H, W)
        with torch.cuda.amp.autocast(enabled=False):
            if x.dtype != torch.float32:
                x = x.float()
            Yl, Yh = self.dwt_forward(x)
        b, c, h, w = x.shape
        # Yl (B, C, H/2, W/2) for low-frequency LL
        # List Yh for high-frequency from each level of DWT
        # Yh[0] (B, C, 3, H/2, W/2) for high-frequency LH,HL,HH

        Yh = Yh[0].transpose(1, 2).reshape(Yh[0].shape[0], -1, Yh[0].shape[3], Yh[0].shape[4])

        # output size: output (B, 4C, H/2, W/2)
        output = torch.cat((Yl, Yh), dim=1)
        output = F.interpolate(output, size=(h // 2, w // 2), mode='bilinear', align_corners=False)
        return output

class ConvIDWT(nn.Module):  # IDWT
    def __init__(self, wave='haar', mode='zero'):
        super(ConvIDWT, self).__init__()
        self.dwt_inverse = DWTInverse(wave=wave, mode=mode)

    def forward(self, low_freqs, high_freqs):
        # low_freqs: (B, C, H/2, W/2)
        # high_freqs: (B, 3C, H/2, W/2)
        B, C, H, W = low_freqs.shape

        high_freqs = high_freqs.reshape(B, C, 3, H, W)

        with torch.cuda.amp.autocast(enabled=False):
            reconstruction = self.dwt_inverse((low_freqs, [high_freqs.float()]))
        reconstruction = F.interpolate(reconstruction, size=(2 * H, 2 * W), mode='bilinear', align_corners=False)

        return reconstruction
    

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7, bn_before_sigmoid=False):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.bn_before_sigmoid = bn_before_sigmoid
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        if bn_before_sigmoid:
            self.bn = nn.BatchNorm2d(1)
            self.bn.bias.data.fill_(0)
            self.bn.bias.requires_grad = False
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)

        if self.bn_before_sigmoid:
            x = self.bn(x)
        return self.sigmoid(x)

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1   = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)
    
class dwtFreqDecompose(nn.Module): # Low-frequency Guided Feature Purification
    def __init__(self, in_channels, wave='haar', mode='symmetric', with_gauss=True, gauss_gate=0.5):
        super(dwtFreqDecompose, self).__init__()
        self.dwt = ConvDWT(wave=wave, mode=mode)
        self.idwt = ConvIDWT(wave=wave, mode=mode)
        self.with_gauss = with_gauss
        self.gauss_gate = gauss_gate

        self.attention = SpatialAttention()
        if self.with_gauss:
            self.gaussian_filter = LearnableGaussianFilterBank(kernel_size=3, num_filters=1, num_channels=3 * in_channels)

    def forward(self, x):
        B, C, H, W = x.shape
        dwt_out = self.dwt(x)  # (B, 4C, H/2, W/2)

        LL = dwt_out[:, :C, :, :]
        Yh = dwt_out[:, C:, :, :]

        # low-frequency guided modulation of high-frequency
        att = self.attention(LL)  # (B, 1, H/2, W/2)
        Yh = Yh * att

        if self.with_gauss: # Gaussian Filter for high-frequency
            Yh_blurred = self.gaussian_filter(Yh)
            mask = (Yh.abs() < self.gauss_gate).float()
            Yh = Yh * (1 - mask) + Yh_blurred * mask

        x_rec = self.idwt(LL, Yh) # (B, C, H, W)
        return x_rec
    
class LearnableGaussianFilterBank(nn.Module):
    def __init__(self, kernel_size, num_filters, num_channels):
        super(LearnableGaussianFilterBank, self).__init__()
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        self.C = num_channels
        self.padding = kernel_size // 2  # Padding size to maintain input size

        # Create learnable parameters for sigmas
        self.sigmas = nn.ParameterList([nn.Parameter(torch.tensor([1.0])) for _ in range(num_filters)])

    def forward(self, x):
        # Apply Gaussian filters using convolution
        weights = [self._gaussian_kernel(self.kernel_size, sigma).repeat(self.C, 1, 1, 1) for sigma in self.sigmas]
        filtered_outputs = [F.conv2d(F.pad(x, (self.padding,self.padding,self.padding,self.padding), mode='replicate')
                                     , weight.to(x.device), groups=self.C) for weight in weights]
        return torch.cat(filtered_outputs, dim=1)

    def _gaussian_kernel(self, kernel_size, sigma):
        # Create a 2D Gaussian kernel with learnable sigma as tensors
        kernel = torch.zeros(1, 1, kernel_size, kernel_size)
        center = kernel_size // 2
        for i in range(kernel_size):
            for j in range(kernel_size):
                kernel[:, :, i, j] = torch.exp(-((i - center) ** 2 + (j - center) ** 2) / (2 * sigma ** 2))

        return kernel / kernel.sum() # normalization
    

@MODELS.register_module(name="dwtFreqDecomposeBlock")
class dwtFreqDecomposeBlock(nn.Module):
    def __init__(self, in_channels,compressed_channels):
        super().__init__()
        """
        基于卷积的频率分解
        """
        self.level = len(in_channels)
        self.convfreq_decompose=nn.ModuleList()
        self.conv_module=nn.ModuleList()
        
        for i in range(self.level):
            self.conv_module.append(ConvModule(in_channels[-1-i],compressed_channels,1))
            self.convfreq_decompose.append(dwtFreqDecompose(compressed_channels))
            
    def forward(self,x):
        fusion_all=[]
        assert len(x)==self.level
        for i in range(self.level):
            out=self.conv_module[i](x[-1-i])
            fuse=self.convfreq_decompose[i](out)
            fusion_all.append(fuse)
        return fusion_all