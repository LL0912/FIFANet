from utils import MODELS
import torch.nn as nn
from mmseg.models.necks.fpn import FPN
from mmseg.models.decode_heads.fpn_head import FPNHead
from ..build_model import build_model
from ..utils.wrapper import resize
MODELS.register_module(module=FPN,name="FPN")
MODELS.register_module(module=FPNHead,name="FPNHead")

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
    
@MODELS.register_module(name="PVT")
class PVTModel (nn.Module):
    # @configurable
    def __init__(self,backbone,neck,decode_head):
        super(PVTModel, self).__init__()
        self.backbone=build_model(backbone)
        self.neck=build_model(neck)
        self.decode_head=build_model(decode_head)

       
            
    def forward(self,x):
        size=x.shape[2:]
        out=self.backbone(x)
        out=self.neck(out)
        out=self.decode_head(out)
        out=resize(out, size=size, mode='bilinear', align_corners=False)
        return out
    


# @MODELS.register_module(name="PVT_freq")
class PVTfreqModel (nn.Module):
    # @configurable
    def __init__(self,backbone,neck,decode_head):
        super(PVTfreqModel, self).__init__()
        self.backbone=build_model(backbone)
        self.neck=build_model(neck)
        #print the class name of the neck
        print(self.neck.__class__.__name__)
        self.decode_head=build_model(decode_head)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.decode_head=build_model(decode_head)

    def forward(self,x):
        size=x.shape[2:]
        out=self.backbone(x) #spatical: [64,32,16,8] channel:[64,128,256,512]
        fusion_all=self.neck(out)#channel:[128,128,128,128],
        fusion_all=tuple(list(fusion_all[::-1]))
        out=self.decode_head(fusion_all)
        out=resize(out, size=size, mode='bilinear', align_corners=False)
        return out
    

@MODELS.register_module(name="PVT_freq")
class PVTfreqModelv2 (nn.Module):
    # @configurable
    def __init__(self,backbone,neck,decode_head,input_channels, init_channels):
        super(PVTfreqModelv2, self).__init__()

        self.conv_init=nn.Conv2d(input_channels, init_channels, 1, 1)
        self.backbone=build_model(backbone)
        self.neck=build_model(neck)
        self.decode_head=build_model(decode_head)
        
        
    def forward(self,x):
        size=x.shape[2:]
        residule=self.conv_init(x)
        out=self.backbone(x) #spatical: [64,32,16,8] channel:[64,128,256,512]
        fusion_all=self.neck(out)#channel:[128,128,128,128],
        out=self.decode_head(fusion_all,residule)
        return out

# @MODELS.register_module(name="PVT_freq")
class PVTfreqFuseModel(nn.Module):
    """
    加了不同尺度间的注意力，融合多尺度的信息
    """
    # @configurable
    def __init__(self,backbone,neck,fuse_scale,decode_head):
        super(PVTfreqFuseModel, self).__init__()
        self.backbone=build_model(backbone)
        self.neck=build_model(neck)
        self.fuse_scale=build_model(fuse_scale)
        self.decode_head=build_model(decode_head)
        
    def forward(self,x):
        size=x.shape[2:]
        out=self.backbone(x) #spatical: [64,32,16,8] channel:[64,128,256,512]
        fusion_all=self.neck(out)#channel:[128,128,128,128],
        fusion_all=self.fuse_scale(fusion_all)#[8,16,32,64]
        fusion_all=tuple(list(fusion_all[::-1]))#[64,32,16,8]
        out=self.decode_head(fusion_all)
        out=resize(out, size=size, mode='bilinear', align_corners=False)
        return out

