import torchvision
import torch
from torch import nn
from torch.nn import init
import copy
import math
from models.utils import pooling
from models.utils.feature_block import PatchShuffle, FeatureClothErase, FeatureClothErase2, FeatureRenorm
from models.utils.nonlocal_blocks import CADecouple
from models.utils.pdecouple import LayerScale_Block_CA, LayerScale_Block_CA_2
from models.utils.maskpooling import ClothMaskPooling
from IPython import embed
from torch.nn.modules import Dropout, Linear, LayerNorm, MultiheadAttention, ModuleList, Module
from torch import Tensor
from typing import Optional, Any, Union, Callable
from models.attnblock import POSNEGMultiheadSelfAttention, MultiheadSelfAttention, NoWeightSelfAttention
import torch.nn.functional as F
class ResNet50(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        resnet50 = torchvision.models.resnet50(pretrained=True)
        if config.MODEL.RES4_STRIDE == 1:
            resnet50.layer4[0].conv2.stride=(1, 1)
            resnet50.layer4[0].downsample[0].stride=(1, 1) 
        # self.base = nn.Sequential(*list(resnet50.children())[:-2])

        self.bn = nn.BatchNorm1d(config.MODEL.FEATURE_DIM)
        init.normal_(self.bn.weight.data, 1.0, 0.02)
        init.constant_(self.bn.bias.data, 0.0)   

        if config.notrainbn ==1:
            for module in resnet50.modules():
                if isinstance(module, torch.nn.BatchNorm2d) or isinstance(module, torch.nn.BatchNorm1d):
                    module.momentum = 0  # running mean/variance 업데이트 정지
                    # for param in [module.weight, module.bias]:  # gamma(beta), beta(bias)
                    #     if param is not None:
                    #         param.requires_grad = True
            
            self.bn.momentum = 0
        elif config.notrainbn == 2:
            for module in resnet50.modules():
                if isinstance(module, torch.nn.BatchNorm2d) or isinstance(module, torch.nn.BatchNorm1d):
                    module.momentum = 0  # running mean/variance 업데이트 정지
                    for param in [module.weight, module.bias]:  # gamma(beta), beta(bias)
                        if param is not None:
                            param.requires_grad = False
            self.bn.momentum = 0
            for param in [self.bn.weight, self.bn.bias]:
                if param is not None:
                    param.requires_grad = False
        

        in_channel_dict = {'layer1': 64, 'layer2': 512, 'layer3': 1024, 'layer4': 2048}
        in_channel_dict_attn = {'layer1': 256, 'layer2': 512, 'layer3': 1024, 'layer4': 2048}
        if config.image_cross != "" and config.testmode !='ffsmse':
            if config.testmode == 'noweight':
                self.self_attn = NoWeightSelfAttention(in_channel_dict_attn[config.image_cross], dropout=0.1, batch_first=True, config = config)
            else:
                self.self_attn = MultiheadAttention(in_channel_dict_attn[config.image_cross], 4, dropout=0.1, batch_first=True)
            self.dropout1 = Dropout(0.1)

        # resnet50 detailed parts
        self.conv1 = resnet50.conv1
        self.bn1 = resnet50.bn1
        self.relu = resnet50.relu
        self.maxpool = resnet50.maxpool
        self.layer1 = resnet50.layer1
        self.layer2 = resnet50.layer2
        self.layer3 = resnet50.layer3
        self.layer4 = resnet50.layer4
        # self.fc = resnet50.fc

        # patch shuffle block
        self.patchshuffle_block = PatchShuffle(patch_size=8, threshold=0.95)

        if config.MODEL.POOLING.NAME == 'avg':
            self.globalpooling = nn.AdaptiveAvgPool2d(1)
        elif config.MODEL.POOLING.NAME == 'max':
            self.globalpooling = nn.AdaptiveMaxPool2d(1)
        elif config.MODEL.POOLING.NAME == 'gem':
            self.globalpooling = pooling.GeMPooling(p=config.MODEL.POOLING.P)
        elif config.MODEL.POOLING.NAME == 'maxavg':
            self.globalpooling = pooling.MaxAvgPooling()
        elif config.MODEL.POOLING.NAME == 'maxavgpow':
            self.globalpooling = pooling.MaxAvgPoolingPow()
        else:
            raise KeyError("Invalid pooling: '{}'".format(config.MODEL.POOLING.NAME))


        self.use_lc = config.LOSS.USE_LC
        if (config.TRAIN.SELFATTN or config.TRAIN.POSNEGSELFATTN) and config.LOSS.USE_LC:
            self.bn2 = nn.BatchNorm1d(config.MODEL.FEATURE_DIM)
            init.normal_(self.bn2.weight.data, 1.0, 0.02)
            init.constant_(self.bn2.bias.data, 0.0)
        if self.config.concat:
            self.crit = nn.CrossEntropyLoss()
        else:
            self.crit = nn.MSELoss()



    
    def _cross_block(self, x):
        
        if self.training:

            if self.config.testmode == 'ffsmse':
                x_cross = torch.zeros_like(x)
                x_cross[::2] = x[1::2] 
                x_cross[1::2] = x[::2]
                loss = self.crit(x, x_cross)
                x_cross_out = x_cross
                x_out = x
                return x_out, x_cross_out, loss
            
            sh = x.shape
            y = x.reshape(sh[0], sh[1], -1).transpose(1,2)
            y_out, _ = self.self_attn(y, y, y, need_weights=False)
            y_cross = torch.zeros_like(y)
            y_cross[::2] = y[1::2] 
            y_cross[1::2] = y[::2]

            if self.config.image_cross_mode == 'cyy':
                y_cross_out, _ = self.self_attn(y_cross, y, y, need_weights=False)
                loss = self.crit(y_cross_out, y_out)
            elif self.config.image_cross_mode == 'ycc':
                y_cross_out, _ = self.self_attn(y, y_cross, y_cross, need_weights=False) 
                if not self.config.concat:
                    loss = self.crit(y_cross_out, y_out)
                else: loss = 0
            elif self.config.image_cross_mode == 'all':
                y_cross_out1, _ = self.self_attn(y_cross, y, y, need_weights=False)
                y_cross_out2, _ = self.self_attn(y, y_cross, y_cross, need_weights=False) 
                loss = self.crit(y_cross_out1, y_out)
                loss = loss + self.crit(y_cross_out2, y_out)
                y_cross_out = (y_cross_out1+y_cross_out2)/2 
            elif self.config.image_cross_mode =='ccc':
                y_cross_out, _ = self.self_attn(y_cross, y_cross, y_cross, need_weights = False)
                loss = torch.tensor(0)
            y_out = y_out.transpose(1,2).reshape(sh)
            y_cross_out = y_cross_out.transpose(1,2).reshape(sh)
            return y_out, y_cross_out, loss
        else:
            sh = x.shape
            y = x.reshape(sh[0], sh[1], -1).transpose(1,2)
            y_out, _ = self.self_attn(y, y, y, need_weights=True)
            y_out = y_out.transpose(1,2).reshape(sh)
            return y_out 
    
    def forward(self, x, mask=None, train=False, idx_shuff=None):

        with torch.cuda.amp.autocast(enabled=False):
            x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)

        if self.config.image_cross == 'layer1' :
            if self.training:
                if self.config.MODEL.RESIDUAL:
                    x_self, x_cross, loss = self._cross_block(x)
                    x_cross = x + x_cross
                    x = x + x_self
                elif self.config.concat:
                    x_self, x_cross, loss = self._cross_block(x)
                    x_cross = torch.cat((x, x_cross), dim = 1)
                    x = torch.cat((x, x_self), dim = 1)
                else: 
                    x, x_cross, loss = self._cross_block(x)
                x_cross = self.layer2(x_cross) 
                x_cross = self.layer3(x_cross) 
                x_cross = self.layer4(x_cross)
            elif  self.config.testmode != 'ffsmse':
                if self.config.MODEL.RESIDUAL:
                    x_self = self._cross_block(x)
                    x = x + x_self
                else: 
                    x = self._cross_block(x)
        x = self.layer2(x)

        if self.config.image_cross == 'layer2':
            if self.training:
                if self.config.MODEL.RESIDUAL:
                    x_self, x_cross, loss = self._cross_block(x)
                    x_cross = x + x_cross
                    x = x + x_self
                elif self.config.concat:
                    x_self, x_cross, loss = self._cross_block(x)
                    x_cross = torch.cat((x, x_cross), dim = 1)
                    x = torch.cat((x, x_self), dim = 1)
                else: 
                    x, x_cross, loss = self._cross_block(x)
                x_cross = self.layer3(x_cross) 
                x_cross = self.layer4(x_cross)
            elif  self.config.testmode != 'ffsmse':
                if self.config.MODEL.RESIDUAL:
                    x_self = self._cross_block(x)
                    x = x + x_self
                else: 
                    x = self._cross_block(x)            
        x = self.layer3(x)

        if self.config.TEST.ACTIVATION:
            bef_x = x

        if self.config.image_cross == 'layer3':
            if self.training:
                if self.config.MODEL.RESIDUAL:
                    x_self, x_cross, loss = self._cross_block(x)
                    x_cross = x + x_cross
                    x = x + x_self
                elif self.config.concat:
                    x_self, x_cross, loss = self._cross_block(x)
                    x_cross = torch.cat((x, x_cross), dim = 1)
                    x = torch.cat((x, x_self), dim = 1)                    
                else: 
                    x, x_cross, loss = self._cross_block(x)
                x_cross = self.layer4(x_cross)
            elif  self.config.testmode != 'ffsmse':
                if self.config.MODEL.RESIDUAL:
                    x_self = self._cross_block(x)
                    x = x + x_self
                else: 
                    x = self._cross_block(x)

        x = self.layer4(x)
        if self.config.TEST.ACTIVATION:
            bef_x_4 = x

        
        if self.config.image_cross == 'layer4':
            if self.training:
                x_self, x_cross, loss = self._cross_block(x)
                if self.config.MODEL.RESIDUAL:
                    x_cross = x + x_cross
                    x = x + x_self
                elif self.config.concat:
                    x_self, x_cross, loss = self._cross_block(x)
                    x_cross = torch.cat((x, x_cross), dim = 1)
                    x = torch.cat((x, x_self), dim = 1)                    
                else: 
                    x, x_cross, loss = self._cross_block(x)
            elif  self.config.testmode != 'ffsmse':
                if self.config.MODEL.RESIDUAL:
                    x_self = self._cross_block(x)
                    x = x + x_self
                elif self.config.concat:
                    x_self = self._cross_block(x)
                    x = torch.cat((x, x_self), dim = 1)
                else: 
                    x = self._cross_block(x)

        if self.config.TEST.ACTIVATION:
            return x_self, x, x_cross, bef_x_4
        
        if self.config.befpool:
            return x
        # x = self.relu(x)
        x = self.globalpooling(x)
        x = x.view(x.size(0), -1)
        f = self.bn(x)

        if self.training and self.config.image_cross != "":
            x_cross = self.globalpooling(x_cross)
            x_cross = x_cross.view(x_cross.size(0), -1)
            f_cross = self.bn(x_cross)

            if self.config.concat:
                loss = F.kl_div(f, f_cross, reduction='batchmean')
                return f, f_cross, loss
            return f, f_cross, torch.sqrt(loss)
        if self.config.bnneck and self.training:
            return f, x 
        else:
            return f 
