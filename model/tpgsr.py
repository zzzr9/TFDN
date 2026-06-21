import math
import torch
import torch.nn.functional as F
from torch import nn
from collections import OrderedDict
import sys
from torch.nn import init
import numpy as np
from IPython import embed
from model.crnn import CRNN

sys.path.append('./')
sys.path.append('../')
from .tps_spatial_transformer import TPSSpatialTransformer
from .stn_head import STNHead
from einops import rearrange
from einops.layers.torch import Rearrange
from model.tatt import TPInterpreter
from model.sesrn import PAM_2
from timm.models.layers import DropPath
from model.transformer import *

CRNN_resume = ""

# ==========================================================================================
# Total params: 11,877,170
# Trainable params: 11,877,170
# Non-trainable params: 0
# Total mult-adds (G): 1.71
# ==========================================================================================
# Input size (MB): 0.02
# Forward/backward pass size (MB): 31.68
# Params size (MB): 40.09
# Estimated Total Size (MB): 71.79
# ==========================================================================================

class InfoGen(nn.Module):
    def __init__(
                self,
                t_emb,
                output_size
                 ):
        super(InfoGen, self).__init__()

        self.tconv1 = nn.ConvTranspose2d(t_emb, 512, 3, 2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(512)

        self.tconv2 = nn.ConvTranspose2d(512, 128, 3, 2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(128)

        self.tconv3 = nn.ConvTranspose2d(128, 64, 3, 2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)

        self.tconv4 = nn.ConvTranspose2d(64, output_size, 3, (2, 1), padding=(1, 0), bias=False)
        self.bn4 = nn.BatchNorm2d(output_size)

    def forward(self, t_embedding):
        print (t_embedding.min(), t_embedding.max())
        import torchvision
        x_0 = t_embedding.squeeze(0).permute(1, 0, 2)
        torchvision.utils.save_image(x_0, f"emb_1.png")
        print (t_embedding.shape)
        x = F.relu(self.bn1(self.tconv1(t_embedding)))
        x_0 = x.squeeze(0).permute(1, 0, 2)
        torchvision.utils.save_image(x_0, f"emb_2.png")
        print (x.shape)
        x = F.relu(self.bn2(self.tconv2(x)))
        x_0 = x.squeeze(0).permute(1, 0, 2)
        torchvision.utils.save_image(x_0, f"emb_3.png")
        print (x.shape)
        x = F.relu(self.bn3(self.tconv3(x)))
        x_0 = x.squeeze(0).permute(1, 0, 2)
        torchvision.utils.save_image(x_0, f"emb_4.png")
        print (x.shape)
        x = F.relu(self.bn4(self.tconv4(x)))
        x_0 = x.squeeze(0).permute(1, 0, 2)
        torchvision.utils.save_image(x_0, f"emb_5.png")
        print (x.shape)

        return x


class TSRN_TL(nn.Module):
    def __init__(self,
                 scale_factor=2,
                 width=128,
                 height=32,
                 STN=False,
                 srb_nums=5,
                 mask=True,
                 hidden_units=32,
                 word_vec_d=300,
                 text_emb=37, #26+26+1
                 out_text_channels=32):
        super(TSRN_TL, self).__init__()
        in_planes = 3
        if mask:
            in_planes = 4
        assert math.log(scale_factor, 2) % 1 == 0
        upsample_block_num = int(math.log(scale_factor, 2))
        self.block1 = nn.Sequential(
            nn.Conv2d(in_planes, 2 * hidden_units, kernel_size=9, padding=4),
            nn.PReLU()
        )
        self.srb_nums = srb_nums
        for i in range(srb_nums):
            setattr(self, 'block%d' % (i + 2), RecurrentResidualBlockTL(2 * hidden_units, out_text_channels))

        # From [1, 1] -> [16, 16]
        self.tpg = CRNN(32, 1, 37, 256)
        self.infoGen = InfoGen(text_emb, out_text_channels)
        self.emb_cls = text_emb

        setattr(self, 'block%d' % (srb_nums + 2),
                nn.Sequential(
                    nn.Conv2d(2 * hidden_units, 2 * hidden_units, kernel_size=3, padding=1),
                    nn.BatchNorm2d(2 * hidden_units)
                ))

        # self.non_local = NonLocalBlock2D(64, 64)
        block_ = [UpsampleBLock(2 * hidden_units, 2) for _ in range(upsample_block_num)]
        block_.append(nn.Conv2d(2 * hidden_units, in_planes, kernel_size=9, padding=4))
        setattr(self, 'block%d' % (srb_nums + 3), nn.Sequential(*block_))
        self.tps_inputsize = [height // scale_factor, width // scale_factor]
        tps_outputsize = [height // scale_factor, width // scale_factor]
        num_control_points = 20
        tps_margins = [0.05, 0.05]
        self.stn = STN
        if self.stn:
            self.tps = TPSSpatialTransformer(
                output_image_size=tuple(tps_outputsize),
                num_control_points=num_control_points,
                margins=tuple(tps_margins))

            self.stn_head = STNHead(
                in_planes=in_planes,
                num_ctrlpoints=num_control_points,
                activation='none',
                input_size=self.tps_inputsize)

    def forward(self, x):
        x_ = F.interpolate(x[:, :3, :, :], size=(32, 100), mode="bicubic", align_corners=True)
        R = x_[:, 0:1, :, :].detach()
        G = x_[:, 1:2, :, :].detach()
        B = x_[:, 2:3, :, :].detach()
        x_ = 0.299 * R + 0.587 * G + 0.114 * B

        if self.stn and self.training:
            _, ctrl_points_x = self.stn_head(x)
            x, _ = self.tps(x, ctrl_points_x)
        block = {'1': self.block1(x)}


        text_emb = self.tpg(x_)
        text_emb = torch.softmax(text_emb, dim=-1)
        text_emb = rearrange(text_emb, 'l n c -> n c 1 l')
        spatial_t_emb = self.infoGen(text_emb)
        spatial_t_emb = F.interpolate(spatial_t_emb, (x.shape[2], x.shape[3]), mode='bilinear', align_corners=True)
        print (spatial_t_emb.shape)
        # import torchvision
        # for idx, i in enumerate(spatial_t_emb[0]):
        #     i = (i - i.min()) / (i.max() - i.min() + 1e-8)
        #     torchvision.utils.save_image(i, f"tpgsr_tl_spatial_emb_{idx}.png")

        for i in range(self.srb_nums + 1):
            if i + 2 in [2, 3, 4, 5, 6]:
                block[str(i + 2)] = getattr(self, 'block%d' % (i + 2))(block[str(i + 1)], spatial_t_emb)
            else:
                block[str(i + 2)] = getattr(self, 'block%d' % (i + 2))(block[str(i + 1)])

        block[str(self.srb_nums + 3)] = getattr(self, 'block%d' % (self.srb_nums + 3)) \
            ((block['1'] + block[str(self.srb_nums + 2)]))
        output = torch.tanh(block[str(self.srb_nums + 3)])

        return output, None


class UpsampleBLock(nn.Module):
    def __init__(self, in_channels, up_scale):
        super(UpsampleBLock, self).__init__()
        self.conv = nn.Conv2d(in_channels, in_channels * up_scale ** 2, kernel_size=3, padding=1)

        self.pixel_shuffle = nn.PixelShuffle(up_scale)
        # self.prelu = nn.ReLU()
        self.prelu = mish()

    def forward(self, x):
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        x = self.prelu(x)
        return x


class mish(nn.Module):
    def __init__(self, ):
        super(mish, self).__init__()
        self.activated = True

    def forward(self, x):
        if self.activated:
            x = x * (torch.tanh(F.softplus(x)))
        return x


class GruBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GruBlock, self).__init__()
        assert out_channels % 2 == 0
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
        self.gru = nn.GRU(out_channels, out_channels // 2, bidirectional=True, batch_first=True)

    def forward(self, x):
        x = self.conv1(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        b = x.size()
        x = x.view(b[0] * b[1], b[2], b[3])
        self.gru.flatten_parameters()
        x, _ = self.gru(x)
        # x = self.gru(x)[0]
        x = x.view(b[0], b[1], b[2], b[3])
        x = x.permute(0, 3, 1, 2)
        return x

class RecurrentResidualBlockTL(nn.Module):
    def __init__(self, channels, text_channels):
        super(RecurrentResidualBlockTL, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.gru1 = GruBlock(channels + text_channels, channels)
        # self.prelu = nn.ReLU()
        self.prelu = mish()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.gru2 = GruBlock(channels, channels)

        # self.concat_conv = nn.Conv2d(channels + text_channels, channels, kernel_size=3, padding=1)

    def forward(self, x, text_emb):
        residual = self.conv1(x)
        residual = self.bn1(residual)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        residual = self.bn2(residual)

        ############ Fusing with TL ############
        cat_feature = torch.cat([residual, text_emb], 1)
        # residual = self.concat_conv(cat_feature)
        ########################################

        residual = self.gru1(cat_feature.transpose(-1, -2)).transpose(-1, -2)
        # residual = self.non_local(residual)

        return self.gru2(x + residual)

def compute_all_size(x, k):
    k = int(k) if isinstance(k, int) else int(k[0])
    avg = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k//2, count_include_pad=False)
    return avg

def rgb2mask(img_tensor):
    ksize = 7
    img_tensor_mean = compute_all_size(img_tensor[:, :3, :, :], ksize)
    img_tensor_mean_s = compute_all_size(img_tensor[:, :3, :, :] ** 2, ksize)
    img_tensor_std = torch.sqrt(torch.maximum(img_tensor_mean_s - img_tensor_mean ** 2, torch.tensor(1e-6)))
    # img_tensor_std = torch.sqrt(img_tensor_mean_s - img_tensor_mean ** 2)
    return img_tensor[:, :3, :, :], img_tensor_mean, img_tensor_std

class CMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 3, padding=1, groups=in_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 3, padding=1, groups=in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class LocalAgg(nn.Module):
    def __init__(self, dim, mlp_ratio=4., drop=0., drop_path=0., act_layer=nn.GELU):
        super().__init__()
        self.pos_embed = nn.Conv2d(dim, dim, 9, padding=4, groups=dim)
        self.norm1 = nn.BatchNorm2d(dim)
        self.conv1 = nn.Conv2d(dim, dim, 1)
        self.conv2 = nn.Conv2d(dim, dim, 1)
        self.attn = nn.Conv2d(dim, dim, 9, padding=4, groups=dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = CMlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.sg = nn.Sigmoid()

    def forward(self, x):
        x = x + x * (self.sg(self.pos_embed(x)) - 0.5)
        x = x + x * (self.sg(self.drop_path(self.conv2(self.attn(self.conv1(self.norm1(x)))))) - 0.5)
        x = x + x * (self.sg(self.drop_path(self.mlp(self.norm2(x)))) - 0.5)
        return x


class TPGSR_DC(nn.Module):
    def __init__(self,
                 scale_factor=2,
                 width=128,
                 height=32,
                 STN=False,
                 srb_nums=5,
                 mask=True,
                 hidden_units=32,
                 word_vec_d=300,
                 text_emb=37, #26+26+1
                 out_text_channels=64):
        super(TPGSR_DC, self).__init__()
        in_planes = 3
        if mask:
            in_planes = 4
        assert math.log(scale_factor, 2) % 1 == 0
        upsample_block_num = int(math.log(scale_factor, 2))
        self.block1 = nn.Sequential(
            nn.Conv2d(in_planes, 2 * hidden_units, kernel_size=9, padding=4),
            nn.PReLU()
        )
        self.srb_nums = srb_nums
        for i in range(srb_nums):
            setattr(self, 'block%d' % (i + 2), RecurrentResidualBlockTL_DE(2 * hidden_units, out_text_channels))

        # From [1, 1] -> [16, 16]
        self.tpg = CRNN(32, 1, 37, 256)
        # logging.info(f"loggin pretrained recognition model from {CRNN_path}")
        # state_dict = torch.load(CRNN_resume)
        # self.tpg.load_state_dict(state_dict)
        # self.infoGen = TPInterpreter(text_emb, out_text_channels, output_size=(height//scale_factor, width//scale_factor))
        # self.gg = GlobalGuide(3, 64, 64)
        self.infoGen = InfoGen(text_emb, out_text_channels)
        self.emb_cls = text_emb

        setattr(self, 'block%d' % (srb_nums + 2),
                nn.Sequential(
                    nn.Conv2d(2 * hidden_units, 2 * hidden_units, kernel_size=3, padding=1),
                    nn.BatchNorm2d(2 * hidden_units)
                ))

        # self.alpha = nn.Parameter(torch.tensor(1.0)).cuda()
        # self.beta = nn.Parameter(torch.tensor(1.0)).cuda()
        # self.gamma = nn.Parameter(torch.tensor(0.5)).cuda()
        # self.lagg = LocalAgg(3, drop_path=0.1)
        # self.linear = nn.Sequential(
        #     nn.Linear(1, hidden_units),
        #     nn.ReLU(),
        #     nn.Linear(hidden_units, hidden_units * 2)
        # )

        # self.sf = SemanticFusion()

        # self.non_local = NonLocalBlock2D(64, 64)
        block_ = [UpsampleBLock(2 * hidden_units, 2) for _ in range(upsample_block_num)]
        block_.append(nn.Conv2d(2 * hidden_units, in_planes, kernel_size=9, padding=4))
        setattr(self, 'block%d' % (srb_nums + 3), nn.Sequential(*block_))
        self.tps_inputsize = [height // scale_factor, width // scale_factor]
        tps_outputsize = [height // scale_factor, width // scale_factor]
        num_control_points = 20
        tps_margins = [0.05, 0.05]
        self.stn = STN
        if self.stn:
            self.tps = TPSSpatialTransformer(
                output_image_size=tuple(tps_outputsize),
                num_control_points=num_control_points,
                margins=tuple(tps_margins))

            self.stn_head = STNHead(
                in_planes=in_planes,
                num_ctrlpoints=num_control_points,
                activation='none',
                input_size=self.tps_inputsize)

        # recog_dict = torch.load('./ckpt/tpgsr/recognizer_best_acc_0.pth')
        # self.tpg.load_state_dict(recog_dict)
        # sr_dict = torch.load('./ckpt/tpgsr/20250904182743_vis_TPGSR-TSRN_acc_best.pth')['state_dict_G']
        # self.load_state_dict(sr_dict, strict=False)

        
    def forward(self, x):
        b, c, h, w = x.shape
        x_ = F.interpolate(x[:, :3, :, :], size=(32, 100), mode="bicubic", align_corners=True)
        x_ = torch.sum(x_[:, :3, :, :] * torch.Tensor([0.299, 0.587, 0.114]).reshape(-1, 3, 1, 1).cuda(), dim=1, keepdim=True)
        # R = x_[:, 0:1, :, :].detach()
        # G = x_[:, 1:2, :, :].detach()
        # B = x_[:, 2:3, :, :].detach()
        # x_ = 0.299 * R + 0.587 * G + 0.114 * B

        if self.stn and self.training:
            _, ctrl_points_x = self.stn_head(x)
            x, _ = self.tps(x, ctrl_points_x)
        block = {'1': self.block1(x)}

        text_label = self.tpg(x_)
        text_label = torch.softmax(text_label, dim=-1)
        text_emb = rearrange(text_label, 'l n c -> n c 1 l')

        # global_features = block['1']
        
        # global_features = self.gg(x[:, -3:, :, :])
        # print (global_features.shape, text_emb.shape)
        # import sys; sys.exit(0)
        spatial_t_emb = self.infoGen(text_emb)
        spatial_t_emb = F.interpolate(spatial_t_emb, (x.shape[2], x.shape[3]), mode='bilinear', align_corners=True)


        # llsem, img_mean, img_std  = rgb2mask(x)
        # llsem = (llsem - self.alpha * img_mean) / self.beta * img_std + self.gamma * img_mean
        # llsem = self.lagg(llsem)
        # llsem = torch.sum(llsem * torch.Tensor([0.299, 0.587, 0.114]).reshape(-1, 3, 1, 1).cuda(), dim=1, keepdim=True)
        # mask_emb = self.linear(llsem.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        # spatial_t_emb = self.sf(spatial_t_emb, mask_emb)

        # spatial_t_emb, pr_weights = self.infoGen(global_features, text_emb)
        # spatial_t_emb = F.interpolate(spatial_t_emb, (x.shape[2], x.shape[3]), mode='bilinear', align_corners=True)

        for i in range(self.srb_nums + 1):
            if i + 2 in [2, 3, 4, 5, 6]:
                block[str(i + 2)] = getattr(self, 'block%d' % (i + 2))(block[str(i + 1)], spatial_t_emb)
            else:
                block[str(i + 2)] = getattr(self, 'block%d' % (i + 2))(block[str(i + 1)])

        block[str(self.srb_nums + 3)] = getattr(self, 'block%d' % (self.srb_nums + 3)) \
            ((block['1'] + block[str(self.srb_nums + 2)]))
        output = torch.tanh(block[str(self.srb_nums + 3)])

        return output, {"finetune": text_label, "hinge": None}

class RecurrentResidualBlockTL_DE(nn.Module):
    def __init__(self, channels, text_channels):
        super(RecurrentResidualBlockTL_DE, self).__init__()
        self.de1 = DEBlock(channels, channels, mish)
        self.de2 = DEBlock(channels, channels, mish)
        # self.de3 = DEBlock(channels, channels, None)
        # self.de4 = DEBlock(channels, channels, None)
        self.gru1 = GruBlock(channels+text_channels, channels)
        # self.prelu = nn.ReLU()
        self.gru2 = GruBlock(channels, channels)


    def forward(self, x, tl):
        residual = self.de1(x)
        residual = self.de2(residual)
        # residual = self.de3(residual)
        # residual = self.de4(residual)

        ############ Fusing with TL ############
        residual = torch.cat([residual, tl], 1)
        # residual = self.concat_conv(cat_feature)
        ########################################

        residual = self.gru1(residual.transpose(-1, -2)).transpose(-1, -2)
        # residual = self.non_local(residual)

        return self.gru2(x + residual)

class DDEConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=0.7):
        super(DDEConv, self).__init__()
        self.groups = groups
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.conv = nn.Conv2d(out_channels, out_channels, 1, 1)
        self.vanilla_conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.conv_cd = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.conv_ad = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.conv_hd = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.conv_vd = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.theta = nn.Parameter(torch.randn(4))
        self.conv_trans = nn.Conv2d(out_channels * 5, out_channels, kernel_size=1, stride=1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, in_channels // 2, 1, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 2, in_channels, 1, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        if False:
            return x
        else:
            # coef = self.se(x).squeeze(-1).squeeze(-1)
            theta = torch.softmax(self.theta, 0)
            theta_cd, theta_ad, theta_hd, theta_vd = theta.unbind(0)
            d_kernel_list = []
            conv_weight = self.vanilla_conv.weight
            [C_out,C_in,kernel_size,kernel_size] = self.vanilla_conv.weight.shape
            d_kernel_list.append(conv_weight)

            # CD
            conv_weight = self.conv_cd.weight
            conv_weight = Rearrange('ci co k1 k2 -> ci co (k1 k2)')(conv_weight)
            cd_kernel = conv_weight - theta_cd * conv_weight.sum(2, keepdim=True)
            d_kernel_list.append(cd_kernel.view(C_out, C_in, kernel_size, kernel_size))

            # AD
            conv_weight = self.conv_ad.weight
            ad_kernel = conv_weight - theta_ad * torch.roll(conv_weight, shifts=(1, 1), dims=(2, 3))
            d_kernel_list.append(ad_kernel)

            # HD
            conv_weight = self.conv_hd.weight
            hd_kernel = conv_weight - theta_hd * torch.flip(conv_weight, dims=[2])
            d_kernel_list.append(hd_kernel)

            # VD
            conv_weight = self.conv_vd.weight
            vd_kernel = conv_weight - theta_vd * torch.flip(conv_weight, dims=[3])
            d_kernel_list.append(vd_kernel)

            kernels = torch.stack(d_kernel_list).view(5, C_out, C_in, kernel_size, kernel_size)
            r = []
            for k in kernels:
                r.append(F.conv2d(x, k, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups))
            output = torch.cat(r, 1)
            output = self.conv_trans(output)
            output = output + self.se(x) * output
            # for idx, i in enumerate(output[0]):
            #     import torchvision
            #     i = (i - i.min()) / (i.max() - i.min())
            #     torchvision.utils.save_image(i, f"out_{idx}.png")
            # aggregate_weight = torch.einsum('bn, nocij->bocij', coef, kernels).view(B*C_out, C_in//self.groups,kernel_size,kernel_size)
            # x = x.reshape(1, B*C_in, H, W)
            # output = F.conv2d(x, weight=aggregate_weight, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups*B)
            # output = output.view(B, C_out, H, W)
            # mean_c = output.mean(dim=1, keepdim=True)
            # output =  output - 0.4 * mean_c
            # output = self.conv(output)
            return output

class DEBlock(nn.Module):
    def __init__(self, in_channels, out_channels, act=None):
        super().__init__()
        self.deconv1 = DDEConv(in_channels, out_channels, 3, padding=1)
        # self.deconv2 = DDEConv(in_channels, out_channels, 5, padding=2)
        # self.deconv3 = DDEConv(in_channels, out_channels, 7, padding=3)
        # self.affine = nn.Conv2d(out_channels * 3, out_channels, 1, 1, 0)
        self.conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        # self.attention = ContextAttention(out_channels)
        self.act = act

    def forward(self, x):
        x_ = x.clone()
        x1 = F.gelu(self.deconv1(x))
        # x2 = F.gelu(self.deconv2(x)) + x_
        # x3 = F.gelu(self.deconv3(x)) + x_
        # x = self.affine(torch.cat([x1, x2, x3], 1))
        x = x1
        x = self.conv(x) + x_
        # x = self.attention(x) + x_
        x = self.bn(x)
        if self.act is not None:
            x = self.act()(x)
        return x

class SemanticFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.d_model = 64
        self.nhead = 4
        self.d_inner = 64
        self.nEncoder = 2
        self.nDecoder = 3
        self.llsem_pos = PositionalEncoding(self.d_model, dropout=0.1, max_len=1024)
        self.text_pos = PositionalEncoding(self.d_model,dropout=0.1,max_len=1024)

        encoder_layer = TransformerEncoderLayer(d_model=self.d_model, nhead=self.nhead,
                                                dim_feedforward=self.d_inner, dropout=0.1, activation='relu')
        self.text_Encoder = TransformerEncoder(encoder_layer, num_layers=self.nEncoder)

        decoder_layer = TransformerDecoderLayer(self.d_model, self.nhead, self.d_inner, dropout=0.1,
                                                    activation='relu', self_attn=False)
        self.semantic_decoder = TransformerDecoder(decoder_layer, num_layers=self.nDecoder)
        self.DWC = nn.Conv2d(self.d_model,self.d_model,3,1,1)
        self._reset_parameters()


    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self,text_feature, llsem):
        N, C, H, W = llsem.size()
        llsem = rearrange(llsem, "b c h w -> (h w) b c")
        llsem_pos = self.llsem_pos(torch.zeros_like(llsem))
        llsem = llsem + llsem_pos

        # text branch
        text_feature = rearrange(text_feature, "b c h w -> (h w) b c")
        text_pos = self.text_pos(torch.zeros_like(text_feature))
        text_feature = text_feature + text_pos
        text_feature = self.text_Encoder(text_feature)

        text_key = self.semantic_decoder(text_feature, llsem, llsem)
        res = rearrange(text_key, "(h w) b c -> b c h w", h=H)
        return res

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

class GruBlock2(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GruBlock2, self).__init__()
        assert out_channels % 2 == 0
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
        self.gru = LRU(out_channels, unroll=True)

    def forward(self, x):
        b, c, h, w = x.shape
        x = self.conv1(x)
        x = rearrange(x, "b c h w -> (b h) w c")
        x = self.gru(x)
        x = rearrange(x, "(b h) w c -> b c h w", b=b)
        return x


class LRU(nn.Module):
    def __init__(self, in_features, activation=torch.relu, r_min=0.9, r_max=0.999, use_bias=True,
                 unroll=False):
        super(LRU, self).__init__()
        self.hidden_size = in_features
        self.activation = activation
        self.use_bias = use_bias
        self.unroll = unroll  # The parallel algorithm will divide and conquer more if True

        self.i_dense = nn.Linear(in_features, in_features * 2, bias=use_bias)  # Extend to the complex C
        self.o_dense = nn.Linear(in_features * 2, in_features, bias=use_bias)  # Back to real R

        # Initialize parameters
        u1 = np.random.random(size=in_features)
        u2 = np.random.random(size=in_features)
        v_log = np.log(-0.5 * np.log(u1 * (r_max ** 2 - r_min ** 2) + r_min ** 2))  # defined in [arxiv] lemma 3.2
        theta_log = np.log(u2 * np.pi * 2)  # defined in [arxiv] lemma 3.2
        gamma_log = np.log(np.sqrt(1 - np.exp(-np.exp(v_log)) ** 2))  # defined above eq.7 of [arxiv]

        # defined in Optimization under exponential parameterization of [arxiv] 3.3
        self.params_log = nn.Parameter(torch.tensor(np.array([v_log, theta_log, gamma_log]), dtype=torch.float32))

    def lru_parallel(self, i, x, v, theta, B, L, D):
        # Upper/low parallel algorithm, see: https://kexue.fm/archives/9554#%E5%B9%B6%E8%A1%8C%E5%8C%96
        l = 2 ** i
        x = x.reshape(B * L // l, l, D)  # (B, L, D) -> (B * L // 2, 2, D)
        x1, x2 = x[:, :l // 2], x[:, l // 2:]  # Divide the data in half

        pos = torch.arange(1, l // 2 + 1, dtype=torch.float, device=x.device)  # t=k+1 ~ T
        vs = torch.einsum('n,d->nd', pos, v)
        thetas = torch.einsum('n,d->nd', pos, theta)
        lambs = torch.exp(
            torch.complex(-vs, thetas))  # defined in Optimization under exponential parameterization of [arxiv] 3.3

        x2 = x2 + (lambs * x1[:, -1:])  # Add the last element of the half to the second half
        x = torch.cat([x1, x2], axis=1)
        if (not self.unroll) and x.shape[1] is not None:
            x = x.reshape(B, L, D)

        return i + 1, x, v, theta, B, L, D

    def while_loop(self, cond, body, loop_vars):
        while cond(*loop_vars[:2]):
            loop_vars = body(*loop_vars)
        return loop_vars

    def forward(self, inputs):
        u = self.i_dense(inputs)
        params = torch.exp(self.params_log)
        v, theta, gamma = params[0], params[1], params[2]

        len_seq_in = u.size(1)
        log2_L = int(np.ceil(np.log2(len_seq_in)))

        u = torch.view_as_complex(u.view(u.size(0), u.size(1), u.size(2) // 2, 2))
        u = F.pad(u,
                  (0, 0, 0, 2 ** log2_L - u.size(1), 0, 0))  # pad the sequence length to the power of 2 (for algorithm)
        B, L, D = u.size(0), u.size(1), u.size(2)

        if self.unroll:
            x = u  # init hidden states as inputs
            for i in range(log2_L):
                _, x, *_ = self.lru_parallel(i + 1, x, v, theta, B, L, D)
        else:
            _, x, *_ = self.while_loop(lambda i, x: i <= log2_L, self.lru_parallel, [1, u, v, theta, B, L, D])

        x = x[:, :len_seq_in] * (gamma.to(torch.complex64) + 0j)  # Element-wise parameter defined in [arxiv] eq.(7)
        x = self.complex_to_real_imag(x)
        output = self.o_dense(x)
        if self.activation is not None:
            output = self.activation(output)

        return output

    def complex_to_real_imag(self, x):
        real_x = torch.real(x)
        imag_x = torch.imag(x)
        return torch.cat((real_x, imag_x), dim=-1)

    @torch.no_grad()
    def infer_step(self, input_t, hidden_state_t_1=None):
        u_t = self.i_dense(input_t)
        u_t = torch.view_as_complex(u_t.view(u_t.size(0), u_t.size(1), u_t.size(2) // 2, 2))
        params = torch.exp(self.params_log)
        v, theta, gamma = params[0], params[1], params[2]

        if hidden_state_t_1 is None:
            x_t = u_t
        else:
            x_t_1 = hidden_state_t_1
            lamb = torch.exp(torch.complex(-v, theta))
            x_t = lamb * x_t_1 + u_t
        y_t = x_t * (gamma.to(torch.complex64) + 0j)  # Element-wise parameter defined in [arxiv] eq.(7)
        y_t = self.complex_to_real_imag(y_t)
        y_t = self.o_dense(y_t)
        if self.activation is not None:
            y_t = self.activation(y_t)
        return x_t, y_t

    @torch.no_grad()
    def infer_steps(self, input_t, hidden_state_t_1=None):
        u_t = self.i_dense(input_t)
        u_t = torch.view_as_complex(u_t.view(u_t.size(0), u_t.size(1), u_t.size(2) // 2, 2))
        params = torch.exp(self.params_log)
        v, theta, gamma = params[0], params[1], params[2]

        x_t_1 = torch.zeros((u_t.shape[0], u_t.shape[2])) if hidden_state_t_1 is None else hidden_state_t_1[:, -1]
        lamb = torch.exp(torch.complex(-v, theta))
        x_t = torch.zeros_like(u_t)
        for i in range(u_t.shape[1]):
            x_t_t = lamb * x_t_1 + u_t[:, i]
            x_t_1 = x_t_t

            x_t[:, i, :] = x_t_t

        y_t = x_t * (gamma.to(torch.complex64) * 1j)  # Element-wise parameter defined in [arxiv] eq.(7)
        y_t = self.complex_to_real_imag(y_t)
        y_t = self.o_dense(y_t)
        if self.activation is not None:
            y_t = self.activation(y_t)
        return x_t, y_t
    

