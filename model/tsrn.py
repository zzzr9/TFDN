import math
import torch
import torch.nn.functional as F
from torch import nn
from collections import OrderedDict
import sys
from torch.nn import init
import numpy as np
from IPython import embed

sys.path.append('./')
sys.path.append('../')
from .tps_spatial_transformer import TPSSpatialTransformer
from .stn_head import STNHead
from model.common import RecurrentResidualBlock, UpsampleBLock
from einops.layers.torch import Rearrange
from torch.nn import Parameter
import copy
from einops import rearrange

# ==========================================================================================
# Total params: 2,681,677
# Trainable params: 2,681,677
# Non-trainable params: 0
# Total mult-adds (M): 908.74
# ==========================================================================================
# Input size (MB): 0.02
# Forward/backward pass size (MB): 25.30
# Params size (MB): 3.31
# Estimated Total Size (MB): 28.62
# ==========================================================================================
class TSRN(nn.Module):
    def __init__(self, scale_factor=2, width=128, height=32, STN=False, srb_nums=5, mask=True, hidden_units=32):
        super(TSRN, self).__init__()
        in_planes = 3
        if mask:
            in_planes = 4
        assert math.log(scale_factor, 2) % 1 == 0
        upsample_block_num = int(math.log(scale_factor, 2))
        self.block1 = nn.Sequential(
            nn.Conv2d(in_planes, 2*hidden_units, kernel_size=9, padding=4),
            nn.PReLU()
            # nn.ReLU()
        )
        self.srb_nums = srb_nums
        for i in range(srb_nums):
            setattr(self, 'block%d' % (i + 2), RecurrentResidualBlock(2*hidden_units))

        setattr(self, 'block%d' % (srb_nums + 2),
                nn.Sequential(
                    nn.Conv2d(2*hidden_units, 2*hidden_units, kernel_size=3, padding=1),
                    nn.BatchNorm2d(2*hidden_units)
                ))

        # self.non_local = NonLocalBlock2D(64, 64)
        block_ = [UpsampleBLock(2*hidden_units, 2) for _ in range(upsample_block_num)]
        block_.append(nn.Conv2d(2*hidden_units, in_planes, kernel_size=9, padding=4))
        setattr(self, 'block%d' % (srb_nums + 3), nn.Sequential(*block_))
        self.tps_inputsize = [height//scale_factor, width//scale_factor]
        tps_outputsize = [height//scale_factor, width//scale_factor]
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
                activation='none')

    def forward(self, x):
        # embed()
        # if self.stn and self.training:
        #     # x = F.interpolate(x, self.tps_inputsize, mode='bilinear', align_corners=True)
        #     _, ctrl_points_x = self.stn_head(x)
        #     x, _ = self.tps(x, ctrl_points_x)
        block = {'1': self.block1(x)}

        for i in range(self.srb_nums + 1):
            block[str(i + 2)] = getattr(self, 'block%d' % (i + 2))(block[str(i + 1)])

        block[str(self.srb_nums + 3)] = getattr(self, 'block%d' % (self.srb_nums + 3)) \
            ((block['1'] + block[str(self.srb_nums + 2)]))
        output = torch.tanh(block[str(self.srb_nums + 3)])

        # print("block_keys:", block.keys())
        # print("output:", output.shape)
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

class TSRN_DC(nn.Module):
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
        super(TSRN_DC, self).__init__()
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
            setattr(self, 'block%d' % (i + 2), RecurrentResidualBlock_DE(2 * hidden_units, out_text_channels))

        # From [1, 1] -> [16, 16]
        # self.tpg = CRNN(32, 1, 37, 256)
        # logging.info(f"loggin pretrained recognition model from {CRNN_path}")
        # state_dict = torch.load(CRNN_path)
        # self.tpg.load_state_dict(state_dict)
        # self.infoGen = TPInterpreter(text_emb, out_text_channels, output_size=(height//scale_factor, width//scale_factor))
        # self.gg = GlobalGuide(3, 64, 64)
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

        # recog_dict = torch.load('./ckpt/tpgsr/recognizer_best_acc_0.pth')
        # self.tpg.load_state_dict(recog_dict)
        # sr_dict = torch.load('./ckpt/tpgsr/20250904182743_vis_TPGSR-TSRN_acc_best.pth')['state_dict_G']
        # self.load_state_dict(sr_dict, strict=False)

        
    def forward(self, x):
        b, c, h, w = x.shape
        x_ = F.interpolate(x[:, :3, :, :], size=(32, 100), mode="bicubic", align_corners=True)
        R = x_[:, 0:1, :, :].detach()
        G = x_[:, 1:2, :, :].detach()
        B = x_[:, 2:3, :, :].detach()
        x_ = 0.299 * R + 0.587 * G + 0.114 * B

        if self.stn and self.training:
            _, ctrl_points_x = self.stn_head(x)
            x, _ = self.tps(x, ctrl_points_x)
        block = {'1': self.block1(x)}

        # text_label = self.tpg(x_)
        # text_label = torch.softmax(text_label, dim=-1)
        # text_emb = rearrange(text_label, 'l n c -> n c 1 l')

        # global_features = block['1']
        
        # global_features = self.gg(x[:, -3:, :, :])
        # print (global_features.shape, text_emb.shape)
        # import sys; sys.exit(0)
        # spatial_t_emb = self.infoGen(text_emb)
        # spatial_t_emb, pr_weights = self.infoGen(global_features, text_emb)
        # spatial_t_emb = F.interpolate(spatial_t_emb, (x.shape[2], x.shape[3]), mode='bilinear', align_corners=True)

        for i in range(self.srb_nums + 1):
            if i + 2 in [2, 3, 4, 5, 6]:
                block[str(i + 2)] = getattr(self, 'block%d' % (i + 2))(block[str(i + 1)])
            else:
                block[str(i + 2)] = getattr(self, 'block%d' % (i + 2))(block[str(i + 1)])

        block[str(self.srb_nums + 3)] = getattr(self, 'block%d' % (self.srb_nums + 3)) \
            ((block['1'] + block[str(self.srb_nums + 2)]))
        output = torch.tanh(block[str(self.srb_nums + 3)])

        return output, None

class RecurrentResidualBlock_DE(nn.Module):
    def __init__(self, channels, text_channels):
        super(RecurrentResidualBlock_DE, self).__init__()
        self.de1 = DEBlock(channels, channels, mish)
        self.de2 = DEBlock(channels, channels, mish)
        # self.de3 = DEBlock(channels, channels, None)
        # self.de4 = DEBlock(channels, channels, None)
        self.gru1 = GruBlock(channels, channels)
        # self.prelu = nn.ReLU()
        self.gru2 = GruBlock(channels, channels)


    def forward(self, x):
        residual = self.de1(x)
        residual = self.de2(residual)
        # residual = self.de3(residual)
        # residual = self.de4(residual)

        ############ Fusing with TL ############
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
        self.theta = torch.randn(4)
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
            d_kernel_list = []
            conv_weight = self.vanilla_conv.weight
            [C_out,C_in,kernel_size,kernel_size] = self.vanilla_conv.weight.shape
            d_kernel_list.append(conv_weight)

            # CD
            conv_weight = self.conv_cd.weight
            conv_weight = Rearrange('ci co k1 k2 -> ci co (k1 k2)')(conv_weight)
            cd_kernel = conv_weight - theta[0] * conv_weight.sum(2, keepdim=True)
            d_kernel_list.append(cd_kernel.view(C_out, C_in, kernel_size, kernel_size))

            # AD
            conv_weight = self.conv_ad.weight
            ad_kernel = conv_weight - theta[1] * torch.roll(conv_weight, shifts=(1, 1), dims=(2, 3))
            d_kernel_list.append(ad_kernel)

            # HD
            conv_weight = self.conv_hd.weight
            hd_kernel = conv_weight - theta[2] * torch.flip(conv_weight, dims=[2])
            d_kernel_list.append(hd_kernel)

            # VD
            conv_weight = self.conv_vd.weight
            vd_kernel = conv_weight - theta[3] * torch.flip(conv_weight, dims=[3])
            d_kernel_list.append(vd_kernel)

            # # LD
            # ld_kernel = conv_weight - self.theta * conv_weight[:, :, [8, 5, 2, 7, 4, 1, 6, 3, 0]]
            # d_kernel_list.append(ld_kernel)

            # # RD
            # rd_kernel = conv_weight - self.theta * conv_weight[:, :, [0, 3, 6, 1, 4, 7, 2, 5, 8]]
            # d_kernel_list.append(rd_kernel)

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
        self.affine = nn.Conv2d(out_channels * 3, out_channels, 1, 1, 0)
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

class ContextAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.ca = ChannelAttention(in_channels)
        self.sa = SpatialAttention(in_channels)
        self.conv = nn.Conv2d(in_channels * 2, in_channels, 1, 1)
    
    def forward(self, x):
        b, c, h, w = x.shape
        x_c = self.ca(x)
        x_s = self.sa(x)
        x_cat = torch.cat([x_c, x_s], 1)
        x_a = self.conv(x_cat).view(b, c, -1)
        x_a = torch.softmax(x_a, dim=-1).view(b, c, h, w)
        return x_a * x

class ChannelAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))
        self.linear = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 1, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 2, in_channels, 1, 1),
        )

    def forward(self, x):
        avg_x = self.linear(self.avgpool(x))
        max_x = self.linear(self.maxpool(x))
        coef = torch.softmax(avg_x + max_x, dim=1)
        return x * coef

class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 5, 1, 2)
    
    def forward(self, x):
        b, c, h, w = x.shape
        avg_x = x.mean(dim=1, keepdim=True)
        max_x = x.max(dim=1, keepdim=True)[0]
        x_ = torch.cat([avg_x, max_x], 1)
        coef = torch.softmax(self.conv(x_).reshape(b, 1, -1), dim=-1).reshape(b, 1, h, w)
        return x * coef

class GlobalGuide(nn.Module):
    def __init__(self, in_channels, out_channels, dim):
        super().__init__()
        self.scale_1 = PAM_2(in_channels, 1, dim, 3, 2, 1)
        self.scale_2 = PAM_2(in_channels, 1, dim, 7, 4, 1)
        self.linear = nn.Sequential(
            nn.Linear(2, out_channels // 2),
            nn.ReLU(),
            nn.Linear(out_channels // 2, out_channels)
        )
        self.rfe1 = RFERB(64)
        self.rfe2 = RFERB(64)

    
    def forward(self, x):
        x_1 = self.scale_1(x)
        x_2 = self.scale_2(x)
        x_cat = torch.cat([x_1, x_2], 1).permute((0, 2, 3, 1))
        x = self.linear(x_cat).permute(0, 3, 1, 2)
        x = self.rfe1(x)
        x = self.rfe2(x)
        return x


class PAM_2(nn.Module):
    def __init__(self, in_channels, heads, dim, ksize, stride, scaled):
        super(PAM_2, self).__init__()
        self.ksize = ksize
        self.stride = stride
        self.dim = dim
        self.heads = heads
        self.d_model = heads * dim * 2
        # self.fc3 = nn.Linear(ksize ** 2, self.d_model // 2)
        self.fc3 = nn.Conv2d(in_channels, self.d_model//2 , ksize, stride, padding=0)
        self.fc_list = clones(nn.Linear(self.d_model, self.d_model), 4)
        self.ln = nn.LayerNorm(self.d_model)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model//2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.d_model//2, self.d_model),
        )
        self.reduce = nn.Linear(self.d_model, self.d_model//2)
        # self.directional = DirectionalConv()
        self.conv = nn.Conv2d(64, 1, 1, 1)
        

    def forward(self, x, feat=None):
        B, C, W, H = x.shape
        images, paddings = same_padding(x, [self.ksize, self.ksize], [self.stride, self.stride], [1, 1])
        patchify_x = self.fc3(images).reshape(B, self.d_model//2, -1)
        _, _, N = patchify_x.shape # [B D N]
        scaled = W * H / N
        W_o, H_o = math.ceil(W / math.sqrt(scaled)), math.ceil(H / math.sqrt(scaled))
        p = rearrange(patchify_x, "B C N -> B N C")
        pe = positionalencoding2d(self.d_model//2, W_o, H_o).float().unsqueeze(0).view(1,-1,self.d_model//2).to(x.device)
        pe = pe.repeat(B, 1, 1)
        p = torch.cat([p, pe], 2)
        qkv = [p, p, p]
        q, k, v = [rearrange(fc(d), "B N (Hs P) -> B Hs N P", Hs=self.heads) for d, fc in zip(qkv, self.fc_list)]
        x, attn_map = attention(q, k, v)
        x = rearrange(x, "B Hs N P -> B N (Hs P)")
        x = self.ln(self.fc_list[-1](x) + p)
        x = self.ln2(self.ffn(x) + x)
        x = self.reduce(x)
        x = rearrange(x, "B (Wo Ho) P -> B P Wo Ho", Wo=W_o)
        x = F.interpolate(x, (W, H))
        x = self.conv(x)
        return x
    
def positionalencoding2d(d_model, height, width):
    """
    :param d_model: dimension of the model
    :param height: height of the positions
    :param width: width of the positions
    :return: d_model*height*width position matrix
    """
    if d_model % 4 != 0:
        raise ValueError("Cannot use sin/cos positional encoding with "
                         "odd dimension (got dim={:d})".format(d_model))
    pe = torch.zeros(d_model, height, width)
    # Each dimension use half of d_model
    d_model = int(d_model / 2)
    div_term = torch.exp(torch.arange(0., d_model, 2) *
                         -(math.log(10000.0) / d_model))
    pos_w = torch.arange(0., width).unsqueeze(1)
    pos_h = torch.arange(0., height).unsqueeze(1)
    pe[0:d_model:2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[1:d_model:2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[d_model::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    pe[d_model + 1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)

    return pe

def attention(query, key, value, mask=None, dropout=None, align=None):
    "Compute 'Scaled Dot Product Attention'"

    d_k = query.size(-1)

    scores = torch.matmul(query, key.transpose(-2, -1)) \
             / math.sqrt(d_k)
    if mask is not None:
        # print(mask)
        scores = scores.masked_fill(mask == 0, float('-inf'))
    else:
        pass

    p_attn = F.softmax(scores, dim=-1)

    if dropout is not None:
        p_attn = dropout(p_attn)

    return torch.matmul(p_attn, value), p_attn

def same_padding(images, ksizes, strides, rates):
    assert len(images.size()) == 4
    batch_size, channel, rows, cols = images.size()
    out_rows = (rows + strides[0] - 1) // strides[0]
    out_cols = (cols + strides[1] - 1) // strides[1]
    effective_k_row = (ksizes[0] - 1) * rates[0] + 1
    effective_k_col = (ksizes[1] - 1) * rates[1] + 1
    padding_rows = max(0, (out_rows - 1) * strides[0] + effective_k_row - rows)
    padding_cols = max(0, (out_cols - 1) * strides[1] + effective_k_col - cols)
    # Pad the input
    padding_top = int(padding_rows / 2.)
    padding_left = int(padding_cols / 2.)
    padding_bottom = padding_rows - padding_top
    padding_right = padding_cols - padding_left
    paddings = (padding_left, padding_right, padding_top, padding_bottom)
    images = torch.nn.ZeroPad2d(paddings)(images)
    return images, paddings

def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

class RFERB(nn.Module):
    def __init__(self, dim) -> None:
        super().__init__()
        self.mid_dim = dim//2
        self.dim = dim
        self.act = nn.GELU()
        self.last_fc = nn.Conv2d(self.dim, self.dim, 1)

        self.fc = nn.Conv2d(self.mid_dim, self.mid_dim, 1)

        self.h_avgpool = nn.MaxPool2d((1, 3), (1, 1), (0, 1))
        self.w_avgpool = nn.MaxPool2d((3, 1), (1, 1), (1, 0))

        # Local feature extraction branch
        self.conv = nn.Conv2d(self.mid_dim, self.mid_dim, 3, 1, 1)
        self.dwconv = nn.Conv2d(self.mid_dim, self.mid_dim, 3, 1, 1, groups=self.mid_dim)

    def forward(self, x):
        self.h, self.w = x.shape[2:]
        short = x

        lfe = self.act(self.conv(x[:,:self.mid_dim,:,:]))

        h_avg = self.h_avgpool(x[:,self.mid_dim:,:,:])
        w_avg = self.w_avgpool(x[:,self.mid_dim:,:,:])
        hff = (h_avg + w_avg) / 2
        hff = self.dwconv(hff)
        hfe = self.act(self.fc(hff))

        x = torch.cat([lfe, hfe], dim=1)
        x = short + self.last_fc(x)
        return x