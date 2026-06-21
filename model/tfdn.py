import math
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms.functional import normalize
import collections
from einops import rearrange

import parseq
from TPInterpret import HAM
from preprocess import *

class DiffConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=0.7):
        super().__init__()
        groups = 1
        self.groups = groups
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.kernel_size = kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.vanilla_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            groups=groups, bias=bias
        )
        self.conv_cd = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.conv_ad = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.conv_hd = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.conv_vd = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)

        mid_ch = max(in_channels // 2, 4)
        self.theta_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),            # [B, C, 1, 1]
            nn.Conv2d(in_channels, mid_ch, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, 4, 1)             # [B, 4, 1, 1]
        )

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

        theta_map = self.theta_gen(x)          # [B, 4, 1, 1]
        theta = theta_map.view(B, 4)           # [B, 4]
        theta = torch.softmax(theta, dim=1)    

        k = self.kernel_size
        C_out, C_in = self.out_channels, self.in_channels

        # vanilla
        base_kernel = self.vanilla_conv.weight   # [C_out, C_in, k, k]
        base_kernel = base_kernel.unsqueeze(0).expand(B, -1, -1, -1, -1)  # [B, C_out, C_in, k, k]

        # CD
        W_cd = self.conv_cd.weight              # [C_out, C_in, k, k]
        W_cd_flat = W_cd.view(1, C_out, C_in, -1)            # [1, C_out, C_in, k*k]
        sum_flat = W_cd_flat.sum(-1, keepdim=True)           # [1, C_out, C_in, 1]
        theta_cd = theta[:, 0].view(B, 1, 1, 1)              # [B,1,1,1]
        cd_kernel_flat = W_cd_flat - theta_cd.unsqueeze(2) * sum_flat  # [B, C_out, C_in, k*k]
        cd_kernel = cd_kernel_flat.view(B, C_out, C_in, k, k)

        # AD
        W_ad = self.conv_ad.weight                          # [C_out, C_in, k, k]
        W_ad_roll = torch.roll(W_ad, shifts=(1, 1), dims=(2, 3))   # [C_out, C_in, k, k]
        theta_ad = theta[:, 1].view(B, 1, 1, 1, 1)          # [B,1,1,1,1]
        ad_kernel = W_ad.unsqueeze(0) - theta_ad * W_ad_roll.unsqueeze(0)  # [B, C_out, C_in, k, k]

        # HD
        W_hd = self.conv_hd.weight
        W_hd_flip = torch.flip(W_hd, dims=[2])
        theta_hd = theta[:, 2].view(B, 1, 1, 1, 1)
        hd_kernel = W_hd.unsqueeze(0) - theta_hd * W_hd_flip.unsqueeze(0)

        # VD
        W_vd = self.conv_vd.weight
        W_vd_flip = torch.flip(W_vd, dims=[3])
        theta_vd = theta[:, 3].view(B, 1, 1, 1, 1)
        vd_kernel = W_vd.unsqueeze(0) - theta_vd * W_vd_flip.unsqueeze(0)

        # [B, 5, C_out, C_in, k, k]
        all_kernels = torch.stack(
            [base_kernel, cd_kernel, ad_kernel, hd_kernel, vd_kernel],
            dim=1
        )

        # reshape kernel -> [B*5*C_out, C_in, k, k]
        weight = all_kernels.view(B * 5 * C_out, C_in, k, k)

        # reshape input -> [1, B*C_in, H, W]
        x_ = x.reshape(1, B * C_in, H, W)

        out = F.conv2d(
            x_, weight,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=B  
        )  # [1, B*5*C_out, H', W']

        _, _, H2, W2 = out.shape
        out = out.reshape(B, 5 * C_out, H2, W2)

        out = self.conv_trans(out)                  # [B, C_out, H', W']
        out = self.se(x) * out                # [B, C_out, H', W']
        return out

class TexturalEnhanceBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pointwise = nn.Conv2d(channels, channels, 1, 1, bias=False)
        self.depthwise = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, padding_mode='zeros')

        self.dc = DiffConv(channels, channels, 3, padding=1)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=1, stride=1, groups=channels)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.Mish()

    
    def forward(self, x):
        x_ = x.clone()
        x = self.depthwise(self.pointwise(x))
        x = F.gelu(self.dc(x))
        x = self.conv1(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.conv2(x) + x_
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

class GlobalContexturalModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # self.conv0 = nn.Conv2d(3, channels, 5, 1, 2)
        self.linear1 = nn.Linear(channels, channels)
        self.linear2 = nn.Linear(channels, channels)
        self.conv = nn.Conv2d(channels, channels, 3, 1, 1)
        self.silu = nn.SiLU()
        self.lru = LRU(channels, nn.PReLU(), unroll=True)
        self.linear3 = nn.Linear(channels, channels)
        
    
    def forward(self, x):
        *_, w = x.shape
        # x = self.conv0(x)
        x = rearrange(x, "b c h w -> b (h w) c")
        gated = self.silu(self.linear1(x))
        x = self.linear2(x)
        x = rearrange(x, 'b (h w) c -> b c h w', w=w)
        x = self.silu(self.conv(x))
        x = rearrange(x, "b c h w -> b (h w) c")
        x = self.lru(x)
        x = self.linear3(x * gated)
        x = torch.softmax(x, dim=1)
        x = rearrange(x, "b (h w) c -> b c h w", w=w)
        return x

class StructureEnhanceBlock(nn.Module):
    def __init__(self, channels, kernel=7, padding=3):
        super().__init__()
        self.pointwise = nn.Conv2d(channels, channels, 1, 1, bias=False)
        self.depthwise = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, padding_mode='zeros')
        self.conv0 = nn.Conv2d(channels, channels, kernel, 1, padding, groups=channels)
        self.conv1 = nn.Conv2d(channels, channels * 4, 1, 1)
        self.conv2 = nn.Conv2d(4 * channels, channels, 1, 1)
        self.gelu = nn.GELU()
        self.norm = nn.LayerNorm(channels)

        self.gcm = GlobalContexturalModule(channels)
    
    def forward(self, x):
        N, C, H, W = x.shape
        gca = self.gcm(x)

        x = self.pointwise(x)
        x = self.depthwise(x)

        x_ = x.clone()
        x = self.conv0(x).permute(0, 2, 3, 1)
        x = self.norm(x).permute(0, 3, 1, 2)
        x = self.gelu(self.conv1(x))
        x = self.conv2(x)
        x = x * gca + x_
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
        x = x.view(b[0], b[1], b[2], b[3])
        x = x.permute(0, 3, 1, 2)
        return x

class VisualDecoupleBlock(nn.Module):
    def __init__(self, channels):
        super(VisualDecoupleBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.Mish()

        self.teb = TexturalEnhanceBlock(channels)
        self.seb = StructureEnhanceBlock(channels, kernel=7, padding=3)

        self.gru1 = GruBlock(channels * 2, channels)
        self.gru2 = GruBlock(channels, channels)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x, text_emb):
        T = self.teb(x)
        S = self.seb(x)

        S1 = self.bn1(self.conv1(S))
        S1 = self.bn2(self.conv2(self.act(S1)))
        # fused = torch.sigmoid(T) * v + torch.sigmoid(S) * v
        fused = torch.sigmoid(T) * S1 + S
        # fused = S
        
        fused = torch.cat([fused, text_emb], 1)
        fused = self.gru1(fused.transpose(-1, -2)).transpose(-1, -2)
        fused = self.gru2(x + fused)
        return fused

class UpsampleBLock(nn.Module):
    def __init__(self, in_channels, up_scale):
        super(UpsampleBLock, self).__init__()
        self.conv = nn.Conv2d(in_channels, in_channels * up_scale ** 2, kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(up_scale)
        self.prelu = nn.Mish()

    def forward(self, x):
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        x = self.prelu(x)
        return x


class TFDN(nn.Module):
    def __init__(self, scale_factor=2, width=128, height=32, STN=False, srb_nums=5, mask=True, hidden_units=32, text_emb=37, out_text_channels=64):
        super(TFDN, self).__init__()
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
            setattr(self, 'block%d' % (i + 2), VisualDecoupleBlock(2 * hidden_units))

        with open("./model/parseq/config.yaml", "r") as f:
            config = yaml.load(f, yaml.SafeLoader)
        kwargs = collections.OrderedDict(config)
        self.tpg = parseq.PARSeq(**kwargs)
        model_path="./model/parseq/parseq-bb5792a6.pt"
        self.tpg.load_state_dict(torch.load(model_path))
        self.tpg = self.tpg.cuda()
        self.reduce = nn.Linear(384, text_emb) # PARSeq: 384
        nn.init.xavier_uniform_(self.reduce.weight)
        nn.init.constant_(self.reduce.bias, 0.)

        self.infoGen = HAM(text_emb, out_text_channels) # NCAP first HP
        self.emb_cls = text_emb

        setattr(self, 'block%d' % (srb_nums + 2),
                nn.Sequential(
                    nn.Conv2d(2 * hidden_units, 2 * hidden_units, kernel_size=3, padding=1),
                    nn.BatchNorm2d(2 * hidden_units)
                ))


        block_ = [UpsampleBLock(2 * hidden_units, 2) for _ in range(upsample_block_num)]
        block_.append(nn.Conv2d(2 * hidden_units, in_planes, kernel_size=9, padding=4))
        setattr(self, 'block%d' % (srb_nums + 3), nn.Sequential(*block_))
        self.tps_inputsize = [height // scale_factor, width // scale_factor]
        tps_outputsize = [height // scale_factor, width // scale_factor]
        num_control_points = 20
        tps_margins = [0.05, 0.05]
        self.srb_nums_list = [i+2 for i in range(srb_nums)]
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
        b, c, h, w = x.shape
        x_ = F.interpolate(x[:, :3, :, :], size=(32, 128), mode='bicubic', align_corners=True)
        x_ = normalize(x_, 0.5, 0.5)
        tp_ca, hidden_state = self.tpg(x_)

        if self.stn and self.training:
            _, ctrl_points_x = self.stn_head(x)
            x, _ = self.tps(x, ctrl_points_x)

        x = self.block1(x)
        shallow_features = x

        tp_ca = tp_ca.permute(1, 0, 2)
        hidden_state = hidden_state.permute(1, 0, 2)
        tp_nca = self.reduce(hidden_state)
        tp_nca = torch.softmax(tp_nca, dim=-1)
        text_label = torch.softmax(tp_ca, dim=-1)
        text_emb = rearrange(text_label, 'l n c -> n c 1 l')
        spatial_t_emb, _ = self.infoGen(x, text_emb, tp_nca)

        for i in range(self.srb_nums):
                x = getattr(self, 'block%d' % (i + 2))(x, spatial_t_emb)
        x = getattr(self, 'block%d' % (self.srb_nums + 2))(x)
        x = getattr(self, 'block%d' % (self.srb_nums + 3))(x + shallow_features)
        output = torch.tanh(x)

        return output, text_label.permute(1, 0, 2)


