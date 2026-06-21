import torch
import torch.nn as nn
import torch.nn.functional as F
from model.transformer import *
from einops import rearrange, repeat, reduce
from model.Position_aware_module import BaseVision, BCNLanguage
from model.tps_spatial_transformer import TPSSpatialTransformer
from model.stn_head import STNHead
from model.SemanticRL import ParallelAtrousConv, GCBlock
from model.SemanticRL import SemanticRLModel as SemanticRepresent

SHUT_BN = False

class GradientGenerationModule(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(GradientGenerationModule, self).__init__()

    def forward(self, x):
        return x

class AffineModulate(nn.Module):
    def __init__(self, channel=64):
        super(AffineModulate, self).__init__()
        self.BN = nn.BatchNorm2d(channel)
        self.conv1x1_1 = nn.Sequential(
            nn.Conv2d(channel*2, channel, 1),
            nn.BatchNorm2d(channel),
            nn.PReLU(),
            nn.Conv2d(channel, channel, 1)
        )
        self.conv1x1_2 = nn.Sequential(
            nn.Conv2d(channel*2, channel, 1),
            nn.BatchNorm2d(channel),
            nn.PReLU(),
            nn.Conv2d(channel, channel, 1)
        )
        self.conv1x1_3 = nn.Sequential(
            nn.Conv2d(channel*2, channel, 1),
            nn.BatchNorm2d(channel),
            nn.PReLU(),
            nn.Conv2d(channel, channel, 1)
        )
        self.channel_attn = nn.Sequential(
            # Linear
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(16, 64), groups=64),  # 全局深度可分离
            nn.Conv2d(channel, channel, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, channel, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, channel, 1),
            nn.Sigmoid()
        )
        self.aggregation = nn.Sequential(
            nn.Conv2d(channel,channel,1),
            nn.BatchNorm2d(channel),
            nn.PReLU(),
            nn.Conv2d(channel,channel,1)
        )
        self.BN2 = nn.BatchNorm2d(channel)

    def forward(self,image_feature,tp_map):
        # tp_map = self.BN(tp_map)
        cat_feature = torch.cat([image_feature,tp_map],dim=1)
        x1,x2,x3 = self.conv1x1_1(cat_feature),self.conv1x1_2(cat_feature),self.conv1x1_3(cat_feature)
        x1 = self.channel_attn(x1)
        x2 = self.aggregation(x1*x2)
        return x3 + x2
        # return self.BN2(x3+x2)

# Locality Aware Attention
def generate_encoder(in_channels, max_len):
    pos = torch.arange(max_len).float().unsqueeze(1)

    i = torch.arange(in_channels).float().unsqueeze(0)
    angle_rates = 1 / torch.pow(10000, (2 * (i//2)) / in_channels)

    position_encoder = pos * angle_rates
    position_encoder[:, 0::2] = torch.sin(position_encoder[:, 0::2])
    position_encoder[:, 1::2] = torch.cos(position_encoder[:, 1::2])

    return position_encoder

class Adaptive2DPositionEncoder(nn.Module):
    def __init__(self, in_channels, max_w=200, max_h=200, dropout=0.1):
        super(Adaptive2DPositionEncoder, self).__init__()

        h_position_encoder = generate_encoder(in_channels, max_h)
        h_position_encoder = h_position_encoder.transpose(0, 1).view(1, in_channels, 1, max_h)

        w_position_encoder = generate_encoder(in_channels, max_w)
        w_position_encoder = w_position_encoder.transpose(0, 1).view(1, in_channels, max_w, 1)

        self.register_buffer('h_position_encoder', h_position_encoder)
        self.register_buffer('w_position_encoder', w_position_encoder)

        self.h_scale = self.scale_factor_generate(in_channels)
        self.w_scale = self.scale_factor_generate(in_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)

    def scale_factor_generate(self, in_channels):
        scale_factor = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        return scale_factor

    def forward(self, x):
        b, c, w, h = x.size()

        avg_pool = self.pool(x)

        h_pos_encoding = self.h_scale(avg_pool) * self.h_position_encoder[:, :, :, :h]
        w_pos_encoding = self.w_scale(avg_pool) * self.w_position_encoder[:, :, :w, :]

        out = x + h_pos_encoding + w_pos_encoding

        out = self.dropout(out)

        return out

class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature, dropout=0.1):
        super(ScaledDotProductAttention, self).__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, q, k, v, mask=None):
        attn = torch.matmul(q, k.transpose(2, 3)) / self.temperature
        if mask is not None:
            attn = attn.masked_fill(mask=mask, value=float('-inf'))
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        return out, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, in_channels, k_channels, v_channels, n_head=8, dropout=0.1):
        super(MultiHeadAttention, self).__init__()

        self.in_channels = in_channels
        self.k_channels = k_channels
        self.v_channels = v_channels
        self.n_head = n_head

        self.q_linear = nn.Linear(in_channels, n_head * k_channels)
        self.k_linear = nn.Linear(in_channels, n_head * k_channels)
        self.v_linear = nn.Linear(in_channels, n_head * v_channels)
        self.attention = ScaledDotProductAttention(temperature=k_channels ** 0.5, dropout=dropout)
        self.out_linear = nn.Linear(n_head * v_channels, in_channels)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, q, k, v, mask=None):
        b, q_len, k_len, v_len = q.size(0), q.size(1), k.size(1), v.size(1)

        q = self.q_linear(q).view(b, q_len, self.n_head, self.k_channels).transpose(1, 2)
        k = self.k_linear(k).view(b, k_len, self.n_head, self.k_channels).transpose(1, 2)
        v = self.v_linear(v).view(b, v_len, self.n_head, self.v_channels).transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)

        out, attn = self.attention(q, k, v, mask=mask)

        out = out.transpose(1, 2).contiguous().view(b, q_len, self.n_head * self.v_channels)
        out = self.out_linear(out)
        out = self.dropout(out)

        return out
        # return out, attn

class Conv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Conv, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, 1)
        self.activate = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(in_channels, out_channels, 1, 1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.dropout(self.activate(self.conv1(x)))
        x = self.dropout(self.activate(self.conv2(x)))
        x = self.conv3(x)
        return x

class LocalityAwareAttention(nn.Module):
    def __init__(self, n_heads=8, c=64):
        super(LocalityAwareAttention, self).__init__()
        self.adape = Adaptive2DPositionEncoder(64, 16, 64)
        c1 = c * 64
        c = c * 16
        self.norm1 = nn.LayerNorm(c)
        self.mha = MultiHeadAttention(c, c//n_heads, c//n_heads, n_heads, 0.1)
        # self.mha2 = MultiHeadAttention(c1, c1//n_heads, c1//n_heads, n_heads, 0.1)
        # self.norm = nn.LayerNorm(c1)
        # self.norm3 = nn.LayerNorm(c1)
        self.norm2 = nn.LayerNorm(c)
        self.LAFFN = Conv(64, 64)

    def forward(self, x):
        _, c, *_ = x.shape
        pos_x = self.adape(x)
        # x = rearrange(pos_x, 'b c w h -> b w (c h)')
        # x = self.norm(x)
        # x = self.mha2(x, x, x)
        # x = self.norm3(x)
        # x = rearrange(x, 'b w (c h) -> b c w h', c=c)

        x_ = rearrange(pos_x, 'b c w h -> b h (c w)')
        x_ = self.norm1(x_)
        x_ = self.mha(x_, x_, x_)
        x_ = self.norm2(x_)
        x_ = rearrange(x_, 'b h (c w) -> b c w h', c=c)

        # x_ = x + x_
        x_ = self.LAFFN(x_) + x_
        return x_
# ----------------------------------------------------------------------------------------

class RecurrentResidualBlock(nn.Module):
    def __init__(self, channels, text_emb=64):
        super(RecurrentResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.gru1 = GruBlock(channels, channels)
        # self.prelu = nn.ReLU()
        self.prelu = mish()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.gru2 = GruBlock(channels, channels)

    def forward(self, x):
        residual = self.conv1(x)
        if not SHUT_BN:
            residual = self.bn1(residual)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        if not SHUT_BN:
            residual = self.bn2(residual)
        residual = self.gru1(residual.transpose(-1, -2)).transpose(-1, -2)

        return self.gru2(x + residual)

class RecurrentResidualBlockAffine(nn.Module):
    def __init__(self, channels, text_channel=None):
        # channls = 64
        super(RecurrentResidualBlockAffine, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.gru1 = GruBlock(channels, channels)
        self.prelu = mish()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.gru2 = GruBlock(channels, channels) # + text_channels
        self.affine = AffineModulate(channel=channels)
        self.BN = nn.BatchNorm2d(channels)

    def forward(self, x, tp_map):
        residual = self.conv1(x)
        if not SHUT_BN:
            residual = self.bn1(residual)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        if not SHUT_BN:
            residual = self.bn2(residual)
        # AdaFM
        residual = self.affine(residual, tp_map)
        # SRB
        residual = self.gru1(residual.transpose(-1, -2)).transpose(-1, -2)

        return self.gru2(self.BN(x + residual))

class RecurrentResidualBlock_SL(nn.Module):
    def __init__(self, channels, text_emb=64):
        super(RecurrentResidualBlock_SL, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.gru1 = GruBlock(channels + text_emb, channels)
        # self.prelu = nn.ReLU()
        self.prelu = mish()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.gru2 = GruBlock(channels, channels)

    def forward(self, x, text_emb):
        residual = self.conv1(x)
        if not SHUT_BN:
            residual = self.bn1(residual)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        if not SHUT_BN:
            residual = self.bn2(residual)
        cat_features = torch.cat([residual, text_emb], dim=1)
        residual = self.gru1(cat_features.transpose(-1, -2)).transpose(-1, -2)

        return self.gru2(x + residual)

class RecurrentResidualBlock_LAA(nn.Module):
    def __init__(self, channels, text_emb=64):
        super(RecurrentResidualBlock_LAA, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        # self.gru1 = GruBlock(channels + text_emb, channels)
        # self.prelu = nn.ReLU()
        self.prelu = mish()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        # self.gru2 = GruBlock(channels, channels)
        self.affine = AffineModulate(64)
        self.locality_Aware_attention = LocalityAwareAttention()

    def forward(self, x, text_emb):
        residual = self.conv1(x)
        if not SHUT_BN:
            residual = self.bn1(residual)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        if not SHUT_BN:
            residual = self.bn2(residual)
        # fusion = residual + text_emb
        residual = self.affine(residual, text_emb)
        return x + self.locality_Aware_attention(residual)

        # residual = self.gru1(cat_features.transpose(-1, -2)).transpose(-1, -2)
        # return self.gru2(x + residual)


class RecurrentResidualBlock_TBSRN(nn.Module):
    def __init__(self, channels, text_emb=64):
        super(RecurrentResidualBlock_TBSRN, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        # self.gru1 = GruBlock(channels + text_emb, channels)
        # self.prelu = nn.ReLU()
        self.prelu = mish()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.fusion_conv = nn.Conv2d(channels + text_emb, channels, kernel_size=3, padding=1)
        # self.gru2 = GruBlock(channels, channels)
        self.semantic_fusion = SemanticFusion()
        # self.feature_enhancer = FeatureEnhancer()

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, text_emb):
        residual = self.conv1(x)
        if not SHUT_BN:
            residual = self.bn1(residual)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        if not SHUT_BN:
            residual = self.bn2(residual)
        residual = torch.cat([residual, text_emb], dim=1)
        residual = self.fusion_conv(residual)
        # residual = self.gru1(cat_features.transpose(-1, -2)).transpose(-1, -2)

        # return self.gru2(x + residual)
        size = residual.shape
        residual = residual.view(size[0],size[1],-1)
        # semantic = text_emb.view(size[0], size[1], -1)
        # residual = self.semantic_fusion(residual, semantic)
        residual = self.feature_enhancer(residual)
        residual = residual.resize(size[0], size[1], size[2], size[3])
        return x + residual

class SemanticFusion(nn.Module):
    def __init__(self):
        super(SemanticFusion, self).__init__()
        self.multihead = MultiHeadedAttention(h=4, d_model=128, dropout=0.1)
        self.mul_layernorm1 = LayerNorm(features=128)
        self.pff = PositionwiseFeedForward(128, 128)
        self.mul_layernorm3 = LayerNorm(features=128)
        self.linear = nn.Linear(128,64)
    
    def forward(self, conv_feature, semantic_feature):
        '''
        text : (batch, seq_len, embedding_size)
        global_info: (batch, embedding_size, 1, 1)
        conv_feature: (batch, channel, H, W)
        '''
        batch = conv_feature.shape[0]
        position2d = positionalencoding2d(64,16,64).float().cuda().unsqueeze(0).view(1,64,1024)
        position2d = position2d.repeat(batch,1,1)
        conv_feature = torch.cat([conv_feature, position2d],1) # batch, 128(64+64), 32, 128
        semantic_feature = torch.cat([semantic_feature, position2d], 1)

        result = conv_feature.permute(0, 2, 1).contiguous()
        semantic_feature = semantic_feature.permute(0, 2, 1).contiguous()
        origin_result = result
        result = self.mul_layernorm1(origin_result + self.multihead(result, semantic_feature, semantic_feature, mask=None)[0])
        origin_result = result
        result = self.mul_layernorm3(origin_result + self.pff(result))
        result = self.linear(result)
        return result.permute(0, 2, 1).contiguous()


class FeatureEnhancer(nn.Module):

    def __init__(self, d=64):
        super(FeatureEnhancer, self).__init__()

        self.multihead = MultiHeadedAttention(h=4, d_model=d, dropout=0.1)
        self.mul_layernorm1 = LayerNorm(features=d)

        self.pff = PositionwiseFeedForward(d, d)
        self.mul_layernorm3 = LayerNorm(features=d)
        self.position2d = positionalencoding2d(64,16,64).float().unsqueeze(0).view(1,64,1024)

        self.linear = nn.Linear(128,64)

    def forward(self, conv_feature):
        '''
        text : (batch, seq_len, embedding_size)
        global_info: (batch, embedding_size, 1, 1)
        conv_feature: (batch, channel, H, W)
        '''
        batch = conv_feature.shape[0]
        position2d = self.position2d.to(conv_feature.device).repeat(batch,1,1)
        conv_feature = torch.cat([conv_feature, position2d],1) # batch, 128(64+64), 32, 128
        # conv_feature = conv_feature + position2d
        result = conv_feature.permute(0, 2, 1).contiguous()
        origin_result = result
        result = self.mul_layernorm1(origin_result + self.multihead(result, result, result, mask=None)[0])
        origin_result = result
        result = self.mul_layernorm3(origin_result + self.pff(result))
        result = self.linear(result)
        return result.permute(0, 2, 1).contiguous()

def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class LayerNorm(nn.Module):
    "Construct a layernorm module (See citation for details)."

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        # print(features)
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2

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

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1, compress_attention=False):
        "Take in model size and number of heads."
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)
        self.compress_attention = compress_attention
        self.compress_attention_linear = nn.Linear(h, 1)

    def forward(self, query, key, value, mask=None, align=None):
        "Implements Figure 2"
        if mask is not None:
            # Same mask applied to all h heads.
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = \
            [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
             for l, x in zip(self.linears, (query, key, value))]

        # 2) Apply attention on all the projected vectors in batch.
        x, attention_map = attention(query, key, value, mask=mask,
                                     dropout=self.dropout, align=align)

        # 3) "Concat" using a view and apply a final linear.
        x = x.transpose(1, 2).contiguous() \
            .view(nbatches, -1, self.h * self.d_k)

        return self.linears[-1](x), attention_map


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


class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class RecurrentResidualBlock_SemanRepr(nn.Module):
    def __init__(self, channels, hidden_state, atrous_max_size, pac_nums, text_channel=None):
        # channls = 64
        super(RecurrentResidualBlock_SemanRepr, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.gru1 = GruBlock(channels, channels)
        self.prelu = mish()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.gru2 = GruBlock(channels, channels) # + text_channels
        self.affine = AffineModulate(channel=channels)
        self.BN = nn.BatchNorm2d(channels)
        # self.affine2 = AffineModulate(channels)

        out_channels = channels
        self.global_semantic = SemanticRepresent(channels, hidden_state, atrous_max_size=atrous_max_size, pac_nums=pac_nums)
        self.transform = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, groups=out_channels),
            nn.Conv2d(out_channels, out_channels, 1, groups=out_channels),
            nn.Conv2d(out_channels, out_channels, 1),
        )

    def forward(self, x, tp_map):
        residual = self.conv1(x)
        if not SHUT_BN:
            residual = self.bn1(residual)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        if not SHUT_BN:
            residual = self.bn2(residual)
        # AdaFM
        gf = self.global_semantic(x)
        gf = rearrange(gf, "b (c h w) -> b c h w", c=64, h=16)
        gf = self.transform(gf)
        residual = self.affine(residual, gf)
        # residual = self.affine(residual,tp_map)
        # SRB
        residual = self.gru1(residual.transpose(-1, -2)).transpose(-1, -2)

        return self.gru2(self.BN(x + residual))

class RecurrentResidualBlock_SemanReprT(nn.Module):
    def __init__(self, channels, hidden_state, atrous_max_size, pac_nums, text_channel=None):
        # channls = 64
        super(RecurrentResidualBlock_SemanReprT, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.gru1 = GruBlock(channels, channels)
        self.prelu = mish()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.gru2 = GruBlock(channels, channels) # + text_channels
        self.affine = AffineModulate(channel=channels)
        self.BN = nn.BatchNorm2d(channels)
        self.affine2 = AffineModulate(channels)

        out_channels = channels
        self.global_semantic = SemanticRepresent(channels, hidden_state, atrous_max_size=atrous_max_size, pac_nums=pac_nums)
        self.transform = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, groups=out_channels),
            nn.Conv2d(out_channels, out_channels, 1, groups=out_channels),
            nn.Conv2d(out_channels, out_channels, 1),
        )

    def forward(self, x, tp_map):
        residual = self.conv1(x)
        if not SHUT_BN:
            residual = self.bn1(residual)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        if not SHUT_BN:
            residual = self.bn2(residual)
        # AdaFM
        gf = self.global_semantic(x)
        gf = rearrange(gf, "b (c h w) -> b c h w", c=64, h=16)
        gf = self.transform(gf)
        residual = self.affine(residual, gf)
        residual = self.affine(residual,tp_map)
        # SRB
        residual = self.gru1(residual.transpose(-1, -2)).transpose(-1, -2)

        return self.gru2(self.BN(x + residual))

def icnr(tensor, scale=2, init=nn.init.kaiming_normal_):
    """ICNR initialization for sub-pixel conv (Aitken et al.)."""
    out_ch, in_ch, k1, k2 = tensor.shape
    subkernel = out_ch // (scale ** 2)
    weight = torch.zeros([subkernel, in_ch, k1, k2], device=tensor.device)
    init(weight)
    weight = weight.repeat_interleave(scale**2, dim=0)
    with torch.no_grad():
        tensor.copy_(weight)
    return tensor

class UpsampleBLock(nn.Module):
    def __init__(self, in_channels, up_scale):
        super(UpsampleBLock, self).__init__()
        self.conv = nn.Conv2d(in_channels, in_channels * up_scale ** 2, kernel_size=3, padding=1)

        self.pixel_shuffle = nn.PixelShuffle(up_scale)
        # self.prelu = nn.ReLU()
        self.prelu = mish()
        # icnr(self.conv.weight, scale=up_scale, init=nn.init.kaiming_normal_)
        # if self.conv.bias is not None:
        #     nn.init.zeros_(self.conv.bias)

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
        x = x.view(b[0], b[1], b[2], b[3])
        x = x.permute(0, 3, 1, 2)
        return x

class ContinueRefineBlock(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super(ContinueRefineBlock, self).__init__()
        self.nhead = 2
        self.d_model = hidden_channels
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.Mish(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels))
        self.pooling = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.IN = nn.InstanceNorm2d(hidden_channels)
        # self.pos_emb = PositionalEncoding(self.d_model, dropout=0.1, max_len=1024)
        # encoder_layer = TransformerEncoderLayer(d_model=self.d_model, nhead=self.nhead,
        #                                         dim_feedforward=self.d_model, dropout=0.1, activation='relu')
        # decoder_layer = TransformerDecoderLayer_QKV(self.d_model, nhead=self.nhead,
        #                                        dim_feedforward=self.d_model, dropout=0.1, activation='relu', self_attn=False)
        # self.spatial_encoder = TransformerEncoder(encoder_layer, num_layers=1)
        # self.spatial_decoder = TransformerDecoder_QKV(decoder_layer, num_layers=1)
        self.affine = nn.Conv2d(2, self.d_model, kernel_size=1)
        self.maxpooling = nn.AdaptiveAvgPool2d((1, 1))
        self.avgpooling = nn.AdaptiveAvgPool2d((1, 1))
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 32),
            nn.PReLU(),
            nn.Linear(32, in_channels),
        )
        self.sig = nn.Sigmoid()
        self.conv = nn.Conv2d(2, 1, 3, 1, 1)
        self.gru1 = GruBlock(hidden_channels)
        self.gru2 = GruBlock(hidden_channels)
        self.bn = nn.BatchNorm2d(hidden_channels)



    def forward(self, img_features, guidance_map): # [B, 64, 16, 64]
        x = self.block1(img_features)
        B, C, H, W = x.shape

        max_f, avg_f = self.maxpooling(x), self.avgpooling(x)
        max_f = self.mlp(max_f.view(B, -1))
        avg_f = self.mlp(avg_f.view(B, -1))

        channel_attention = self.sig((max_f + avg_f)).view(B, C, 1, 1)
        x = channel_attention * x
        max = torch.max(x,1)[0].unsqueeze(1)
        avg = torch.mean(x,1).unsqueeze(1)
        concat = torch.cat((max,avg), dim=1)

        s = self.conv(concat)
        x = self.sig(s) * x 

        # fusion
        

        res = self.gru1(x.transpose(-1, -2)).transpose(-1, -2)
        x = self.gru2(self.bn(res + x))

        self.affine()




        # spatial branch
        # x = x.view(B, C, H * W).contiguous().permute(2, 0, 1)
        # x = x + self.pos_emb(torch.zeros_like(x))

        # if len(guidance_map.shape) == 4:
        #     guidance_map = guidance_map.view(B, C, H * W).contiguous().permute(2, 0, 1)

        # spatial_features = self.spatial_encoder(x)
        # spatial_features = self.spatial_decoder(spatial_features, guidance_map, guidance_map)
        # guidance_map = guidance_map.permute(1, 2, 0).view(B, C, H, W)
        # spatial_features = spatial_features.permute(1, 0, 2).view(B, C, H, W)

        # [B, C, 16, 64]
        # spatial_features = self.IN(spatial_features)

        # min_features = F.interpolate(-1 * self.pooling(-1 * spatial_features), size=(H, W))
        # max_features = F.interpolate(self.pooling(spatial_features), size=(H, W))
        

        
        # affine_features = self.affine(torch.cat([min_features, max_features], dim=1))
        # spatial_attention = torch.sigmoid(affine_features)
        # guidance_map = spatial_attention * guidance_map + guidance_map

        # return img_features, guidance_map

class SemanticLocalityPrior(nn.Module):
    def __init__(self,config):
        super(SemanticLocalityPrior, self).__init__()
        self.vision = BaseVision(config)
        self.mean = torch.tensor([0.485, 0.456, 0.406])
        self.std = torch.tensor([0.229, 0.224, 0.225])

    def forward(self, images, normalize=True):
        B, C, H, W = images.shape
        device = images.device
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        if normalize:
            images = (images - self.mean[..., None, None])/self.std[..., None, None]
            
        v_res = self.vision(images)

        # attn_map = rearrange(v_res['attn_scores'], 'b c (h w) -> b c h w', h=H//2)
        attn_map = v_res['attn_scores']
        logits = v_res['logits']
        attn_map = F.interpolate(attn_map, scale_factor=2, mode='bicubic', align_corners=True)
        return attn_map, logits

class SemanticLocalityPrior_wGuidance(nn.Module):
    def __init__(self,config):
        super(SemanticLocalityPrior_wGuidance, self).__init__()
        self.vision = BaseVision(config)
        self.language = BCNLanguage(config)
        self.max_length = config.dataset_max_length + 1  # additional stop token
        self.mean = torch.tensor([0.485, 0.456, 0.406])
        self.std = torch.tensor([0.229, 0.224, 0.225])

    def forward(self, images,normalize=True):
        device = images.device
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        if normalize:
            images = (images - self.mean[..., None, None])/self.std[..., None, None]
            #images = (images * self.std[..., None, None])+self.mean[..., None, None]
        v_res = self.vision(images)

        a_res = v_res
        tokens = torch.softmax(a_res['logits'], dim=-1)
        lengths = a_res['pt_lengths']
        lengths.clamp_(2, self.max_length)
        l_res = self.language(tokens, lengths)
        lengths_l = l_res['pt_lengths']
        lengths_l.clamp_(2, self.max_length)
        v_attn_input = v_res['attn_scores']
        v_attn_input = F.interpolate(v_attn_input, scale_factor=2, mode='bicubic', align_corners=True)
        return v_attn_input, l_res['logits']


# class GCBlock(nn.Module):
#     def __init__(self, in_channels, reduction):
#         super(GCBlock, self).__init__()
#         self.conv1 = nn.Conv2d(in_channels, 1, 1)
#         self.transform = nn.Sequential(
#             nn.Conv2d(in_channels, in_channels//reduction, 1),
#             nn.BatchNorm2d(in_channels//reduction),
#             nn.PReLU(),
#             nn.Conv2d(in_channels//reduction, in_channels, 1)
#         )

#     def forward(self, x):
#         context = torch.softmax(self.conv1(x))
#         context = rearrange(context, 'b 1 h w -> b (h w) 1')
#         x_ = rearrange(x, 'b c h w -> b c (h w)')
#         x_ = torch.matmul(x_, context)
#         x_ = rearrange(x_, 'b c 1 -> b c 1 1')
#         return self.transform(x_) + x


class ParallelAtrousBlock(nn.Module):
    def __init__(self, in_channels, out_channels, ks, atrous_max_size=5):
        super(ParallelAtrousBlock, self).__init__()
        self.pac1 = ParallelAtrousConv(in_channels, out_channels, ks, "add", atrous_max_size)
        self.pac2 = ParallelAtrousConv(in_channels, out_channels, ks, "add", atrous_max_size)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, ks, padding='same'),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(),
            nn.Conv2d(out_channels, out_channels, ks, padding='same')
        )
        self.gcb1 = GCBlock(out_channels, 2)
        self.gcb2 = GCBlock(out_channels, 2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, ks, padding='same'),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(),
            nn.Conv2d(out_channels, out_channels, 1)
        )

        self.conv = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, ks, padding='same'),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(),
            nn.Conv2d(out_channels, out_channels, 1)
        )

    def forward(self, x, text_emb=None):
        n, c, h, w = x.shape
        if text_emb is None:
            text_emb = torch.zeros((n, 64, 16, 64), device=x.device)
        x1 = self.conv1(x)
        x2 = self.pac1(x)
        x3 = self.pac2(x)

        cat_x = torch.cat([x1, x2], dim=1)
        x = self.gcb1(self.conv(cat_x))
        cat_x = torch.cat([x, x3, text_emb], dim=1)
        x = self.gcb2(self.conv2(cat_x))

        return x
        

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride, padding, activation, bn):
        super(ResBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel, stride, padding)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel, stride, padding)
        self.activation = activation()
        self.bn = None
        if bn:
            self.bn = nn.BatchNorm2d(out_channels)
        
        self.conv1x1 = None
        if in_channels != out_channels:
            self.conv1x1 = nn.Conv2d(in_channels, out_channels, 1, 1)

    def forward(self, x):
        x_ = self.conv(x)
        if self.bn is not None:
            x_ = self.bn(x_)
        x_ = self.activation(x_)

        # 维持通道一致
        if self.conv1x1 is not None:
            x = self.conv1x1(x)

        return self.activation(self.conv2(x_)) + x
    

class SemanticTransform(nn.Module):
    def __init__(self, in_channels, out_channels, nums_rb):
        super(SemanticTransform, self).__init__()
        self.rb1 = ResBlock(in_channels, out_channels, 3, 1, 1, nn.ReLU, True)
        self.nums_rb = nums_rb + 1
        for i in range(nums_rb):
            setattr(self, f"rb{i + 2}", ResBlock(out_channels, out_channels, 3, 1, 1, nn.ReLU, True))
        
    def forward(self, x):
        for i in range(1, self.nums_rb + 1):
            x = getattr(self, f"rb{i}")(x)
        return x

class InclineConv(nn.Module):
    def __init__(self, in_channels, out_channels, bias=True, stride=1, mode=1):
        super(InclineConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mode = mode
        self.stride = (stride, stride) if isinstance(stride, int) else stride

        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, 3))
        self.bias = None
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        N, C, H, W = x.shape
        xp = F.pad(x, (1, 1, 1, 1), mode='constant', value=0.0)
        sh, sw = self.stride

        center = xp[:, :, 1:1+H:sh, 1:1+W:sw]

        if self.mode == 1: # pos
            left  = xp[:, :, 0:H:sh, 0:W:sw]
            right = xp[:, :, 2:H+2:sh, 2:W+2:sw]
        else:   # neg
            left  = xp[:, :, 2:H+2:sh, 0:W:sw]
            right = xp[:, :, 0:H:sh, 2:W+2:sw]

        w_left   = self.weight[:, :, 0].unsqueeze(-1).unsqueeze(-1) 
        w_center = self.weight[:, :, 1].unsqueeze(-1).unsqueeze(-1)
        w_right  = self.weight[:, :, 2].unsqueeze(-1).unsqueeze(-1)

        y = F.conv2d(left,   w_left) \
          + F.conv2d(center, w_center) \
          + F.conv2d(right,  w_right)

        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1, 1)
        return y

class DirectionalConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DirectionalConv, self).__init__()
        self.horizontal_conv = nn.Conv2d(out_channels, out_channels, kernel_size=(1, 3), stride=1, padding=(0, 1))
        self.vertical_conv = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1), stride=1, padding=(1, 0))
        self.right_incline_conv = InclineConv(out_channels, out_channels, stride=1, mode=1)
        self.left_incline_conv = InclineConv(out_channels, out_channels, stride=1, mode=-1)
    def forward(self, x):
        x1 = self.horizontal_conv(x)
        x2 = self.vertical_conv(x)
        x3 = self.right_incline_conv(x)
        x4 = self.left_incline_conv(x)

        x = torch.cat([x1, x2, x3, x4], 1)
        return x


# class LocalityAware_Transform(nn.Module):
#     def __init__(self, ):
#         super(LocalityAware_Transform, self).__init__()
#         self.affine = AffineModulate(64)
#         self.locality_Aware_attention = LocalityAwareAttention()

#     def forward(self, x, conv_features):
#         ...
