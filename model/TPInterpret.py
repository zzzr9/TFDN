import torch
import torch.nn as nn
import torch.nn.functional as F
from .transformer import InfoTransformer, PositionalEncoding

class InfoGen(nn.Module):
    def __init__(self, nclass=37, output_size=32):
        super(InfoGen, self).__init__()

        self.tconv1 = nn.ConvTranspose2d(nclass, 512, 3, 2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(512)

        self.tconv2 = nn.ConvTranspose2d(512, 128, 3, 2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(128)

        self.tconv3 = nn.ConvTranspose2d(128, 64, 3, 2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(64)

        self.tconv4 = nn.ConvTranspose2d(64, output_size, 3, (2, 1), padding=(1, 0), bias=False)
        self.bn4 = nn.BatchNorm2d(output_size)

        # torch.Size([48, 37, 1, 26])
        # torch.Size([48, 512, 1, 51])
        # torch.Size([48, 128, 1, 101])
        # torch.Size([48, 64, 1, 201])
        # torch.Size([48, 64, 1, 203])

    def forward(self, t_embedding):
        x = F.relu(self.bn1(self.tconv1(t_embedding)))
        x = F.relu(self.bn2(self.tconv2(x)))
        x = F.relu(self.bn3(self.tconv3(x)))
        x = F.relu(self.bn4(self.tconv4(x)))
        return x

class TPInterpreter(nn.Module):
    def __init__(
                self,
                t_emb,
                out_text_channels,
                output_size=(16, 64),
                feature_in=64,
                t_encoder_num=1,
                t_decoder_num=2,
                 ):
        super(TPInterpreter, self).__init__()

        d_model = out_text_channels # * output_size[0]

        self.fc_in = nn.Linear(t_emb, d_model)
        self.fc_feature_in = nn.Linear(feature_in, d_model)

        self.activation = nn.PReLU()

        self.transformer = InfoTransformer(d_model=d_model,
                                          dropout=0.1,
                                          nhead=4,
                                          dim_feedforward=d_model,
                                          num_encoder_layers=t_encoder_num,
                                          num_decoder_layers=t_decoder_num,
                                          normalize_before=False,
                                          return_intermediate_dec=True, feat_height=output_size[0], feat_width=output_size[1])

        self.pe = PositionalEncoding(d_model=d_model, dropout=0.1, max_len=5000)

        self.output_size = output_size
        self.seq_len = output_size[1] * output_size[0] #output_size[1] ** 2 #
        self.init_factor = nn.Embedding(self.seq_len, d_model)

        self.masking = torch.ones(output_size)

        # self.tp_uper = InfoGen(t_emb, out_text_channels)

    def forward(self, image_feature, tp_input): # feats: [B, C, 32, 128], tp: [B, 37, 1, time_step]
        # H, W = self.output_size
        x = tp_input

        N_i, C_i, H_i, W_i = image_feature.shape
        H, W = H_i, W_i
        x_tar = image_feature

        # [1024, N, 64]
        x_im = x_tar.view(N_i, C_i, H_i * W_i).permute(2, 0, 1) # feats: [H*W, B, C]
        device = x.device
        x = x.permute(0, 3, 1, 2).squeeze(-1)    # tp: [B, T, 37]
        x = self.activation(self.fc_in(x))       # tp: [B, T, 64]
        N, L, C = x.shape

        x_pos = self.pe(torch.zeros((N, L, C)).to(device)).permute(1, 0, 2)  # pos: [T, B, C]
        mask = torch.zeros((N, L)).to(device).bool()                         # 
        x = x.permute(1, 0, 2)                                               # tp: [T, B, 64]

        text_prior, pr_weights = self.transformer(x, mask, self.init_factor.weight, x_pos, tgt=x_im, spatial_size=(H, W)) # self.init_factor.weight
        text_prior = text_prior.mean(0)

        # [N, L, C] -> [N, C, H, W]
        text_prior = text_prior.permute(1, 2, 0).view(N, C, H, W)
        return text_prior, pr_weights


class HAM(nn.Module):
    def __init__(
                self,
                t_emb,
                out_text_channels,
                output_size=(16, 64),
                hidden_state_emb=512,
                feature_in=64,
                t_encoder_num=1,
                t_decoder_num=2,
                 ):
        super(HAM, self).__init__()

        d_model = out_text_channels # * output_size[0]

        self.fc_in = nn.Linear(t_emb, d_model)
        # self.fc_feature_in = nn.Linear(feature_in, d_model)
        self.fc_hd = nn.Linear(t_emb, d_model)

        self.activation = nn.PReLU()

        self.transformer = InfoTransformer(d_model=d_model,
                                          dropout=0.1,
                                          nhead=4,
                                          dim_feedforward=d_model,
                                          num_encoder_layers=t_encoder_num,
                                          num_decoder_layers=1,
                                          normalize_before=False,
                                          return_intermediate_dec=True, feat_height=output_size[0], feat_width=output_size[1])
        
        self.transformer_NCA = InfoTransformer(d_model=d_model,
                                          dropout=0.1,
                                          nhead=4,
                                          dim_feedforward=d_model,
                                          num_encoder_layers=t_encoder_num,
                                          num_decoder_layers=t_decoder_num,
                                          normalize_before=False,
                                          return_intermediate_dec=True, feat_height=output_size[0], feat_width=output_size[1])

        self.pe = PositionalEncoding(d_model=d_model, dropout=0.1, max_len=5000)

        self.output_size = output_size
        self.seq_len = output_size[1] * output_size[0] #output_size[1] ** 2 #
        self.init_factor = nn.Embedding(self.seq_len, d_model)
        self.init_factor2 = nn.Embedding(self.seq_len, d_model)

        self.masking = torch.ones(output_size)

        # self.tp_uper = InfoGen(t_emb, out_text_channels)

    def forward(self, image_feature, tp_input, hidden_state): # feats: [B, C, 32, 128], tp: [B, 37, 1, time_step], hd: [T, B, 512]
        # H, W = self.output_size
        x = tp_input

        N_i, C_i, H_i, W_i = image_feature.shape
        H, W = H_i, W_i
        x_tar = image_feature

        # [1024, N, 64]
        x_im = x_tar.view(N_i, C_i, H_i * W_i).permute(2, 0, 1) # feats: [H*W, B, C]
        device = x.device
        x = x.permute(0, 3, 1, 2).squeeze(-1)    # tp: [B, T, 37]
        x = self.activation(self.fc_in(x))       # tp: [B, T, 64]
        N, L, C = x.shape

        hd = self.fc_hd(hidden_state)

        x_pos = self.pe(torch.zeros((N, L, C)).to(device)).permute(1, 0, 2)  # pos: [T, B, C]
        mask = torch.zeros((N, L)).to(device).bool()                         # 
        x = x.permute(1, 0, 2)                                               # tp: [T, B, 64]

        text_prior, pr_weights = self.transformer(x, mask, self.init_factor.weight, x_pos, tgt=x_im, spatial_size=(H, W)) # self.init_factor.weight
        text_prior = text_prior.mean(0)

        text_prior, pr_weights = self.transformer_NCA(hd, mask, self.init_factor2.weight, x_pos, tgt=text_prior, spatial_size=(H, W)) # self.init_factor.weight
        text_prior = text_prior.mean(0)

        # [N, L, C] -> [N, C, H, W]
        text_prior = text_prior.permute(1, 2, 0).view(N, C, H, W)
        return text_prior, pr_weights


