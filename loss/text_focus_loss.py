import torch
import torch.nn as nn
import numpy as np
from utils import util, ssim_psnr
import torchvision.transforms as TF
from loss.trans import Transformer, weight_cross_entropy, to_gray_tensor
from model.lapsrn import L1_Charbonnier_loss
import torch.nn.functional as F
from torch.autograd import Variable
from loss.transformer_english_decomposition import Transformer as Transformer_Stroke

class GradientPriorLoss(nn.Module):
    def __init__(self, ):
        super(GradientPriorLoss, self).__init__()
        self.func = nn.L1Loss()

    def forward(self, out_images, target_images):
        map_out = self.gradient_map(out_images)
        map_target = self.gradient_map(target_images)
        return self.func(map_out, map_target)

    @staticmethod
    def gradient_map(x):
        batch_size, channel, h_x, w_x = x.size()
        r = F.pad(x, (0, 1, 0, 0))[:, :, :, 1:]
        l = F.pad(x, (1, 0, 0, 0))[:, :, :, :w_x]
        t = F.pad(x, (0, 0, 1, 0))[:, :, :h_x, :]
        b = F.pad(x, (0, 0, 0, 1))[:, :, 1:, :]
        xgrad = torch.pow(torch.pow((r - l) * 0.5, 2) + torch.pow((t - b) * 0.5, 2) + 1e-6, 0.5)
        return xgrad

class EdgeGuidanceLoss(nn.Module):
    def __init__(self, ):
        super(EdgeGuidanceLoss, self).__init__()
        self.func = nn.L1Loss()
        
        kernel_const_hori = np.array([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]], dtype='float32')
        kernel_const_hori = torch.cuda.FloatTensor(kernel_const_hori).unsqueeze(0)
        self.weight_const_hori = nn.Parameter(data=kernel_const_hori, requires_grad=False)
        self.weight_hori = self.weight_const_hori

        kernel_const_vertical = np.array([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], dtype='float32')
        kernel_const_vertical = torch.cuda.FloatTensor(kernel_const_vertical).unsqueeze(0)
        self.weight_const_vertical = nn.Parameter(data=kernel_const_vertical, requires_grad=False)
        self.weight_vertical = self.weight_const_vertical
    
    def forward(self, out_images, target_images):
        
        map_out = self.gradient_map(out_images)
        map_target = self.gradient_map(target_images)
        return self.func(map_out, map_target)

    def gradient_map(self, x):
        weight_hori = Variable(self.weight_hori)
        weight_vertical = Variable(self.weight_vertical)
        
        weight_hori = weight_hori.expand(3,3,3,3)
        weight_vertical = weight_vertical.expand(3,3,3,3)
        
        weight_hori.requires_grad = False
        weight_vertical.requires_grad = False

        try:
            x_hori = F.conv2d(x, weight_hori, padding=1)
            #x_hori = self.conv2d_hori(x3)
        except:
            print('horizon error')
        try:
            x_vertical = F.conv2d(x, weight_vertical, padding=1)
            #x_vertical = self.conv2d_vertical(x3)
        except:
            print('vertical error')
        
        edge_detect = torch.pow(torch.pow(x_hori * 0.5, 2) + torch.pow(x_vertical * 0.5, 2) + 1e-6, 0.5)
        return edge_detect

class HingeLoss(nn.Module):
    def __init__(self, margin):
        super(HingeLoss, self).__init__()
        self.margin = margin

    def forward(self, x, y):
        hinge = 1 - x * y * self.margin
        hinge = torch.clamp(hinge, min=0)
        return hinge.mean()

class DiceLoss(nn.Module):
    '''
    Loss function from https://arxiv.org/abs/1707.03237,
    where iou computation is introduced heatmap manner to measure the
    diversity bwtween tow heatmaps.
    '''

    def __init__(self, eps=1e-6):
        super(DiceLoss, self).__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, gt, mask, weights=None):
        '''
        pred: one or two heatmaps of shape (N, 1, H, W),
            the losses of tow heatmaps are added together.
        gt: (N, 1, H, W)
        mask: (N, H, W)
        '''
        return self._compute(pred, gt, mask, weights)

    def _compute(self, pred, gt, mask, weights):
        if pred.dim() == 4:
            pred = pred[:, 0, :, :]
            gt = gt[:, 0, :, :]
        assert pred.shape == gt.shape
        assert pred.shape == mask.shape
        if weights is not None:
            assert weights.shape == mask.shape
            mask = weights * mask
        intersection = (pred * gt * mask).sum()

        union = (pred * mask).sum() + (gt * mask).sum() + self.eps
        loss = 1 - 2.0 * intersection / union
        assert loss <= 1
        return loss

class SemanticLoss(nn.Module):
    def __init__(self):
        super(SemanticLoss, self).__init__()
        self.lambda1 = 1.0
        self.lambda2 = 1.0
        self.kl_loss = torch.nn.KLDivLoss()

    def forward(self, pred_vec, gt_vec):
        norm_vec = torch.abs(gt_vec - pred_vec)
        margin_loss = torch.mean(norm_vec) #

        ce_loss = self.kl_loss(torch.log(pred_vec + 1e-20), gt_vec + 1e-20)
        return self.lambda1 * margin_loss + self.lambda2 * ce_loss

class TextFocusLoss(nn.Module):
    def __init__(self, cfg):
        super(TextFocusLoss, self).__init__()
        self.cfg = cfg
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.l1_loss = nn.L1Loss()
        self.ssim = ssim_psnr.SSIM()
        self.sem_loss = SemanticLoss()
        self.gradient = self.cfg.ARGS.gradient
        self.edge = self.cfg.ARGS.edge
        self.hinge = self.cfg.ARGS.hinge
        # self.npairloss = NPairLoss(cfg.CL.tau)
        # self.kl_Loss = torch.nn.KLDivLoss(reduction='batchmean')
        self.loss_weight = {"mse": 1, "mask": 0.02, "attention": 5, 'recognition': 0.00025, "ctc": 0.01, "finetune": 0.1, "gradient": 1e-4, "edge": 1e-4, "cont": 1}
        if cfg.TRAIN.loss_weight:
            self.loss_weight = cfg.TRAIN.loss_weight

        if self.hinge:
            self.mask_loss = nn.BCELoss()

        if self.gradient:
            self.GPLoss = GradientPriorLoss()
        
        if self.edge:
            self.EGLoss = EdgeGuidanceLoss()

        # self.gradient_loss = GradientLoss("l1")
        self.augmentations = TF.Compose(
            [TF.ColorJitter(brightness=0.5,contrast=0.5,saturation=0.5)]
        )
        if self.cfg.ARGS.attention:
            self.build_up_transformer()

        if self.cfg.ARGS.text_focus:
            self.build_up_transformer_stroke()
            self.english_stroke_alphabet = '0123456789'
            self.english_stroke_dict = {}
            for index in range(len(self.english_stroke_alphabet)):
                self.english_stroke_dict[self.english_stroke_alphabet[index]] = index

            stroke_decompose_lines = open('./dataset/english_decomposition.txt',
                        'r').readlines()
            self.dic = {}
            for line in stroke_decompose_lines:
                line = line.strip()
                character, sequence = line.split()
                self.dic[character] = sequence

    def build_up_transformer_stroke(self):
        transformer = Transformer_Stroke().cuda()
        transformer = nn.DataParallel(transformer)
        transformer.load_state_dict(torch.load("../pre-train/pretrain_transformer_stroke_decomposition.pth"))
        transformer.eval()
        self.transformer = transformer

    def build_up_transformer(self):
        transformer = Transformer().cuda()
        transformer.load_state_dict(torch.load(self.cfg.TRAIN.pretrained_trans))
        transformer.eval()
        transformer = nn.DataParallel(transformer,device_ids=range(self.cfg.TRAIN.ngpu))
        self.transformer = transformer

    def label_stroke_encoder(self, label):
        new_label_list = []
        for one_label in label:
            stroke_sequence = ''
            for character in one_label:
                if character not in self.dic:
                    continue
                else:
                    stroke_sequence += self.dic[character]
            stroke_sequence += '0'
            new_label_list.append(stroke_sequence)
        label = new_label_list

        batch = len(label)

        length = [len(i) for i in label]
        length_tensor = torch.Tensor(length).long().cuda()

        max_length = max(length)
        input_tensor = np.zeros((batch, max_length))
        for i in range(batch):
            for j in range(length[i] - 1):
                input_tensor[i][j + 1] = self.english_stroke_dict[label[i][j]]

        text_gt = []
        for i in label:
            for j in i:
                text_gt.append(self.english_stroke_dict[j])
        text_gt = torch.Tensor(text_gt).long().cuda()

        input_tensor = torch.from_numpy(input_tensor).long().cuda()
        return length_tensor, input_tensor, text_gt

    def label_encoder(self, label):
        batch = len(label)

        length = [len(i) for i in label]
        length_tensor = torch.Tensor(length).long().cuda()

        max_length = max(length)
        input_tensor = np.zeros((batch, max_length))
        for i in range(batch):
            for j in range(length[i] - 1):
                input_tensor[i][j + 1] = self.english_dict[label[i][j]]

        text_gt = []
        for i in label:
            for j in i:
                text_gt.append(self.english_dict[j])
        text_gt = torch.Tensor(text_gt).long().cuda()

        input_tensor = torch.from_numpy(input_tensor).long().cuda()
        return length_tensor, input_tensor, text_gt


    def forward(self,sr_img, hr_img, label_tensor, sem):
        label_id, length_tensor, input_tensor, text_gt = label_tensor[0]
        loss_dict = {}
        w = self.loss_weight

        mse_loss = self.mse_loss(sr_img, hr_img)
        loss_dict['mse'] = mse_loss.detach()
        loss = w["mse"] * mse_loss
        if self.cfg.ARGS.attention:
            hr_pred, word_attention_map_gt, hr_correct_list = self.transformer(to_gray_tensor(hr_img), length_tensor,
                                                                        input_tensor, test=False)
            sr_pred, word_attention_map_pred, sr_correct_list = self.transformer(to_gray_tensor(sr_img), length_tensor,
                                                                            input_tensor, test=False)
            
            
            attention_loss = self.l1_loss(word_attention_map_gt, word_attention_map_pred)
            loss_dict["attention"] = attention_loss
            loss += w["attention"] * attention_loss

            if self.cfg.ARGS.recognition:
                recognition_loss = weight_cross_entropy(sr_pred, text_gt)
                loss_dict["recognition"] = recognition_loss.detach()
                loss += w["recognition"] * recognition_loss
        
        if self.cfg.ARGS.text_focus:
            labels = label_tensor[1]
            length_tensor, input_tensor, text_gt = self.label_stroke_encoder(labels)
            hr_pred, word_attention_map_gt, hr_correct_list = self.transformer(to_gray_tensor(hr_img), length_tensor,
                                                                          input_tensor, test=False)
            sr_pred, word_attention_map_pred, sr_correct_list = self.transformer(to_gray_tensor(sr_img), length_tensor,
                                                                            input_tensor, test=False)

            # select correct
            correct_flag = False
            correct_list = []
            for i in range(len(hr_correct_list)):
                if hr_correct_list[i] and sr_correct_list[i]:
                    correct_list.append(True)
                else:
                    correct_list.append(False)
            
            if len(correct_list) == 0 and correct_flag:
                attention_loss = 0
            else:
                if correct_flag:
                    correct_list = torch.Tensor(correct_list)
                    word_attention_map_gt = word_attention_map_gt[correct_list==True]
                    word_attention_map_pred = word_attention_map_pred[correct_list==True]

                attention_loss = self.l1_loss(word_attention_map_gt, word_attention_map_pred)
            loss_dict["text_focus"] = attention_loss.detach()
            loss += w["text_focus"] * attention_loss

        if self.gradient:
            gpl = self.GPLoss(sr_img[:, :3, :, :], hr_img[:, :3, :, :])
            loss_dict["gradient"] = gpl.detach()
            loss += w["gradient"] * gpl

        if self.hinge:
            lr_sem, hr_mask = sem[0]["hinge"], sem[1]["hinge"]
            m_loss = self.mask_loss(lr_sem, hr_mask)
            loss_dict["mask"] = m_loss.detach()
            loss += w["mask"] * m_loss
            

        # if self.hinge: 
        #     lr_sem, hr_mask = sem
        #     kl_loss = self.kl_loss(lr_sem, hr_mask)
        #     loss_dict["kl"] = kl_loss.detach()
        #     loss += kl_loss * w["kl"]

        # loss_dict = {'mse': mse_loss}
        # loss = w["mse"] * mse_loss

        # new loss testing
        if self.cfg.ARGS.finetune:
            logits, hr_sem = sem[0]["finetune"], sem[1]["finetune"]
            finetune_loss = self.sem_loss(logits, hr_sem)
            loss += finetune_loss * w["finetune"]
            loss_dict["finetune"] = finetune_loss 
        
        return loss, loss_dict, self.loss_weight
