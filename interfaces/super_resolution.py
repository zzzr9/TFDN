import torch
import os
from datetime import datetime
import pickle
import copy
from utils import util, ssim_psnr
from IPython import embed
import torch.nn as nn
import torch.nn.functional as F
import cv2
from interfaces import base
from utils.metrics import get_string_aster, get_string_crnn, Accuracy,get_string_abinet,get_string_parseq
from utils.util import str_filt
import numpy as np
# from ptflops import get_model_complexity_info
from util import MMetrics, accuracy
import editdistance
import time
import yaml
import collections
import logging
from dataset.dataset import Lable2Tensor
from torch import optim as optim
import lpips
from DISTS_pytorch import DISTS
import setup
# from model_my.contrastive_learning.cl_loss import NPairLoss
from loss import cont_loss
from functools import partial
from tqdm import tqdm
from PIL import Image
import torchvision
from torchvision import transforms
from model.tpgsr import rgb2mask

abi_charset = setup.CharsetMapper()
label2tensor = Lable2Tensor()
ssim = ssim_psnr.SSIM()

from loss.perceptual_loss import PerceptualLoss
from loss.text_focus_loss import SemanticLoss, GradientPriorLoss

vgg_loss = PerceptualLoss(loss_weight=0.01).cuda()
semantic_loss = SemanticLoss().cuda()
gradient_loss = GradientPriorLoss().cuda()
l2 = nn.MSELoss().cuda()

from typing import Iterable, Dict, List, Tuple, Hashable

def label_encode(labels: Iterable[Hashable], start: int = 0
                ) -> Tuple[List[int], Dict[Hashable, int]]:
    label2id: Dict[Hashable, int] = {}
    encoded: List[int] = []
    for s in labels:
        if s not in label2id:
            label2id[s] = start + len(label2id)
        encoded.append(label2id[s])
    return encoded, label2id

class TextSR(base.TextBase):
    def get_test_model(self):
        test_bible = {}
        aster_info = None
        if self.args.test_model == "CRNN":
            crnn, aster_info = self.CRNN_init()
            crnn.eval()
            test_bible["CRNN"] = {
                        'model': crnn,
                        'data_in_fn': self.parse_crnn_data,
                        'string_process': get_string_crnn
                    }
        elif self.args.test_model == "ASTER":
            aster_real, aster_info = self.Aster_init() # init ASTER model
            test_bible["ASTER"] = {
                'model': aster_real,
                'data_in_fn': self.parse_aster_data,
                'string_process': get_string_aster
            }
        elif self.args.test_model == "MORAN":
            moran = self.MORAN_init()
            if isinstance(moran, torch.nn.DataParallel):
                moran.device_ids = [0]
            test_bible["MORAN"] = {
                'model': moran,
                'data_in_fn': self.parse_moran_data,
                'string_process': get_string_crnn
            }

        elif self.args.test_model == 'ABINet':
            abinet = self.ABINet_init()
            test_bible["ABINet"] = {
                'model': abinet,
                'data_in_fn': self.parse_abinet_data,
                'string_process': get_string_abinet
            }

        elif self.args.test_model == 'MATRN':
            matrn = self.MATRN_init()
            test_bible["MATRN"] = {
                'model': matrn,
                'data_in_fn': self.parse_abinet_data,
                'string_process': get_string_abinet
            }

        elif self.args.test_model == 'PARSeq':
            parseq = self.PARSeq_init()
            test_bible["PARSeq"] = {
                'model': parseq,
                'data_in_fn': self.parse_parseq_data,
                'string_process': get_string_parseq
            }
        return test_bible, aster_info

    def get_predict_string(self, aster, aster_dict, aster_output, aster_info):
        if self.args.test_model == "CRNN":
            predict_result = aster[0]["string_process"](aster_output)
        elif self.args.test_model == "ASTER":
            predict_result, _ = aster[0]["string_process"](
                aster_output['output']['pred_rec'],
                aster_dict['rec_targets'],
                dataset=aster_info
            )
        elif self.args.test_model == "MORAN":
            preds, preds_reverse = aster_output[0]
            _, preds = preds.max(1)
            sim_preds = self.converter_moran.decode(preds.data, aster_dict[1].data)
            predict_result = [pred.split('$')[0] for pred in sim_preds]
        elif self.args.test_model in ['ABINet','MATRN']:
            # 对识别字典做处理
            predict_result = aster[0]['string_process'](aster_output,abi_charset)[0]
        return predict_result

    def get_predict_tensor(self, aster, aster_dict):
        if self.args.test_model == "MORAN":
            # aster_output_sr = aster[0]["model"](*aster_dict_sr)
            aster_output = aster[0]["model"](
                aster_dict[0],
                aster_dict[1],
                aster_dict[2],
                aster_dict[3],
                test=True,
                debug=True
            )
        else:
            aster_output = aster[0]["model"](aster_dict) # 对超分结果进行识别
        return aster_output

    def model_inference(self, images_lr, images_hr, sr_model, rl_model, aster, i):
        ret_dict = {}
        ret_dict['duration']= 0.
        images_sr = []
        before = time.time()
        with torch.no_grad():
            cascade_images, lr_sem = sr_model(images_lr)
        after = time.time()
        ret_dict["duration"] += (after - before)
        images_sr.append(cascade_images)
        ret_dict["images_sr"] = images_sr
        return ret_dict

    def train(self):
        cfg = self.config.TRAIN
        train_dataset, train_loader = self.get_train_data()
        val_dataset_list, val_loader_list = self.get_val_data()
        sr_model, image_crit = self.generator_init()

        test_bible, aster_info = self.get_test_model()
        optimizer = self.optimizer_init(sr_model)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 400, 0.1)
        
        hr_sem = {}
        if self.args.finetune:
            # from model.crnn import CRNN
            from model.parseq import PARSeq
            with open("./model/parseq/config.yaml", "r") as f:
                config = yaml.load(f, yaml.SafeLoader)
            kwargs = collections.OrderedDict(config)
            recog = PARSeq(**kwargs).to(self.device)
            model_path="./model/parseq/parseq-bb5792a6.pt"
            recog.load_state_dict(torch.load(model_path))

        dataset_names = self.dir_names
        metrics_logger = MMetrics(dataset_names, [1619, 1411, 1343])
        metrics_logger.registers(["acc", "psnr", "ssim"])
        
        converge_list = []

        sr_model.train()
        for epoch in range(cfg.epochs):
            for j, data in (enumerate(train_loader)):
                iters = len(train_loader) * epoch + j + 1
                for p in sr_model.parameters():
                    p.requires_grad = True

                images_hr, _, images_lr, _, _, label_strs, label_vecs, weighted_mask, weighted_tics = data

                images_lr = images_lr.to(self.device) # [1,4,16,64]
                images_hr = images_hr.to(self.device) # [1,4,32,128]
                label_tensor = label2tensor.getlabletensor(label_strs)
                label_tensor = [label_tensor, label_strs]

                cascade_images, lr_sem = sr_model(images_lr)

                if self.args.finetune:
                    hr_im = self.parse_parseq_data(images_hr[:, :3, :, :])
                    hr_im = hr_im.detach().clone()
                    hr_sem = torch.softmax(recog(hr_im), dim=-1)
                
                per_loss = vgg_loss(images_hr[:, :3, :, :], cascade_images[:, :3, :, :])
                gp_loss = gradient_loss(cascade_images[:, :3, :, :], images_hr[:, :3, :, :]) * 1e-4
                finetune_loss = semantic_loss(lr_sem, hr_sem)
                mse_loss = l2(cascade_images, images_hr)
                loss = per_loss + gp_loss + finetune_loss + mse_loss
                loss_im = loss.mean() * 100

                optimizer.zero_grad()
                loss_im.backward()
                torch.nn.utils.clip_grad_norm_(sr_model.parameters(), 0.25)
                # torch.nn.utils.clip_grad_norm_(rl_model.parameters(), 0.25)
                optimizer.step()
                torch.cuda.empty_cache()

                best_model_info = metrics_logger.get_best()
                best_history_acc = metrics_logger.metrics_current_best["acc"]

                if iters % cfg.displayInterval == 0:
                    logging.info(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                                 f"Epoch: [{epoch}][{j + 1}/{len(train_loader)}] "
                                 f"loss: {loss_im.detach().item():.4f}")

                if iters % cfg.VAL.valInterval == 0:
                    logging.info('======================================================')
                    for k, val_loader in enumerate(val_loader_list):
                        data_name = cfg.VAL.val_data_dir[k].split('/')[-1]
                        logging.info(f'evaling {data_name}')
                        sr_model.eval()
                        # rl_model.eval()
                        for p in sr_model.parameters():
                            p.requires_grad = False

                        metrics_dict = self.eval(
                            sr_model,
                            None,
                            val_loader,
                            image_crit,
                            iters,
                            [test_bible[self.args.test_model], None, None],
                            aster_info,
                            data_name
                        )
                        metrics_logger.write("psnr", metrics_dict["psnr_avg"], data_name, epoch)
                        metrics_logger.write("ssim", metrics_dict["ssim_avg"], data_name, epoch)
                        best = metrics_logger.write("acc", metrics_dict["accuracy"], data_name, epoch)
                        logging.info(f"best_{data_name} = {metrics_logger.get_best('acc', data_name) * 100: .2f}%")

                        for p in sr_model.parameters():
                            p.requires_grad = True
                        sr_model.train()
                        # rl_model.train()

                        converge_list.append({'iterator': iters,
                                              'acc': metrics_dict['accuracy'],
                                              'psnr': metrics_dict['psnr_avg'],
                                              'ssim': metrics_dict['ssim_avg']})

                    best = metrics_logger.average("acc", epoch)
                    best_model_info = metrics_logger.get_best()
                    best_history_acc = metrics_logger.metrics_current_best["acc"]
                    if best:
                        metrics_logger.average("psnr", epoch)
                        metrics_logger.average("ssim", epoch)
                        best_model_info = metrics_logger.get_best()
                        logging.info("saving best model")
                        logging.info(f"avg_acc {metrics_logger.get_best('acc') * 100:.3f}%, best psnr {metrics_logger.get_best('psnr'):.4f}, best ssim {metrics_logger.get_best('ssim'):.4f}")
                        self.save_checkpoint(sr_model, None, epoch, iters, True, best_history_acc, best_model_info, converge_list)
                    logging.info('======================================================')

                if iters % cfg.saveInterval == 0:
                    best_model_info = metrics_logger.get_best()
                    self.save_checkpoint(sr_model, None, epoch, iters, False, best_history_acc, best_model_info, converge_list)
            lr_scheduler.step()

    def eval(self, sr_model, rl_model, val_loader, image_crit, index, aster, aster_info, data_name=None):
        n_correct_lr = 0
        n_correct_hr = 0
        sum_images = 0
        metric_dict = {
                       'psnr_lr': [],
                       'ssim_lr': [],
                       'cnt_psnr_lr': [],
                       'cnt_ssim_lr': [],
                       'psnr': [],
                       'ssim': [],
                       'cnt_psnr': [],
                       'cnt_ssim': [],
                       'accuracy': 0.0,
                       'psnr_avg': 0.0,
                       'ssim_avg': 0.0,
                        'edis_LR': [],
                        'edis_SR': [],
                        'edis_HR': [],
                        'LPIPS_VGG_LR': [],
                        'LPIPS_VGG_SR': [],
                        'DISTS_SR': [],
                       }

        counters = {0: 0}
        image_counter = 0
        rec_str = ""

        sr_infer_time = 0
        global_count = 0

        for i, data in (enumerate(val_loader)):
            images_hrraw, images_lrraw, images_HRy, images_lry, label_strs, label_vecs_gt = data
            # print("label_strs:", label_strs)
            images_lr = images_lrraw.to(self.device)
            images_hr = images_hrraw.to(self.device)


            val_batch_size = images_lr.shape[0]
            ret_dict = self.model_inference(images_lr, images_hr, sr_model, rl_model, aster, i)
            sr_infer_time += ret_dict["duration"]

            images_sr = ret_dict["images_sr"]

            aster_dict_lr = aster[0]["data_in_fn"](images_lr[:, :3, :, :])
            aster_dict_hr = aster[0]["data_in_fn"](images_hr[:, :3, :, :])
            aster_output_lr = self.get_predict_tensor(aster, aster_dict_lr)
            aster_output_hr = self.get_predict_tensor(aster, aster_dict_hr)
            if type(images_sr) == list:
                predict_result_sr = []
                image = images_sr[0]
                aster_dict_sr = aster[0]["data_in_fn"](image[:, :3, :, :])

                aster_output_sr = self.get_predict_tensor(aster, aster_dict_sr)
                predict_result_sr_ = self.get_predict_string(aster, aster_dict_sr, aster_output_sr, aster_info)
                predict_result_sr.append(predict_result_sr_)

                img_lr = torch.nn.functional.interpolate(images_lr, images_hr.shape[-2:], mode="bicubic")
                img_sr = torch.nn.functional.interpolate(images_sr[-1], images_hr.shape[-2:], mode="bicubic")

                metric_dict['psnr'].append(self.cal_psnr(img_sr[:, :3], images_hr[:, :3]))
                metric_dict['ssim'].append(self.cal_ssim(img_sr[:, :3], images_hr[:, :3]))


                metric_dict['psnr_lr'].append(self.cal_psnr(img_lr[:, :3], images_hr[:, :3]))
                metric_dict['ssim_lr'].append(self.cal_ssim(img_lr[:, :3], images_hr[:, :3]))


            else:
                aster_dict_sr = aster[0]["data_in_fn"](images_sr[:, :3, :, :])
                
                aster_output_sr = self.get_predict_tensor(aster, aster_dict_sr)
                predict_result_sr = self.get_predict_string(aster, aster_dict_sr, aster_output_sr, aster_info)

                img_lr = torch.nn.functional.interpolate(images_lr, images_sr.shape[-2:], mode="bicubic")
                metric_dict['psnr'].append(self.cal_psnr(images_sr[:, :3], images_hr[:, :3]))
                metric_dict['ssim'].append(self.cal_ssim(images_sr[:, :3], images_hr[:, :3]))

                metric_dict['psnr_lr'].append(self.cal_psnr(img_lr[:, :3], images_hr[:, :3]))
                metric_dict['ssim_lr'].append(self.cal_ssim(img_lr[:, :3], images_hr[:, :3]))

            predict_result_lr = self.get_predict_string(aster, aster_dict_lr, aster_output_lr, aster_info)
            predict_result_hr = self.get_predict_string(aster, aster_dict_hr, aster_output_hr, aster_info)
            filter_mode = 'lower'
            # show image
            right, false = [], []
            for batch_i in range(images_lr.shape[0]):
                label = label_strs[batch_i]
                image_counter += 1
                rec_str += str(image_counter) + ".jpg," + label + "\n"

                if str_filt(predict_result_sr[0][batch_i], filter_mode) == str_filt(label, filter_mode):
                    right.append(batch_i)
                    counters[0] += 1
                else:
                    false.append(batch_i)
                if str_filt(predict_result_lr[batch_i], filter_mode) == str_filt(label, filter_mode):
                    n_correct_lr += 1
                if str_filt(predict_result_hr[batch_i], filter_mode) == str_filt(label, filter_mode):
                    n_correct_hr += 1
            sum_images += val_batch_size
            torch.cuda.empty_cache()

            if self.args.t == 'test' and self.args.vis_dir != '':
                mode = data_name
                ls = []
                for s in label_strs:
                    ls.append(self.remove_invalid_char(s))
                right = torch.tensor(right).to(img_sr.device)
                false = torch.tensor(false).to(img_sr.device)
                img_sr: torch.Tensor
                config = dict(mode=mode, state='right', index=right)
                self.tripple_display(img_lr, img_sr, images_hr, predict_result_lr, predict_result_sr[0], ls, index=i, config=config, global_count=global_count)
                config['state'], config['index'] = 'false', false
                self.tripple_display(img_lr, img_sr, images_hr, predict_result_lr, predict_result_sr[0], ls, index=i, config=config, global_count=global_count)
                global_count += img_sr.shape[0]

        
        psnr_avg = sum(metric_dict['psnr']) / (len(metric_dict['psnr']) + 1e-10)
        ssim_avg = sum(metric_dict['ssim']) / (len(metric_dict['ssim']) + 1e-10)

        psnr_avg_lr = sum(metric_dict['psnr_lr']) / (len(metric_dict['psnr_lr']) + 1e-10)
        ssim_avg_lr = sum(metric_dict['ssim_lr']) / (len(metric_dict['ssim_lr']) + 1e-10)

        lpips_vgg_lr, lpips_vgg_sr, dists_sr = 0, 0, 0
        logging.info(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}]\t'
                    #  f'loss_rec {0:.3f}| loss_im {1:.3f}\t'
                     f'PSNR {float(psnr_avg):.2f} | SSIM {float(ssim_avg):.4f}\t'
                     f'LPIPS {float(lpips_vgg_sr):.4f} | DISTS {float(dists_sr):.4f}\t')

        logging.info(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}]\t'
                     f'PSNR_LR {float(psnr_avg_lr):.2f} | SSIM_LR {float(ssim_avg_lr):.4f}\t'
                     f'LPIPS_LR {float(lpips_vgg_lr):.4f}\t')

        logging.info('save display images')

        accuracy = round(counters[0] / sum_images, 4)

        accuracy_lr = round(n_correct_lr / sum_images, 4)
        accuracy_hr = round(n_correct_hr / sum_images, 4)
        psnr_avg = round(psnr_avg.item(), 6)
        ssim_avg = round(ssim_avg.item(), 6)


        logging.info(f'sr_accuray_iter: {accuracy * 100:.2f}%')

        logging.info(f'lr_accuray: {accuracy_lr * 100:.2f}%')
        logging.info(f'hr_accuray: {accuracy_hr * 100:.2f}%')
        metric_dict['accuracy'] = accuracy
        metric_dict['psnr_avg'] = psnr_avg
        metric_dict['ssim_avg'] = ssim_avg

        logging.info(f"sum_images: {sum_images}")

        return metric_dict

    def test(self):
        total_acc = {}
        val_dataset_list, val_loader_list = self.get_val_data()
        sr_model, image_crit = self.generator_init()

        logging.info(f'Using text recognizer {self.args.test_model}')
        test_bible, aster_info = self.get_test_model()

        self.lpips = lpips.LPIPS(net="vgg")
        self.dists = DISTS()

        # rl_model.eval()
        sr_model.eval()
        for k, val_loader in enumerate(val_loader_list):
            data_name = self.dir_names[k]
            logging.info(f'testing {data_name}')
            sr_model.eval()
            for p in sr_model.parameters():
                p.requires_grad = False

            metrics_dict = self.eval(
                sr_model,
                None,
                val_loader,
                image_crit,
                0,
                [test_bible[self.args.test_model], None, None],
                aster_info,
                data_name
            )
            acc = float(metrics_dict['accuracy'])
            total_acc[data_name]=acc
            logging.info(f"best_{data_name} = {acc * 100:.2f}%")

        avg_acc = 100*(total_acc['easy']*1619+total_acc['medium']*1411+total_acc['hard']*1343)/(1343+1411+1619)
        logging.info(f"avg_acc(Easy,Medium,Hard) is {avg_acc:.3f}")
        logging.info(f'Test with recognizer {self.args.test_model} finished!')

    def demo(self):
        mask_ = self.args.mask

        def transform_(path):
            img = Image.open(path)
            # img = img.resize((256, 32), Image.BICUBIC)
            img = img.resize((64, 16), Image.BICUBIC)
            img_tensor = transforms.ToTensor()(img)
            if mask_:
                if self.config.ARGS.model == 'tsrnm':
                    img = np.array(img_tensor)
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                    mask = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize=31, C=10)
                else:
                    mask = img.convert('L')
                    thres = np.array(mask).mean()
                    mask = mask.point(lambda x: 0 if x > thres else 255)
                mask = transforms.ToTensor()(mask)
                img_tensor = torch.cat((img_tensor, mask), 0)
            img_tensor = img_tensor.unsqueeze(0)
            return img_tensor

        model_dict = self.generator_init()
        model, image_crit = model_dict
        test_bible, aster_info = self.get_test_model()
        
        if self.config.ARGS.model != 'bicubic':
            for p in model.parameters():
                p.requires_grad = False
            model.eval()
        n_correct = 0
        sum_images = 0
        time_begin = time.time()
        sr_time = 0
        aster = [test_bible[self.args.test_model], None, None]
        # save_path = os.path.join(self.config.ARGS.demo_dir, f'sr/{self.config.ARGS.model}_{self.args.test_model}')
        # os.makedirs(save_path, exist_ok=True)
        dir_name = f"{self.config.ARGS.demo_dir}/lr"
        for im_name in tqdm(os.listdir(dir_name)):
            if im_name.split('_')[-1] == "mask.png":
                continue
            images_lr = transform_(os.path.join(dir_name, im_name))
            images_lr = images_lr.to(self.device)
            sr_beigin = time.time()
            images_sr, _ = model(images_lr)

            sr_end = time.time()
            sr_time += sr_end - sr_beigin
            aster_dict_lr = aster[0]["data_in_fn"](images_lr[:, :3, :, :])
            aster_output_lr = self.get_predict_tensor(aster, aster_dict_lr)
            predict_str_lr = self.get_predict_string(aster, aster_dict_lr, aster_output_lr, aster_info)

            aster_dict_sr = aster[0]["data_in_fn"](images_sr[:, :3, :, :])
            aster_output_sr = self.get_predict_tensor(aster, aster_dict_sr)
            predict_str_sr = self.get_predict_string(aster, aster_dict_sr, aster_output_sr, aster_info)
            print(predict_str_lr, '===>', predict_str_sr)
            save_path = os.path.join(self.config.ARGS.demo_dir, f'sr/{im_name.split(".")[0]}')
            os.makedirs(save_path, exist_ok=True)
            file_name = self.config.ARGS.model + '_' + str(self.args.test_model).lower() + '_' + predict_str_sr[0] + '.png'
            torchvision.utils.save_image(images_sr[:, :3, :, :], f"{save_path}/{file_name}")
            torch.cuda.empty_cache()
        sum_images = len(os.listdir(self.config.ARGS.demo_dir))
        time_end = time.time()
        fps = sum_images / (time_end - time_begin)
        print('fps=', fps)