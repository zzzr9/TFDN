import yaml
import argparse
import os
from easydict import EasyDict
from interfaces.super_resolution import TextSR
from datetime import datetime
from setup import Logger

def to_dict(d):
    if isinstance(d, EasyDict):
        return {k: to_dict(v) for k, v in d.items()}
    elif isinstance(d, dict):
        return {k: to_dict(v) for k, v in d.items()}
    elif isinstance(d, (list, tuple)):
        return [to_dict(v) for v in d]
    else:
        return d


def main(config):
    log_dir = config.RUNNINGTIME.log_file
    experiment_name = config.RUNNINGTIME.experiment_name
    experiment_type = config.RUNNINGTIME.experiment_type
    experiment_time = config.RUNNINGTIME.start_time
    log_path = os.path.join(log_dir, f"{experiment_type}_{experiment_name}_{experiment_time}")
    os.makedirs(log_path, exist_ok=True)
    yaml.dump(to_dict(config), open(f"{log_path}/config.yaml", "w", encoding='utf-8'), sort_keys=True)

    config.RUNNINGTIME.log_path = log_path
    Logger.init(log_path, experiment_name, experiment_type)
    Logger.enable_file()

    Mission = TextSR(config)
    getattr(Mission, experiment_type)()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    # model setting
    parser.add_argument('--model', type=str, default='tfdn')
    parser.add_argument('--STN', action='store_false', default=True, help='')
    parser.add_argument('--srb', type=int, default=5, help='')
    parser.add_argument('--mask', action='store_true', default=False, help='')

    # running setting
    parser.add_argument('--config', type=str, default='cl.yaml')
    parser.add_argument('--test', action='store_true', default=False)
    parser.add_argument('--test_model', type=str, default='CRNN', choices=['ASTER', "CRNN", "MORAN",'ABINet','MATRN','PARSeq'])
    parser.add_argument('--demo_dir', type=str, default='./demo')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='')
    parser.add_argument('--shuffle', action='store_false', default=True, help='')
    parser.add_argument('--vis_dir', type=str, default="", help='')

    # optimizer setting
    parser.add_argument("--finetune", action='store_true', default=False)
    parser.add_argument("--attention", action='store_true', default=False)
    parser.add_argument("--recognition", action='store_true', default=False)
    parser.add_argument("--gradient", action='store_true', default=False, help='')
    parser.add_argument("--edge", action='store_true', default=False, help='')
    parser.add_argument("--ctc", action='store_true', default=False, help='')
    parser.add_argument("--text_focus", action='store_true', default=False)
    parser.add_argument("--vgg", action='store_true', default=False)

    parser.add_argument("--en", type=str, default="tpfn")
    parser.add_argument("--t", type=str, default='train', choices=["train", "test", "pretrain_represent_model", "demo", "test_gen"])
    parser.add_argument("--log_file", type=str, default="logs")

    args = parser.parse_args()
    config_path = os.path.join('config', args.config)
    config = yaml.load(open(config_path, 'rb'), Loader=yaml.Loader)
    config = EasyDict(config)
    config.ARGS = vars(args)
    config.TRAIN.lr = args.learning_rate

    config.RUNNINGTIME = {"start_time": datetime.now().strftime('%Y%m%d%H%M%S'), 
                          "experiment_name": config.ARGS.en,
                          "experiment_type": config.ARGS.t,
                          "log_file": config.ARGS.log_file, }

    main(config)
