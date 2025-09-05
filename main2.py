import os
import sys
import time
import datetime
import argparse
import logging
import os.path as osp
import numpy as np
from datetime import timedelta
import os
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
import torch
torch.autograd.set_detect_anomaly(True)
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch import distributed as dist

from configs.default_img import get_img_config
from configs.default_vid import get_vid_config
from data import build_dataloader
from models import build_model
from losses import build_losses
from tools.utils import save_checkpoint, set_seed, get_logger, log_experiment_result
from tools.scheduler import WarmupMultiStepLR, CosineLRScheduler
from tools.generate_heatmap import save_heatmap_on_image
from train import train_cal, train_cal_batchselect, train_cal_gradientsampling
from test import test, test_prcc, get_tsne, show_activation, get_cam, get_dist_hist, get_dist_hist_per_id, vis_attn, countmap_maxpool

# from losscape.train import train
# from losscape.create_landscape import create_2D_losscape, create_3D_losscape


VID_DATASET = ['ccvid']


def parse_option():
    parser = argparse.ArgumentParser(description='Train clothes-changing re-id model with clothes-based adversarial loss')
    parser.add_argument('--cfg', type=str, required=True, metavar="FILE", help='path to config file')
    # Datasets
    parser.add_argument('--root', type=str, help="your root path to data directory")
    parser.add_argument('--dataset', type=str, default='ltcc', help="ltcc, prcc, vcclothes, ccvid, last, deepchange")
    # Training
    parser.add_argument('--height', type=int)
    parser.add_argument('--width', type=int)
    parser.add_argument('--batch', type=int, default= 32)
    parser.add_argument('--pooling', type=str)
    parser.add_argument('--patch_shuffle', action='store_true')
    parser.add_argument('--use_old', action='store_true')
    parser.add_argument('--decouple', action='store_true')
    parser.add_argument('--id_weight', type=float)
    parser.add_argument('--clo_weight', type=float)
    parser.add_argument('--selfattn', type=int)
    parser.add_argument('--startcc', type=int)
    # Miscs
    parser.add_argument('--output', type=str, help="your output path to save model and logs")
    parser.add_argument('--resume', type=str, metavar='PATH')
    parser.add_argument('--bnneck', action='store_true', help="automatic mixed precision")
    parser.add_argument('--amp', action='store_true', help="automatic mixed precision")
    parser.add_argument('--eval', action='store_true', help="evaluation only")
    parser.add_argument('--getsam', action='store_true', help="evaluation only")
    parser.add_argument('--image_cross', type=str, metavar='layer2')
    parser.add_argument('--icm', type=str, metavar='cyy')
    parser.add_argument('--feature_aug_ids', action='store_true', help="cross loss")
    parser.add_argument('--feature_aug_clothes', action='store_true', help="cross loss")
    parser.add_argument('--feature_aug_temp', type = float, default= 1.0)
    parser.add_argument('--nofatrip', action = 'store_true')
    parser.add_argument('--cross', action='store_true', help="cross loss")
    parser.add_argument('--crossattn', action='store_true', help="cross attention")
    parser.add_argument('--uselc', action='store_true', help="use lc")
    parser.add_argument('--bef_sm', action='store_true', help="use lc")
    parser.add_argument('--nokc', action='store_true', help="use lc")
    parser.add_argument('--cross_trip', action='store_true', help="use cross triplet loss")
    parser.add_argument('--diffproj', action='store_true', help="use lc")
    parser.add_argument('--noaug', action='store_true', help="use lc")
    parser.add_argument('--nocrop', action='store_true', help="use lc")
    parser.add_argument('--normfc', action='store_true', help="use lc")
    parser.add_argument('--noeraze', action='store_true', help="use lc")
    parser.add_argument('--nocrosslid', action='store_true', help="use lc")
    parser.add_argument('--actmap', action='store_true', help="use lc")
    parser.add_argument('--residual', action='store_true', help="use lc")
    parser.add_argument('--tsne', action='store_true', help="use lc")
    parser.add_argument('--fixap', action='store_true', help="use lc")
    parser.add_argument('--fixan', action='store_true', help="use lc")
    parser.add_argument('--pnselfattn', action='store_true', help="use lc")
    parser.add_argument('--noweight_normalize', type = str, help="use lc")
    parser.add_argument('--noattnfc', action='store_true', help="use lc")
    parser.add_argument('--actriplet', action='store_true', help="use lc")
    parser.add_argument('--befpool', action='store_true', help="use lc")
    parser.add_argument('--reverse_eval', action='store_true', help="use lc")
    parser.add_argument('--countmap', action='store_true', help="use lc")
    parser.add_argument('--concat', action='store_true', help="use lc")
    parser.add_argument('--learnablemargin', action='store_true', help="use lc")
    parser.add_argument('--learnableleastmargin', action='store_true', help="use lc")
    parser.add_argument('--tag', type=str, help='tag for log file')
    parser.add_argument('--testmode', type=str, help='tag for log file')
    parser.add_argument('--lossmode', type=str, help='tag for log file')
    parser.add_argument('--tripmode', type=str, help='tag for log file')
    parser.add_argument('--leastmargin', type=float, help='tag for log file')
    parser.add_argument('--leastmarginap', type=float, help='tag for log file')
    parser.add_argument('--leastmarginan', type=float, help='tag for log file')
    parser.add_argument('--maxmargin', type=float, help='tag for log file')
    parser.add_argument('--innermargin', type=float, help='tag for log file')
    parser.add_argument('--pairlossweight', type=float, default= 1.0)
    parser.add_argument('--nearnum', type=int, help='tag for log file')
    parser.add_argument('--starteval', type=int, default = 0)
    parser.add_argument('--evalstep', type=int, default = 5)
    parser.add_argument('--maxepoch', type=int, default = 80)
    parser.add_argument('--gpu', default='0', type=str, help='gpu device ids for CUDA_VISIBLE_DEVICES')
    parser.add_argument('--seed', default=1, type=int, help='random seed')
    parser.add_argument('--start_epoch_ic', default=0, type=int, help='random seed')
    parser.add_argument('--topk', type=int, help='random seed')
    parser.add_argument('--top', action='store_true', help='random seed')
    parser.add_argument('--cosface', action='store_true', help='random seed')
    parser.add_argument('--notrainbn', type=int, default = 0, help='random seed')
    parser.add_argument('--onetest', action='store_true', help='random seed')
    parser.add_argument('--batchglobal', action='store_true', help='random seed')
    parser.add_argument('--batchgradient', action='store_true', help='random seed')
    parser.add_argument('--get_nums', action='store_true', help='random seed')

    args, unparsed = parser.parse_known_args()
    if args.dataset in VID_DATASET:
        config = get_vid_config(args)
    else:
        config = get_img_config(args)

    return config


def main(config):
    # Build dataloader
    if config.DATA.DATASET == 'prcc':
        trainloader, queryloader_same, queryloader_diff, galleryloader, dataset, train_sampler = build_dataloader(config)
    else:
        trainloader, queryloader, galleryloader, dataset, train_sampler = build_dataloader(config)
    # Define a matrix pid2clothes with shape (num_pids, num_clothes). 
    # pid2clothes[i, j] = 1 when j-th clothes belongs to i-th identity. Otherwise, pid2clothes[i, j] = 0.
    pid2clothes = torch.from_numpy(dataset.pid2cloth)

    # Build model

    start_epoch = config.TRAIN.START_EPOCH
    # paths = [osp.join(config.MODEL.RESUME, 'checkpoint_ep{}'.format(i)) for i in range(80)]
    best_mAP = 0.
    best_mAP_top1 = 0.
    best_mAP_epoch = 0.
    best_top1 = 0.
    best_top1_map = 0.
    best_top1_epoch = 0.
    # for path in paths:
    for i in range(0, config.TRAIN.MAX_EPOCH, 2):
        path = osp.join(config.MODEL.RESUME, 'checkpoint_ep{}.pth.tar'.format(i+1))
        model, classifier, id_classifier, clothes_classifier = build_model(config, dataset.num_train_pids, dataset.num_train_clothes)
        # logger.info(model)
        logger.info("Loading checkpoint from '{}'".format(path))
        checkpoint = torch.load(path)
        model.load_state_dict(checkpoint['model_state_dict'])
        if not config.EVAL_MODE:
            classifier.load_state_dict(checkpoint['classifier_state_dict'])
            if 'id_classifier_state_dict' in checkpoint.keys():
                id_classifier.load_state_dict(checkpoint['id_classifier_state_dict'])
            clothes_classifier.load_state_dict(checkpoint['clothes_classifier_state_dict'])

        local_rank = dist.get_rank()
        model = model.cuda(local_rank)
        classifier = classifier.cuda(local_rank)
        id_classifier = id_classifier.cuda(local_rank)
        clothes_classifier = clothes_classifier.cuda(local_rank)
        torch.cuda.set_device(local_rank)

        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True, static_graph=True)
        classifier = nn.parallel.DistributedDataParallel(classifier, device_ids=[local_rank], output_device=local_rank)
        id_classifier = nn.parallel.DistributedDataParallel(id_classifier, device_ids=[local_rank], output_device=local_rank)
        if config.LOSS.CAL != 'calwithmemory':
            clothes_classifier = nn.parallel.DistributedDataParallel(clothes_classifier, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)


        # if config.DATA.DATASET == 'prcc':
        #     top1, mAP = test_prcc(config, -1, model, queryloader_same, queryloader_diff, galleryloader, dataset, clothes_classifier)
        # else:
        #     top1, mAP = test(config, -1, model, queryloader, galleryloader, dataset)
        #     # top1, mAP = test(config, -1, model, trainloader, trainloader, dataset)
        if config.DATA.DATASET == 'prcc':
            get_tsne(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier, savename = '_{}'.format(i))
        else:
            get_tsne(config, model, trainloader, queryloader, galleryloader, dataset, clothes_classifier, savename = '_{}'.format(i))

    #     if mAP>best_mAP:
    #         best_mAP = mAP
    #         best_mAP_top1 = top1
    #         best_mAP_epoch = i
    #     if top1>best_top1:
    #         best_top1 = top1
    #         best_top1_map = mAP
    #         best_top1_epoch = i

    # logger.info("==> Best Rank-1 {:.1%}, achieved at epoch {}".format(best_top1, best_top1_epoch))
    # logger.info("==> Best mAP {:.1%}, achieved at epoch {}".format(best_top1_map, best_top1_epoch))
    # # logger.info(config.OUTPUT)
    # logger.info("==> Best Rank-1 {:.1%}, achieved at epoch {}".format(best_mAP_top1, best_mAP_epoch))
    # logger.info("==> Best mAP {:.1%}, achieved at epoch {}".format(best_mAP, best_mAP_epoch))

# print('best_mAP_epoch: {}, top_1 : {}, mAP : {}'.format(i, best_top1, mAP))
    
    # model.eval()
    # get_tsne(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier)

if __name__ == '__main__':
    config = parse_option()
    # Set GPU
    # torch.cuda.device_count()
    os.environ['CUDA_VISIBLE_DEVICES'] = config.GPU
    # Init dist
    dist_rank = list(map(int, config.GPU.split(',')))
    dist_world_size = len(dist_rank)
    # dist.init_process_group(backend="nccl", init_method='env://', rank=0, world_size=1, timeout=datetime.timedelta(259200))
    dist.init_process_group(backend="nccl", init_method='env://')
    local_rank = dist.get_rank()
    # Set random seed
    set_seed(config.SEED )
    print(local_rank)
    # get logger
    if not config.EVAL_MODE:
        output_file = osp.join(config.OUTPUT, 'log_train_.log')
    else:
        output_file = osp.join(config.OUTPUT, 'log_test.log')
    logger = get_logger(output_file, local_rank, 'reid')
    logger.info("Config:\n-----------------------------------------")
    logger.info(config)
    logger.info("-----------------------------------------")

    main(config)