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
from test import test, test_prcc, test_dual, test_prcc_dual, get_tsne, show_activation, get_cam, get_dist_hist, get_dist_hist_per_id, vis_attn, countmap_maxpool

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
    parser.add_argument('--evalstep', type=int, default = 1)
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
    parser.add_argument('--actexp', action='store_true', help='random seed')
    parser.add_argument('--dual', action='store_true', help='random seed')
    parser.add_argument('--resume2', type=str)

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
    model, classifier, id_classifier, clothes_classifier = build_model(config, dataset.num_train_pids, dataset.num_train_clothes)
    logger.info(model)
    # Build identity classification loss, pairwise loss, clothes classificaiton loss, and adversarial loss.
    criterions = build_losses(config, dataset.num_train_clothes)
    # Build optimizer
    if config.learnablemargin or config.learnableleastmargin:
        parameters = list(model.parameters()) + list(classifier.parameters()) + list(id_classifier.parameters())+list(criterions['tri'].parameters())
    else:
        parameters = list(model.parameters()) + list(classifier.parameters()) + list(id_classifier.parameters())
    # parameters = list(model.parameters()) + list(classifier.parameters()) + list(id_classifier.parameters())
    # parameters_ca = list(model.ca_block.parameters())
    if config.TRAIN.OPTIMIZER.NAME == 'adam':
        optimizer = optim.Adam(parameters, lr=config.TRAIN.OPTIMIZER.LR, 
                               weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
        optimizer_cc = optim.Adam(clothes_classifier.parameters(), lr=config.TRAIN.OPTIMIZER.LR, 
                                  weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
    elif config.TRAIN.OPTIMIZER.NAME == 'adamw':
        optimizer = optim.AdamW(parameters, lr=config.TRAIN.OPTIMIZER.LR, 
                               weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
        optimizer_cc = optim.AdamW(clothes_classifier.parameters(), lr=config.TRAIN.OPTIMIZER.LR, 
                                  weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
    elif config.TRAIN.OPTIMIZER.NAME == 'sgd':
        optimizer = optim.SGD(parameters, lr=config.TRAIN.OPTIMIZER.LR, momentum=0.9, 
                              weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY, nesterov=True)
        optimizer_cc = optim.SGD(clothes_classifier.parameters(), lr=config.TRAIN.OPTIMIZER.LR, momentum=0.9, 
                              weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY, nesterov=True)
    else:
        raise KeyError("Unknown optimizer: {}".format(config.TRAIN.OPTIMIZER.NAME))
    # Build lr_scheduler
    if config.TRAIN.LR_SCHEDULER.NAME == 'warmup':
        scheduler = WarmupMultiStepLR(optimizer, milestones=config.TRAIN.LR_SCHEDULER.STEPSIZE, 
                                      gamma=config.TRAIN.LR_SCHEDULER.DECAY_RATE, warmup_factor=0.01, warmup_iters=config.TRAIN.LR_SCHEDULER.WARMUP_EPOCH,
                                      warmup_method='linear')
    elif config.TRAIN.LR_SCHEDULER.NAME == 'cosine':
        scheduler = CosineLRScheduler(optimizer, t_initial=config.TRAIN.MAX_EPOCH // 3, t_mul=1., lr_min=0.002 * config.TRAIN.OPTIMIZER.LR,
                                    decay_rate=0.1, warmup_lr_init=0.01 * config.TRAIN.OPTIMIZER.LR, warmup_t=config.TRAIN.LR_SCHEDULER.WARMUP_EPOCH, 
                                    cycle_limit=1, t_in_epochs=True, noise_range_t=None, noise_pct=0.67, noise_std=1., noise_seed=42)
    else:
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=config.TRAIN.LR_SCHEDULER.STEPSIZE, 
                                         gamma=config.TRAIN.LR_SCHEDULER.DECAY_RATE)
    
    if config.dual:
        model_dual, classifier_dual, id_classifier_dual, clothes_classifier_dual = build_model(config, dataset.num_train_pids, dataset.num_train_clothes)
        logger.info(model_dual)
        # Build optimizer
        if config.learnablemargin or config.learnableleastmargin:
            parameters_dual = list(model_dual.parameters()) + list(classifier_dual.parameters()) + list(id_classifier_dual.parameters())+list(criterions['tri'].parameters())
        else:
            parameters_dual = list(model_dual.parameters()) + list(classifier_dual.parameters()) + list(id_classifier_dual.parameters())
        # parameters = list(model.parameters()) + list(classifier.parameters()) + list(id_classifier.parameters())
        # parameters_ca = list(model.ca_block.parameters())
        if config.TRAIN.OPTIMIZER.NAME == 'adam':
            optimizer_dual = optim.Adam(parameters_dual, lr=config.TRAIN.OPTIMIZER.LR, 
                                weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
            optimizer_cc_dual = optim.Adam(clothes_classifier_dual.parameters(), lr=config.TRAIN.OPTIMIZER.LR, 
                                    weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
        elif config.TRAIN.OPTIMIZER.NAME == 'adamw':
            optimizer_dual = optim.AdamW(parameters_dual, lr=config.TRAIN.OPTIMIZER.LR, 
                                weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
            optimizer_cc_dual = optim.AdamW(clothes_classifier_dual.parameters(), lr=config.TRAIN.OPTIMIZER.LR, 
                                    weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
        elif config.TRAIN.OPTIMIZER.NAME == 'sgd':
            optimizer_dual = optim.SGD(parameters_dual, lr=config.TRAIN.OPTIMIZER.LR, momentum=0.9, 
                                weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY, nesterov=True)
            optimizer_cc_dual = optim.SGD(clothes_classifier_dual.parameters(), lr=config.TRAIN.OPTIMIZER.LR, momentum=0.9, 
                                weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY, nesterov=True)
        else:
            raise KeyError("Unknown optimizer: {}".format(config.TRAIN.OPTIMIZER.NAME))
        # Build lr_scheduler
        if config.TRAIN.LR_SCHEDULER.NAME == 'warmup':
            scheduler = WarmupMultiStepLR(optimizer_dual, milestones=config.TRAIN.LR_SCHEDULER.STEPSIZE, 
                                        gamma=config.TRAIN.LR_SCHEDULER.DECAY_RATE, warmup_factor=0.01, warmup_iters=config.TRAIN.LR_SCHEDULER.WARMUP_EPOCH,
                                        warmup_method='linear')
        elif config.TRAIN.LR_SCHEDULER.NAME == 'cosine':
            scheduler = CosineLRScheduler(optimizer_dual, t_initial=config.TRAIN.MAX_EPOCH // 3, t_mul=1., lr_min=0.002 * config.TRAIN.OPTIMIZER.LR,
                                        decay_rate=0.1, warmup_lr_init=0.01 * config.TRAIN.OPTIMIZER.LR, warmup_t=config.TRAIN.LR_SCHEDULER.WARMUP_EPOCH, 
                                        cycle_limit=1, t_in_epochs=True, noise_range_t=None, noise_pct=0.67, noise_std=1., noise_seed=42)
        else:
            scheduler = lr_scheduler.MultiStepLR(optimizer_dual, milestones=config.TRAIN.LR_SCHEDULER.STEPSIZE, 
                                            gamma=config.TRAIN.LR_SCHEDULER.DECAY_RATE)

    start_epoch = config.TRAIN.START_EPOCH
    if config.MODEL.RESUME:
        logger.info("Loading checkpoint from '{}'".format(config.MODEL.RESUME))
        checkpoint = torch.load(config.MODEL.RESUME)
        model.load_state_dict(checkpoint['model_state_dict'])
        if not config.EVAL_MODE:
            classifier.load_state_dict(checkpoint['classifier_state_dict'])
            if 'id_classifier_state_dict' in checkpoint.keys():
                id_classifier.load_state_dict(checkpoint['id_classifier_state_dict'])
            if config.LOSS.CAL == 'calwithmemory':
                criterions['cal'].load_state_dict(checkpoint['clothes_classifier_state_dict'])
            else:
                clothes_classifier.load_state_dict(checkpoint['clothes_classifier_state_dict'])
        # start_epoch = checkpoint['epoch']

        # if 'optimizer_state_dict' in checkpoint.keys():
        #     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        #     optimizer_cc.load_state_dict(checkpoint['optimizer_cc_state_dict'])
        #     scheduler.load_state_dict(checkpoint['scheduler_state_dict'])


    local_rank = dist.get_rank()
    model = model.cuda(local_rank)
    classifier = classifier.cuda(local_rank)
    id_classifier = id_classifier.cuda(local_rank)
    if config.LOSS.CAL == 'calwithmemory':
        criterions['cal'] = criterions['cal'].cuda(local_rank)
    else:
        clothes_classifier = clothes_classifier.cuda(local_rank)
    torch.cuda.set_device(local_rank)

    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True, static_graph=True)
    classifier = nn.parallel.DistributedDataParallel(classifier, device_ids=[local_rank], output_device=local_rank)
    id_classifier = nn.parallel.DistributedDataParallel(id_classifier, device_ids=[local_rank], output_device=local_rank)
    if config.LOSS.CAL != 'calwithmemory':
        clothes_classifier = nn.parallel.DistributedDataParallel(clothes_classifier, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    if config.resume2 and config.dual:
        logger.info("Loading checkpoint from '{}'".format(config.resume2))
        checkpoint = torch.load(config.resume2)
        model_dual.load_state_dict(checkpoint['model_state_dict'])
        if not config.EVAL_MODE:
            classifier_dual.load_state_dict(checkpoint['classifier_state_dict'])
            if 'id_classifier_state_dict' in checkpoint.keys():
                id_classifier_dual.load_state_dict(checkpoint['id_classifier_state_dict'])
            if config.LOSS.CAL == 'calwithmemory':
                criterions['cal'].load_state_dict(checkpoint['clothes_classifier_state_dict'])
            else:
                clothes_classifier_dual.load_state_dict(checkpoint['clothes_classifier_state_dict'])
    
    if config.dual:
        model_dual = model_dual.cuda(local_rank)
        classifier_dual = classifier_dual.cuda(local_rank)
        id_classifier_dual = id_classifier_dual.cuda(local_rank)
        if config.LOSS.CAL == 'calwithmemory':
            criterions['cal'] = criterions['cal'].cuda(local_rank)
        else:
            clothes_classifier_dual = clothes_classifier_dual.cuda(local_rank)
        torch.cuda.set_device(local_rank)

        model_dual = nn.parallel.DistributedDataParallel(model_dual, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True, static_graph=True)
        classifier_dual = nn.parallel.DistributedDataParallel(classifier_dual, device_ids=[local_rank], output_device=local_rank)
        id_classifier_dual = nn.parallel.DistributedDataParallel(id_classifier_dual, device_ids=[local_rank], output_device=local_rank)
        if config.LOSS.CAL != 'calwithmemory':
            clothes_classifier_dual = nn.parallel.DistributedDataParallel(clothes_classifier_dual, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)


    if config.TEST.ACTIVATION:
        model.eval()
        show_activation(config, model, trainloader)
        return
    if config.TEST.COUNTMAP:
        countmap_maxpool(config, model, trainloader)
        return
    
    # if config.getsam:
    #     create_2D_losscape(model, trainloader, output_path= config.OUTPUT )
    #     create_3D_losscape(model, trainloader, output_vtp=True, output_path= config.OUTPUT )

    if config.TEST.TSNE:
        model.eval()
        # get_cam(config, model, trainloader, 'train')
        # get_cam(config, model, queryloader_diff, 'q_diff')
        # get_cam(config, model, queryloader_same, 'q_same')
        # return
        # vis_attn(config, model, trainloader)
        if config.DATA.DATASET == 'prcc':
            # get_tsne(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier)
            get_cam(config, model, trainloader, 'train')
            get_cam(config, model, queryloader_diff, 'q_diff')
            get_cam(config, model, galleryloader, 'gallery')
            # get_dist_hist(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier,type =  'last')
            # get_dist_hist_per_id(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier,type =  'last')
            # get_dist_hist(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier,type =  'best2')
            # get_dist_hist_per_id(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier,type =  'best2')
        else:
            # get_tsne(config, model, trainloader, queryloader, galleryloader, dataset, clothes_classifier)
            get_cam(config, model, trainloader, 'train')
            get_cam(config, model, queryloader, 'query')
            get_cam(config, model, galleryloader, 'gallery')
            # get_dist_hist(config, model, trainloader, queryloader, galleryloader, dataset, clothes_classifier,type =  'last2')
            # get_dist_hist_per_id(config, model, trainloader, queryloader, galleryloader, dataset, clothes_classifier,type =  'last')
            # get_dist_hist(config, model, trainloader, queryloader, galleryloader, dataset, clothes_classifier,type =  'best')
            # get_dist_hist_per_id(config, model, trainloader, queryloader, galleryloader, dataset, clothes_classifier,type =  'best')

        return 
    if config.EVAL_MODE:
        logger.info("Evaluate only")
        model.eval()
        # save_heatmap_on_image(config, model, dataset)
        if config.reverse_eval:
            if config.DATA.DATASET == 'prcc':
                test_prcc(config, -1, model, queryloader_same, queryloader_diff, galleryloader, dataset, clothes_classifier)
            else:
                test(config, -1, model, galleryloader, queryloader, dataset)
            return
        else:
            if config.dual:
                if config.DATA.DATASET == 'prcc':
                    test_prcc_dual(config, -1, model, model_dual, queryloader_same, queryloader_diff, galleryloader, dataset, clothes_classifier)
                else:
                    test_dual(config, -1, model, model_dual, queryloader, galleryloader, dataset)
                    # test_dual(config, -1, model, model_dual, trainloader, trainloader, dataset)
            else:
                if config.DATA.DATASET == 'prcc':
                    test_prcc(config, -1, model, queryloader_same, queryloader_diff, galleryloader, dataset, clothes_classifier)
                else:
                    test(config, -1, model, queryloader, galleryloader, dataset)
                    # test(config, -1, model, trainloader, trainloader, dataset)
            return

    start_time = time.time()
    train_time = 0
    best_rank1 = -np.inf
    best_rank1_mAP = -np.inf
    best_mAP = -np.inf
    best_mAP_rank1 = -np.inf
    best_epoch = 0
    best_epoch_mAP = 0
    logger.info("==> Start training")
    # import matplotlib.pyplot as plt
    # f_features = []
    # f_pids = []
    # with torch.no_grad():
    #     for batch_idx, (imgs, pids, camids, clothes_ids, masks) in enumerate(trainloader):
    #         features = model(imgs, masks, train=True)
    #         f_features.append(features)
    #         f_pids.append(pids)

    # f_f = torch.cat(f_features, dim=0)
    # f_p = torch.cat(f_pids, dim=0)

    # means = torch.zeros((f_p.max()+1, 4096))
    # stds = torch.zeros((f_p.max()+1))
    # for i in f_p.unique():
    #     means[i] = f_f[f_p==i].mean(dim=0)
    #     stds[i] = f_f[f_p==i].std()
    # dist_matrix = torch.cdist(means, means, p=2) 
    # dists = dist_matrix[torch.triu_indices(len(means), len(means), offset=1).unbind()]

    # plt.figure(figsize=(8, 6))
    # plt.hist(dists.cpu().numpy(), bins=20, density=True, alpha=0.7, color='b')
    # plt.xlabel("Euclidean Distance")
    # plt.ylabel("Density")
    # plt.title("Distribution of Pairwise Euclidean Distances")
    # plt.grid(True)
    # plt.savefig("prcc_distance.png")

    # plt.figure(figsize=(8, 6))
    # plt.bar(f_p.unique().cpu().numpy(),stds.cpu().numpy(),  color='b', alpha=1)
    # plt.xlabel("class")
    # plt.ylabel("std")
    # plt.title("std of each class")
    # plt.grid(True)
    # plt.savefig("prcc_std.png")
    import random
    import matplotlib.pyplot as plt
    # random.seed(config.SEED)
    # os.environ['PYTHONHASHSEED'] = ("%s" % config.SEED)
    # np.random.seed(config.SEED)
    # torch.manual_seed(config.SEED)
    # torch.cuda.manual_seed(config.SEED)
    # torch.cuda.manual_seed_all(config.SEED)
    # torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministic = True
    n_list = [0]
    n1_list = [0]
    n2_list = [0]
    for epoch in range(start_epoch, config.TRAIN.MAX_EPOCH):
        train_sampler.set_epoch(epoch)
        start_train_time = time.time()
        if config.LOSS.CAL == 'calwithmemory':
            pass
        elif config.MODEL.DECOUPLE:
            if config.MODEL.RELIABILITY:
                train_cal_ca_var(config, epoch, model, classifier, id_classifier, clothes_classifier, criterions, optimizer, optimizer_cc, scheduler, trainloader, pid2clothes)
            else:
                train_cal_ca(config, epoch, model, classifier, id_classifier, clothes_classifier, criterions, optimizer, optimizer_cc, scheduler, trainloader, pid2clothes)
        elif config.batchglobal:
            train_cal_batchselect(config, epoch, model, classifier, clothes_classifier, criterions, optimizer, optimizer_cc, scheduler, trainloader, pid2clothes)
        elif config.batchgradient:
            train_cal_gradientsampling(config, epoch, model, classifier, clothes_classifier, criterions, optimizer, optimizer_cc, scheduler, trainloader, pid2clothes)
        else:
            # if epoch>14:

            
            if config.get_nums:
                ns, n1s, n2s = train_cal(config, epoch, model, classifier, clothes_classifier, criterions, optimizer, optimizer_cc, scheduler, trainloader, pid2clothes)
                n_list.append(ns.item())
                n1_list.append(n1s.item())
                n2_list.append(n2s.item())
                plt.plot(n_list)
                plt.title("DOT percent")
                plt.xlabel("epoch")
                plt.ylabel("prob")
                plt.ylim(0, 1)
                plt.grid(True)
                plt.savefig(os.path.join(config.OUTPUT, 'DOT_per.png'))
                plt.close()

                plt.plot(n1_list)
                plt.title("MDE_p percent")
                plt.xlabel("epoch")
                plt.ylabel("prob")
                plt.ylim(0, 1)
                plt.grid(True)
                plt.savefig(os.path.join(config.OUTPUT, 'MDEp_per.png'))
                plt.close()

                plt.plot(n2_list)
                plt.title("MDE_n percent")
                plt.xlabel("epoch")
                plt.ylabel("prob")
                plt.ylim(0, 1)
                plt.grid(True)
                plt.savefig(os.path.join(config.OUTPUT, 'MDEn_per.png'))
                plt.close()
            else: 
                train_cal(config, epoch, model, classifier, clothes_classifier, criterions, optimizer, optimizer_cc, scheduler, trainloader, pid2clothes)
        train_time += round(time.time() - start_train_time)       

        if ((epoch+1) > config.TEST.START_EVAL and config.TEST.EVAL_STEP > 0 and \
            (epoch+1) % config.TEST.EVAL_STEP == 0 or (epoch+1) == config.TRAIN.MAX_EPOCH):
            logger.info("==> Test")
            torch.cuda.empty_cache()
            if config.DATA.DATASET == 'prcc':
                rank1, mAP = test_prcc(config, epoch, model, queryloader_same, queryloader_diff, galleryloader, dataset, clothes_classifier)
            else:
                rank1, mAP = test(config, epoch, model, queryloader, galleryloader, dataset)
            torch.cuda.empty_cache()
            is_best = rank1 > best_rank1
            is_best_mAP = mAP > best_mAP
            if is_best:
                best_rank1 = rank1
                best_rank1_mAP = mAP
                best_epoch = epoch + 1
            if is_best_mAP:
                best_mAP_rank1 = rank1
                best_mAP = mAP
                best_epoch_mAP = epoch + 1

            model_state_dict = model.module.state_dict()
            classifier_state_dict = classifier.module.state_dict()
            id_classifier_state_dict = id_classifier.module.state_dict()
            if config.LOSS.CAL == 'calwithmemory':
                clothes_classifier_state_dict = criterion_adv.state_dict()
            else:
                clothes_classifier_state_dict = clothes_classifier.module.state_dict()
            if local_rank == 0 and is_best:
                save_checkpoint({
                    'model_state_dict': model_state_dict,
                    'classifier_state_dict': classifier_state_dict,
                    'id_classifier_state_dict': id_classifier_state_dict,
                    'clothes_classifier_state_dict': clothes_classifier_state_dict,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'optimizer_cc_state_dict': optimizer_cc.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'rank1': rank1,
                    'epoch': epoch,
                }, is_best = is_best, fpath =  osp.join(config.OUTPUT, 'checkpoint_ep' + str(epoch+1) + '.pth.tar'))
            if local_rank == 0 and is_best_mAP:
                save_checkpoint({
                    'model_state_dict': model_state_dict,
                    'classifier_state_dict': classifier_state_dict,
                    'id_classifier_state_dict': id_classifier_state_dict,
                    'clothes_classifier_state_dict': clothes_classifier_state_dict,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'optimizer_cc_state_dict': optimizer_cc.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'rank1': rank1,
                    'epoch': epoch,
                }, is_best_map = is_best_mAP, fpath = osp.join(config.OUTPUT, 'checkpoint_mAP_ep' + str(epoch+1) + '.pth.tar'))
        scheduler.step()
        if config.TEST.EVAL_STEP > 80:
            model_state_dict = model.module.state_dict()
            classifier_state_dict = classifier.module.state_dict()
            id_classifier_state_dict = id_classifier.module.state_dict()
            clothes_classifier_state_dict = clothes_classifier.module.state_dict()
            save_checkpoint({
                'model_state_dict': model_state_dict,
                'classifier_state_dict': classifier_state_dict,
                'id_classifier_state_dict': id_classifier_state_dict,
                'clothes_classifier_state_dict': clothes_classifier_state_dict,
                'optimizer_state_dict': optimizer.state_dict(),
                'optimizer_cc_state_dict': optimizer_cc.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                # 'rank1': rank1,
                'epoch': epoch,
            }, is_best_map = False, fpath = osp.join(config.OUTPUT, 'checkpoint_ep' + str(epoch+1) + '.pth.tar'))
    save_checkpoint({
        'model_state_dict': model_state_dict,
        'classifier_state_dict': classifier_state_dict,
        'id_classifier_state_dict': id_classifier_state_dict,
        'clothes_classifier_state_dict': clothes_classifier_state_dict,
        'optimizer_state_dict': optimizer.state_dict(),
        'optimizer_cc_state_dict': optimizer_cc.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'rank1': rank1,
        'epoch': epoch,
    }, is_best = False, fpath =  osp.join(config.OUTPUT, 'checkpoint_last' + str(epoch+1) + '.pth.tar'))
    
    logger.info(config.OUTPUT)
    logger.info("==> Best Rank-1 {:.1%}, achieved at epoch {}".format(best_rank1, best_epoch))
    logger.info("==> Best mAP {:.1%}, achieved at epoch {}".format(best_rank1_mAP, best_epoch))
    # logger.info(config.OUTPUT)
    logger.info("==> Best Rank-1 {:.1%}, achieved at epoch {}".format(best_mAP_rank1, best_epoch_mAP))
    logger.info("==> Best mAP {:.1%}, achieved at epoch {}".format(best_mAP, best_epoch_mAP))
    log_experiment_result(config.OUTPUT, {'mAP':best_rank1_mAP, 'Top1':best_rank1})
    
    model.eval()
    # show_activation(config, model, trainloader)
    # if config.DATA.DATASET == 'prcc':
    #     get_dist_hist(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier, type = 'last')
    #     get_dist_hist_per_id(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier, type = 'last')
    # else:
    #     get_dist_hist(config, model, trainloader, queryloader, galleryloader, dataset, clothes_classifier, type = 'last')
    #     get_dist_hist_per_id(config, model, trainloader, queryloader, galleryloader, dataset, clothes_classifier, type = 'last')
    
    best_model, _, _, _ = build_model(config, dataset.num_train_pids, dataset.num_train_clothes)
    checkpoint = torch.load(osp.join(config.OUTPUT, 'best_model.pth.tar'))
    best_model.load_state_dict(checkpoint['model_state_dict'])
    best_model = best_model.cuda(local_rank)
    # classifier.module.load_state_dict(checkpoint['classifier_state_dict'])
    # if 'id_classifier_state_dict' in checkpoint.keys():
    #     id_classifier.module.load_state_dict(checkpoint['id_classifier_state_dict'])
    best_model = nn.parallel.DistributedDataParallel(best_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True, static_graph=True)

    best_model.eval()
    set_seed(config.SEED )
    if config.DATA.DATASET == 'prcc':
        get_tsne(config, best_model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier)
        get_dist_hist(config, best_model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier,type =  'best')
        get_dist_hist_per_id(config, best_model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier,type =  'best')
    else:
        get_tsne(config, best_model, trainloader, queryloader, galleryloader, dataset, clothes_classifier)
        get_dist_hist(config, best_model, trainloader, queryloader, galleryloader, dataset, clothes_classifier,type =  'best')
        get_dist_hist_per_id(config, best_model, trainloader, queryloader, galleryloader, dataset, clothes_classifier, type = 'best')
    
    # get_tsne(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier)
    # # get_cam(config, model, trainloader, 'train')
    # get_dist_hist(config, model, trainloader, queryloader_diff, galleryloader, dataset, clothes_classifier)

    elapsed = round(time.time() - start_time)
    elapsed = str(datetime.timedelta(seconds=elapsed))
    train_time = str(datetime.timedelta(seconds=train_time))
    logger.info("Finished. Total elapsed time (h:m:s): {}. Training time (h:m:s): {}.".format(elapsed, train_time))
    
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