import time
import datetime
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
from tools.utils import AverageMeter
import copy
import os
import os.path as osp
from tools.tsne_visualize import tsne
import data.transforms_with_mask as TwM
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import heapq
def read_image(img_path):
    """Keep reading image until succeed.
    This can avoid IOError incurred by heavy IO process."""
    got_img = False
    if not osp.exists(img_path):
        raise IOError("{} does not exist".format(img_path))
    while not got_img:
        try:
            img = Image.open(img_path).convert('RGB')
            got_img = True
        except IOError:
            print("IOError incurred when reading '{}'. Will redo. Don't worry. Just chill.".format(img_path))
            pass
    return img

def get_imgs(paths, config):
    def process_data(img, mask):
        return transform_train(img, mask)[0]
    
    transform_train = TwM.Compose([
            TwM.Resize((config.DATA.HEIGHT, config.DATA.WIDTH)),
            TwM.RandomCroping(p=config.AUG.RC_PROB),
            TwM.RandomHorizontalFlip(p=config.AUG.RF_PROB),
            TwM.ToTensor(),
            TwM.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            TwM.RandomClothesErasing(p=0),
            TwM.RandomClothesErasingBoth(p=0),
            TwM.RandomClothesErasingEither(p=0),
            TwM.RandomErasing(p=config.AUG.RE_PROB)
        ])
    
    img_list = []
    mask_list = []
    # imgs = torch.tensor([]).cuda()
    for path in paths:
        img = read_image(path)
        mask = np.zeros([384, 192])
        mask = torch.from_numpy(mask) 
        # img, mask = transform_train(img, mask)
        img_list.append(img)
        mask_list.append(mask)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(process_data, img_list, mask_list))
    imgs = torch.stack(results, dim = 0).cuda()
    return imgs

def find_first_indices(big_tensor, small_tensor):
    """
    big_tensor에서 small_tensor의 각 값이 처음 등장하는 인덱스를 반환하는 함수
    """
    indices = []
    for val in small_tensor:
        idx = torch.where(big_tensor == val)[0]  # 같은 숫자의 모든 위치 찾기
        if len(idx) > 0:  # 값이 존재하면 첫 번째 인덱스 추가
            indices.append(idx[0].item())
    
    return torch.tensor(indices)

def train_cal(config, epoch, model, classifier, clothes_classifier, criterions, optimizer, optimizer_cc, scheduler, trainloader, pid2clothes):
    logger = logging.getLogger('reid.train')
    batch_cla_loss = AverageMeter()
    batch_pair_loss = AverageMeter()
    batch_actrip_loss = AverageMeter()
    batch_fatrip_loss = AverageMeter()
    batch_clo_loss = AverageMeter()
    batch_total_loss = AverageMeter()
    batch_adv_loss = AverageMeter()
    batch_mixup_loss = AverageMeter()
    corrects = AverageMeter()
    clothes_corrects = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    ns = AverageMeter()
    n1s = AverageMeter()
    n2s = AverageMeter()

    if config.image_cross != "":
        batch_icross_class_loss = AverageMeter()
        batch_icross_loss = AverageMeter()
        corrects_c = AverageMeter()
    model.train()
    classifier.train()
    clothes_classifier.train()
    pid2clothes = pid2clothes.cuda()
    # scaler = torch.cuda.amp.GradScaler(init_scale=1024)
    end = time.time()   
    #find hardest sample
    
    for batch_idx, (imgs, pids, camids, clothes_ids, masks) in enumerate(trainloader):
        # for n, img in enumerate(imgs):
        #     img_tensor = (img * 255).clamp(0, 255).byte()
        #     img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
        #     img_pil = Image.fromarray(img_np)
        #     img_pil.save("./test/output4_{}_{}.jpg".format(batch_idx, masks[n]))
        # print(masks)
        # Get all positive clothes classes (belonging to the same identity) for each sample
        pos_mask = pid2clothes[pids]
        # imgs, pids, clothes_ids, pos_mask, masks = imgs.cuda(), pids.cuda(), clothes_ids.cuda(), pos_mask.float().cuda(), masks.cuda()

        # with torch.cuda.amp.autocast(enabled=True):
        # idx_shuff = list(range(pids.shape[0]))
        # random.shuffle(idx_shuff)
  
        # Measure data loading time
        data_time.update(time.time() - end)
        # model.eval()
        # Forward
        if config.image_cross != "":
            features, features_cross, loss_crossimg = model(imgs, masks, train= True)
        else:
            if config.bnneck:
                features, bef_features = model(imgs, masks, train=True)
            else:
                features = model(imgs, masks, train=True)

        if config.feature_aug_clothes:

            # new_pid_list = []
            # new_sample_list = []
            # unique_ids = pids.unique()
            # for pid in unique_ids:
            #     pid_index = pids == pid
            #     batch_pid_avg = features[pid_index].mean(dim=0)
            #     batch_pid_std = features[pid_index].std(dim=0)

            #     new_sample = torch.randn((pid_index.sum()).item(), features.size(1)).cuda()
            #     new_sample = batch_pid_avg + (batch_pid_std / 2) * new_sample
                
            #     new_sample_list.append(new_sample)
            #     new_pid_list.extend([pid.item()] * (pid_index.sum()).item())

            # new_samples = torch.cat(new_sample_list, dim=0)
            # new_pid_list = torch.tensor(new_pid_list).cuda()

            # new_batch_features = torch.cat((features, new_samples), dim=0)
            # new_batch_pids = torch.cat((pids, new_pid_list), dim=0)
            new_features = generate_feature(features.detach(), pids, classifier, criterions, config)
            new_batch_features = torch.cat((features, new_features), dim=0)
            new_batch_pids = torch.cat((pids, pids), dim=0)

        if config.feature_aug_ids:
            new_pid_list = []
            new_sample_list = []
            unique_ids = pids.unique()
            for pid in unique_ids:
                pid_index = pids == pid
                batch_pid_avg = features[pid_index].mean(dim=0)
                distance_from_avg = features[pid_index] - batch_pid_avg

                new_sample = features[pid_index] + F.normalize(distance_from_avg, p=2, dim=1) * config.feature_aug_temp / torch.norm(distance_from_avg, dim = 1).unsqueeze(1)
                
                new_sample_list.append(new_sample)
                new_pid_list.extend([pid.item()] * len(distance_from_avg))

            new_samples = torch.cat(new_sample_list, dim=0)
            new_pid_list = torch.tensor(new_pid_list).cuda()

            new_batch_features = torch.cat((features, new_samples), dim=0)
            new_batch_pids = torch.cat((pids, new_pid_list), dim=0)

        if config.LOSS.USE_LC:
            pred_clothes = clothes_classifier(features.detach())
            _, clothes_preds = torch.max(pred_clothes.data, 1)
            clothes_corrects.update(torch.sum(clothes_preds == clothes_ids.data).float()/clothes_ids.size(0), clothes_ids.size(0))

        # Update the clothes discriminator
            clothes_loss = criterions['clo'](pred_clothes, clothes_ids)
        
            if epoch >= config.TRAIN.START_EPOCH_CC:
                optimizer_cc.zero_grad()
                clothes_loss.backward()
                optimizer_cc.step()
            # Update the backbone
            new_pred_clothes = clothes_classifier(features)
            _, clothes_preds = torch.max(new_pred_clothes.data, 1)
            
        else:
            clothes_loss =  torch.tensor(0)
        # features = model(imgs, masks, train=True, idx_shuff=idx_shuff)
        # attn_clothes = F.softmax(pred_clothes, dim=-1)

        
        # Compute loss
        if config.feature_aug_clothes or config.feature_aug_ids:
            outputs = classifier(new_batch_features)
            _, preds = torch.max(outputs.data, 1)
            cla_loss = criterions['cla'](outputs, new_batch_pids)
            loss = cla_loss
            corrects.update(torch.sum(preds[:32] == pids.data).float()/pids.size(0), pids.size(0))

            if config.fatrip:
                sample_trip_loss = criterions['fatri'](new_batch_features, new_batch_pids)
                loss = loss + sample_trip_loss
                batch_fatrip_loss.update(sample_trip_loss.item(), new_batch_pids.size(0))
        else:
            outputs = classifier(features)
            _, preds = torch.max(outputs.data, 1)
            cla_loss = criterions['cla'](outputs, pids)
            loss = cla_loss
            corrects.update(torch.sum(preds == pids.data).float()/pids.size(0), pids.size(0))
            
        # pair_loss += criterions['tri'](features, pids, camids, pos_mask)

        # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss + config.LOSS.MIXUP_LOSS_WEIGHT * mixup_loss + \
        #     config.LOSS.CLO_LOSS_WEIGHT * clothes_loss
        # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss + wrong_clothes_loss + config.LOSS.CLO_LOSS_WEIGHT * clothes_loss
        # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss
        # loss = loss +  config.LOSS.MIXUP_LOSS_WEIGHT * mixup_loss
        if config.actriplet:
            if config.get_nums:
                actrip_loss, (n, n1, n2) = criterions['actri'](features, pids, clothes_ids, pos_mask)
                ns.update(n/pids.size(0), pids.size(0))
                n1s.update(n1/pids.size(0), pids.size(0))
                n2s.update(n2/pids.size(0), pids.size(0))
            else:
                if config.bnneck:
                    actrip_loss = criterions['actri'](bef_features, pids, clothes_ids, pos_mask)
                else:
                    actrip_loss = criterions['actri'](features, pids, clothes_ids, pos_mask)
            loss = loss + actrip_loss['loss']
            batch_pair_loss.update(actrip_loss['trip'].item(), pids.size(0))
            batch_actrip_loss.update(actrip_loss['actrip'].item(), pids.size(0))
        else: 
            if config.bnneck:
                pair_loss = criterions['tri'](bef_features, pids, clothes_ids, pos_mask)
            else:
                pair_loss = criterions['tri'](features, pids, clothes_ids, pos_mask)
            loss = loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss
            batch_pair_loss.update(pair_loss.item(), pids.size(0))
        if config.image_cross != "" and config.start_epoch_ic <= epoch:
            
            if config.noclid:
                loss = loss + loss_crossimg
                batch_icross_loss.update(loss_crossimg.item(), pids.size(0))
            else:
                outputs_cross = classifier(features_cross)
                _, preds_cross = torch.max(outputs_cross, 1)
                cla_loss_cross = criterions['cla'](outputs_cross, pids)
                
                if config.nokc:
                    lam_kc = 0.0
                else: 
                    lam_kc = 1.0
                loss = loss + cla_loss_cross + lam_kc * loss_crossimg
                batch_icross_class_loss.update(cla_loss_cross.item(), pids.size(0))
                batch_icross_loss.update(loss_crossimg.item(), pids.size(0))
                corrects_c.update(torch.sum(preds_cross == pids.data).float()/pids.size(0), pids.size(0))

            if config.cross_trip:
                trip_loss_cross = criterions['tri'](features_cross, pids)
                loss = loss + trip_loss_cross

        if epoch >= config.TRAIN.START_EPOCH_ADV and config.LOSS.USE_LC:
            adv_loss = criterions['cal'](new_pred_clothes, clothes_ids, pos_mask)
            loss = loss + adv_loss

            batch_adv_loss.update(adv_loss.item(), clothes_ids.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # statistics
        batch_cla_loss.update(cla_loss.item(), pids.size(0))
        
        batch_clo_loss.update(clothes_loss.item(), clothes_ids.size(0))
        batch_total_loss.update(loss.item(), clothes_ids.size(0))
        # batch_mixup_loss.update(mixup_loss.item(), pids.size(0))
        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    logger.info('Epoch{0} '
                'Time:{batch_time.sum:.1f}s '
                'Data:{data_time.sum:.1f}s '
                'LR:{lr:.2e} '
                'TotalLoss:{total_loss.avg:.3f} '
                'ClaLoss:{cla_loss.avg:.3f} '
                'PairLoss:{pair_loss.avg:.3f} '
                'actripLoss:{actrip_loss.avg:.3f} '
                'fatripLoss:{fatrip_loss.avg:.3f} '
                # 'mixupLoss:{mix_loss.avg:.3f} '
                'CloLoss:{clo_loss.avg:.3f} '
                'AdvLoss:{adv_loss.avg:.3f} '
                'Acc:{acc.avg:.2%} '
                'CloAcc:{clo_acc.avg:.2%} '.format(
                epoch+1, batch_time=batch_time, data_time=data_time, lr=scheduler.get_lr()[0],
                total_loss = batch_total_loss, cla_loss=batch_cla_loss, pair_loss=batch_pair_loss,
                actrip_loss = batch_actrip_loss, fatrip_loss = batch_fatrip_loss,
                # mix_loss = batch_mixup_loss,
                # clo_loss=batch_clo_loss,  
                clo_loss=batch_clo_loss, adv_loss=batch_adv_loss, 
                acc=corrects, clo_acc=clothes_corrects))
    if config.learnablemargin or config.learnableleastmargin:
        logger.info(list(criterions['tri'].named_parameters()))

    if config.get_nums:
        print(ns.avg, n1s.avg, n2s.avg)
        return ns.avg, n1s.avg, n2s.avg
    

def get_gradient_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)  # L2 Norm (Euclidean Norm)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5 
def train_cal_gradientsampling(config, epoch, model, classifier, clothes_classifier, criterions, optimizer, optimizer_cc, scheduler, trainloader, pid2clothes):
    logger = logging.getLogger('reid.train')
    batch_cla_loss = AverageMeter()
    batch_pair_loss = AverageMeter()
    batch_actrip_loss = AverageMeter()
    batch_fatrip_loss = AverageMeter()
    batch_clo_loss = AverageMeter()
    batch_total_loss = AverageMeter()
    batch_adv_loss = AverageMeter()
    batch_mixup_loss = AverageMeter()
    corrects = AverageMeter()
    clothes_corrects = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    if config.image_cross != "":
        batch_icross_class_loss = AverageMeter()
        batch_icross_loss = AverageMeter()
        corrects_c = AverageMeter()
    model.train()
    classifier.train()
    clothes_classifier.train()
    pid2clothes = pid2clothes.cuda()
    # scaler = torch.cuda.amp.GradScaler(init_scale=1024)
    end = time.time()   
    #find hardest sample
    
    total_batches = len(trainloader)
    # print(total_batches)
    top_batches = []
    for batch_idx, (imgs, pids, camids, clothes_ids, masks) in enumerate(trainloader):
        # Get all positive clothes classes (belonging to the same identity) for each sample
        pos_mask = pid2clothes[pids]
 
        # Measure data loading time
        data_time.update(time.time() - end)
        # model.eval()
        # Forward
        if config.image_cross != "":
            features, features_cross, loss_crossimg = model(imgs, masks, train= True)
        else:
            if config.bnneck:
                features, bef_features = model(imgs, masks, train=True)
            else:
                features = model(imgs, masks, train=True)

        if config.feature_aug_clothes:
            new_features = generate_feature(features.detach(), pids, classifier, criterions, config)
            new_batch_features = torch.cat((features, new_features), dim=0)
            new_batch_pids = torch.cat((pids, pids), dim=0)

        if config.feature_aug_ids:
            new_pid_list = []
            new_sample_list = []
            unique_ids = pids.unique()
            for pid in unique_ids:
                pid_index = pids == pid
                batch_pid_avg = features[pid_index].mean(dim=0)
                distance_from_avg = features[pid_index] - batch_pid_avg

                new_sample = features[pid_index] + F.normalize(distance_from_avg, p=2, dim=1) * config.feature_aug_temp / torch.norm(distance_from_avg, dim = 1).unsqueeze(1)
                
                new_sample_list.append(new_sample)
                new_pid_list.extend([pid.item()] * len(distance_from_avg))

            new_samples = torch.cat(new_sample_list, dim=0)
            new_pid_list = torch.tensor(new_pid_list).cuda()

            new_batch_features = torch.cat((features, new_samples), dim=0)
            new_batch_pids = torch.cat((pids, new_pid_list), dim=0)

        if config.LOSS.USE_LC:
            pred_clothes = clothes_classifier(features.detach())
            _, clothes_preds = torch.max(pred_clothes.data, 1)
            clothes_corrects.update(torch.sum(clothes_preds == clothes_ids.data).float()/clothes_ids.size(0), clothes_ids.size(0))

        # Update the clothes discriminator
            clothes_loss = criterions['clo'](pred_clothes, clothes_ids)
        
            if epoch >= config.TRAIN.START_EPOCH_CC:
                optimizer_cc.zero_grad()
                clothes_loss.backward()
                optimizer_cc.step()
            # Update the backbone
            new_pred_clothes = clothes_classifier(features)
            _, clothes_preds = torch.max(new_pred_clothes.data, 1)
            
        else:
            clothes_loss =  torch.tensor(0)
        # features = model(imgs, masks, train=True, idx_shuff=idx_shuff)
        # attn_clothes = F.softmax(pred_clothes, dim=-1)

        
        # Compute loss
        if config.feature_aug_clothes or config.feature_aug_ids:
            outputs = classifier(new_batch_features)
            _, preds = torch.max(outputs.data, 1)
            cla_loss = criterions['cla'](outputs, new_batch_pids)
            loss = cla_loss
            corrects.update(torch.sum(preds[:32] == pids.data).float()/pids.size(0), pids.size(0))

            if config.fatrip:
                sample_trip_loss = criterions['fatri'](new_batch_features, new_batch_pids)
                loss = loss + sample_trip_loss
                batch_fatrip_loss.update(sample_trip_loss.item(), new_batch_pids.size(0))
        else:
            outputs = classifier(features)
            _, preds = torch.max(outputs.data, 1)
            cla_loss = criterions['cla'](outputs, pids)
            loss = cla_loss
            corrects.update(torch.sum(preds == pids.data).float()/pids.size(0), pids.size(0))
            
        # pair_loss += criterions['tri'](features, pids, camids, pos_mask)

        # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss + config.LOSS.MIXUP_LOSS_WEIGHT * mixup_loss + \
        #     config.LOSS.CLO_LOSS_WEIGHT * clothes_loss
        # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss + wrong_clothes_loss + config.LOSS.CLO_LOSS_WEIGHT * clothes_loss
        # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss
        # loss = loss +  config.LOSS.MIXUP_LOSS_WEIGHT * mixup_loss
        if config.actriplet:
            if config.bnneck:
                actrip_loss = criterions['actri'](bef_features, pids, clothes_ids, pos_mask)
            else:
                actrip_loss = criterions['actri'](features, pids, clothes_ids, pos_mask)
            loss = loss + actrip_loss['loss']
            batch_pair_loss.update(actrip_loss['trip'].item(), pids.size(0))
            batch_actrip_loss.update(actrip_loss['actrip'].item(), pids.size(0))
        else: 
            if config.bnneck:
                pair_loss = criterions['tri'](bef_features, pids, clothes_ids, pos_mask)
            else:
                pair_loss = criterions['tri'](features, pids, clothes_ids, pos_mask)
            loss = loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss
            batch_pair_loss.update(pair_loss.item(), pids.size(0))
        if config.image_cross != "" and config.start_epoch_ic <= epoch:
            
            if config.noclid:
                loss = loss + loss_crossimg
                batch_icross_loss.update(loss_crossimg.item(), pids.size(0))
            else:
                outputs_cross = classifier(features_cross)
                _, preds_cross = torch.max(outputs_cross, 1)
                cla_loss_cross = criterions['cla'](outputs_cross, pids)
                
                if config.nokc:
                    lam_kc = 0.0
                else: 
                    lam_kc = 1.0
                loss = loss + cla_loss_cross + lam_kc * loss_crossimg
                batch_icross_class_loss.update(cla_loss_cross.item(), pids.size(0))
                batch_icross_loss.update(loss_crossimg.item(), pids.size(0))
                corrects_c.update(torch.sum(preds_cross == pids.data).float()/pids.size(0), pids.size(0))

            if config.cross_trip:
                trip_loss_cross = criterions['tri'](features_cross, pids)
                loss = loss + trip_loss_cross

        if epoch >= config.TRAIN.START_EPOCH_ADV and config.LOSS.USE_LC:
            adv_loss = criterions['cal'](new_pred_clothes, clothes_ids, pos_mask)
            loss = loss + adv_loss

            batch_adv_loss.update(adv_loss.item(), clothes_ids.size(0))

        optimizer.zero_grad()
        loss.backward()


        grad_norm = get_gradient_norm(model)
        if len(top_batches) < total_batches//10:
            heapq.heappush(top_batches, (grad_norm, masks))
        else:
            heapq.heappushpop(top_batches, (grad_norm, masks))

        optimizer.step()
        
        # statistics
        batch_cla_loss.update(cla_loss.item(), pids.size(0))
        
        batch_clo_loss.update(clothes_loss.item(), clothes_ids.size(0))
        batch_total_loss.update(loss.item(), clothes_ids.size(0))
        # batch_mixup_loss.update(mixup_loss.item(), pids.size(0))
        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    top_batches_only = [batch for _, batch in top_batches]
    trainloader.sampler.update_top_batches(top_batches_only)
    
    logger.info('Epoch{0} '
                'Time:{batch_time.sum:.1f}s '
                'Data:{data_time.sum:.1f}s '
                'LR:{lr:.2e} '
                'TotalLoss:{total_loss.avg:.3f} '
                'ClaLoss:{cla_loss.avg:.3f} '
                'PairLoss:{pair_loss.avg:.3f} '
                'actripLoss:{actrip_loss.avg:.3f} '
                'fatripLoss:{fatrip_loss.avg:.3f} '
                # 'mixupLoss:{mix_loss.avg:.3f} '
                'CloLoss:{clo_loss.avg:.3f} '
                'AdvLoss:{adv_loss.avg:.3f} '
                'Acc:{acc.avg:.2%} '
                'CloAcc:{clo_acc.avg:.2%} '.format(
                epoch+1, batch_time=batch_time, data_time=data_time, lr=scheduler.get_lr()[0],
                total_loss = batch_total_loss, cla_loss=batch_cla_loss, pair_loss=batch_pair_loss,
                actrip_loss = batch_actrip_loss, fatrip_loss = batch_fatrip_loss,
                # mix_loss = batch_mixup_loss,
                # clo_loss=batch_clo_loss,  
                clo_loss=batch_clo_loss, adv_loss=batch_adv_loss, 
                acc=corrects, clo_acc=clothes_corrects))
    if config.learnablemargin or config.learnableleastmargin:
        logger.info(list(criterions['tri'].named_parameters()))


def train_cal_batchselect(config, epoch, model, classifier, clothes_classifier, criterions, optimizer, optimizer_cc, scheduler, trainloader, pid2clothes):
    logger = logging.getLogger('reid.train')
    batch_cla_loss = AverageMeter()
    batch_pair_loss = AverageMeter()
    batch_actrip_loss = AverageMeter()
    batch_fatrip_loss = AverageMeter()
    batch_clo_loss = AverageMeter()
    batch_total_loss = AverageMeter()
    batch_adv_loss = AverageMeter()
    batch_mixup_loss = AverageMeter()
    corrects = AverageMeter()
    clothes_corrects = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    if config.image_cross != "":
        batch_icross_class_loss = AverageMeter()
        batch_icross_loss = AverageMeter()
        corrects_c = AverageMeter()
    model.train()
    classifier.train()
    clothes_classifier.train()
    pid2clothes = pid2clothes.cuda()
    # scaler = torch.cuda.amp.GradScaler(init_scale=1024)
    end = time.time()   
    #find hardest sample
    
    with torch.no_grad():
        batch_features = torch.tensor([]).cuda()
        batch_pids = torch.tensor([]).cuda()
        batch_cids = torch.tensor([]).cuda()
        batch_imgs = torch.tensor([])
        batch_indexs = torch.tensor([]).cuda()
        batch_paths = []
        for batch_idx, (imgs, pids, camids, clothes_ids, masks, img_paths) in enumerate(trainloader):
            features = model(imgs, masks, train=True)
            batch_features = torch.cat((batch_features, F.normalize(features, p=2, dim=1)), dim = 0)
            batch_pids = torch.cat((batch_pids, pids), dim = 0)
            batch_cids = torch.cat((batch_cids, clothes_ids), dim = 0)
            batch_imgs = torch.cat((batch_imgs, imgs.cpu()), dim = 0)
            batch_indexs = torch.cat((batch_indexs, masks), dim = 0)
            batch_paths = batch_paths + img_paths
        distmap = 1 - torch.matmul(batch_features, batch_features.t()) 
        mask_pos = torch.eq(batch_pids, batch_pids.view(-1, 1).T).float().cuda()
        mask_neg = 1-mask_pos
        mask_clothes_pos = torch.eq(batch_cids, batch_cids.view(-1, 1).T).float().cuda()
        mask_clothes_neg = 1-mask_clothes_pos
        hard_positive_indexs = (distmap - mask_clothes_neg * 9999999.).argmax(dim = 1)
        hard_negative_indexs = (distmap - mask_neg * 9999999. - mask_clothes_pos * 9999999.).argmin(dim = 1)
        
        del batch_features
        # hp_batch_imgs = batch_imgs[hard_positive_indexs]
        # hn_batch_imgs = batch_imgs[hard_negative_indexs]
        # hp_batch_pids = batch_pids[hard_positive_indexs]
        # hn_batch_pids = batch_pids[hard_negative_indexs]
        # hp_batch_cids = batch_cids[hard_positive_indexs]
        # hn_batch_cids = batch_cids[hard_negative_indexs]
        # hp_batch_indexs = batch_indexs[hard_positive_indexs]
        # hn_batch_indexs = batch_indexs[hard_negative_indexs]

    for i in range(len(batch_pids)//32):
        pids, clothes_ids, masks = batch_pids[i*32:(i+1)*32].long(), batch_cids[i*32:(i+1)*32].long(), batch_indexs[i*32:(i+1)*32].long()
        torch.cuda.empty_cache()
        # Get all positive clothes classes (belonging to the same identity) for each sample
        pos_mask = pid2clothes[pids]

        imgs = batch_imgs[i*32: (i+1)*32].cuda()
        masks_indexs = torch.where(batch_indexs[:, None] == masks)[0]
        hp_imgs = batch_imgs[hard_positive_indexs[masks_indexs]].cuda()
        hn_imgs = batch_imgs[hard_negative_indexs[masks_indexs]].cuda()
        
        # masks_indexs = find_first_indices(batch_indexs, masks)
        # # masks_indexs = torch.where(batch_indexs[:, None] == masks)[0]
        # imgs = get_imgs(batch_paths[i*32 : (i+1)*32], config)
        # hp_imgs = get_imgs([batch_paths[i] for i in hard_positive_indexs[masks_indexs].tolist()], config)
        # hn_imgs = get_imgs([batch_paths[i] for i in hard_negative_indexs[masks_indexs].tolist()], config)

        data_time.update(time.time() - end)
        total_imgs = torch.cat((imgs, hp_imgs, hn_imgs), dim=0)
        # model.eval()
        # Forward
        if config.image_cross != "":
            features, features_cross, loss_crossimg = model(imgs, masks, train= True)
        else:
            if config.bnneck:
                features, bef_features = model(imgs, masks, train=True)
            else:
                total_features = model(total_imgs, masks, train=True)
                
        features, hp_features, hn_features = torch.chunk(total_features, 3)

        if config.feature_aug_clothes:

            # new_pid_list = []
            # new_sample_list = []
            # unique_ids = pids.unique()
            # for pid in unique_ids:
            #     pid_index = pids == pid
            #     batch_pid_avg = features[pid_index].mean(dim=0)
            #     batch_pid_std = features[pid_index].std(dim=0)

            #     new_sample = torch.randn((pid_index.sum()).item(), features.size(1)).cuda()
            #     new_sample = batch_pid_avg + (batch_pid_std / 2) * new_sample
                
            #     new_sample_list.append(new_sample)
            #     new_pid_list.extend([pid.item()] * (pid_index.sum()).item())

            # new_samples = torch.cat(new_sample_list, dim=0)
            # new_pid_list = torch.tensor(new_pid_list).cuda()

            # new_batch_features = torch.cat((features, new_samples), dim=0)
            # new_batch_pids = torch.cat((pids, new_pid_list), dim=0)
            new_features = generate_feature(features.detach(), pids, classifier, criterions, config)
            new_batch_features = torch.cat((features, new_features), dim=0)
            new_batch_pids = torch.cat((pids, pids), dim=0)

        if config.feature_aug_ids:
            new_pid_list = []
            new_sample_list = []
            unique_ids = pids.unique()
            for pid in unique_ids:
                pid_index = pids == pid
                batch_pid_avg = features[pid_index].mean(dim=0)
                distance_from_avg = features[pid_index] - batch_pid_avg

                new_sample = features[pid_index] + F.normalize(distance_from_avg, p=2, dim=1) * config.feature_aug_temp / torch.norm(distance_from_avg, dim = 1).unsqueeze(1)
                
                new_sample_list.append(new_sample)
                new_pid_list.extend([pid.item()] * len(distance_from_avg))

            new_samples = torch.cat(new_sample_list, dim=0)
            new_pid_list = torch.tensor(new_pid_list).cuda()

            new_batch_features = torch.cat((features, new_samples), dim=0)
            new_batch_pids = torch.cat((pids, new_pid_list), dim=0)

        
        if config.LOSS.USE_LC:
            pred_clothes = clothes_classifier(features.detach())
            _, clothes_preds = torch.max(pred_clothes.data, 1)
            clothes_corrects.update(torch.sum(clothes_preds == clothes_ids.data).float()/clothes_ids.size(0), clothes_ids.size(0))

        # Update the clothes discriminator
            clothes_loss = criterions['clo'](pred_clothes, clothes_ids)
        
            if epoch >= config.TRAIN.START_EPOCH_CC:
                optimizer_cc.zero_grad()
                clothes_loss.backward()
                optimizer_cc.step()
            # Update the backbone
            new_pred_clothes = clothes_classifier(features)
            _, clothes_preds = torch.max(new_pred_clothes.data, 1)
            
        else:
            clothes_loss =  torch.tensor(0)
        # features = model(imgs, masks, train=True, idx_shuff=idx_shuff)
        # attn_clothes = F.softmax(pred_clothes, dim=-1)

        
        # Compute loss
        if config.feature_aug_clothes or config.feature_aug_ids:
            outputs = classifier(new_batch_features)
            _, preds = torch.max(outputs.data, 1)
            cla_loss = criterions['cla'](outputs, new_batch_pids)
            loss = cla_loss
            corrects.update(torch.sum(preds[:32] == pids.data).float()/pids.size(0), pids.size(0))

            if config.fatrip:
                sample_trip_loss = criterions['fatri'](new_batch_features, new_batch_pids)
                loss = loss + sample_trip_loss
                batch_fatrip_loss.update(sample_trip_loss.item(), new_batch_pids.size(0))
        else:
            outputs = classifier(features)
            _, preds = torch.max(outputs.data, 1)
            cla_loss = criterions['cla'](outputs, pids)
            loss = cla_loss
            corrects.update(torch.sum(preds == pids.data).float()/pids.size(0), pids.size(0))
            
        # pair_loss += criterions['tri'](features, pids, camids, pos_mask)

        # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss + config.LOSS.MIXUP_LOSS_WEIGHT * mixup_loss + \
        #     config.LOSS.CLO_LOSS_WEIGHT * clothes_loss
        # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss + wrong_clothes_loss + config.LOSS.CLO_LOSS_WEIGHT * clothes_loss
        # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss
        # loss = loss +  config.LOSS.MIXUP_LOSS_WEIGHT * mixup_loss
        if config.actriplet:
            if config.bnneck:
                actrip_loss = criterions['actri'](bef_features, pids, clothes_ids, pos_mask)
            elif config.batchglobal:
                actrip_loss = criterions['globalactri'](features, hp_features, hn_features, pids, clothes_ids, pos_mask)
            else:
                actrip_loss = criterions['actri'](features, pids, clothes_ids, pos_mask)
            loss = loss + actrip_loss['loss']
            batch_pair_loss.update(actrip_loss['trip'].item(), pids.size(0))
            batch_actrip_loss.update(actrip_loss['actrip'].item(), pids.size(0))
        else: 
            if config.bnneck:
                pair_loss = criterions['tri'](bef_features, pids, clothes_ids, pos_mask)
            else:
                pair_loss = criterions['tri'](features, pids, clothes_ids, pos_mask)
            loss = loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss
            batch_pair_loss.update(pair_loss.item(), pids.size(0))
        if config.image_cross != "" and config.start_epoch_ic <= epoch:
            
            if config.noclid:
                loss = loss + loss_crossimg
                batch_icross_loss.update(loss_crossimg.item(), pids.size(0))
            else:
                outputs_cross = classifier(features_cross)
                _, preds_cross = torch.max(outputs_cross, 1)
                cla_loss_cross = criterions['cla'](outputs_cross, pids)
                
                if config.nokc:
                    lam_kc = 0.0
                else: 
                    lam_kc = 1.0
                loss = loss + cla_loss_cross + lam_kc * loss_crossimg
                batch_icross_class_loss.update(cla_loss_cross.item(), pids.size(0))
                batch_icross_loss.update(loss_crossimg.item(), pids.size(0))
                corrects_c.update(torch.sum(preds_cross == pids.data).float()/pids.size(0), pids.size(0))

            if config.cross_trip:
                trip_loss_cross = criterions['tri'](features_cross, pids)
                loss = loss + trip_loss_cross

        if epoch >= config.TRAIN.START_EPOCH_ADV and config.LOSS.USE_LC:
            adv_loss = criterions['cal'](new_pred_clothes, clothes_ids, pos_mask)
            loss = loss + adv_loss

            batch_adv_loss.update(adv_loss.item(), clothes_ids.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # statistics
        batch_cla_loss.update(cla_loss.item(), pids.size(0))
        
        batch_clo_loss.update(clothes_loss.item(), clothes_ids.size(0))
        batch_total_loss.update(loss.item(), clothes_ids.size(0))
        # batch_mixup_loss.update(mixup_loss.item(), pids.size(0))
        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    logger.info('Epoch{0} '
                'Time:{batch_time.sum:.1f}s '
                'Data:{data_time.sum:.1f}s '
                'LR:{lr:.2e} '
                'TotalLoss:{total_loss.avg:.3f} '
                'ClaLoss:{cla_loss.avg:.3f} '
                'PairLoss:{pair_loss.avg:.3f} '
                'actripLoss:{actrip_loss.avg:.3f} '
                'fatripLoss:{fatrip_loss.avg:.3f} '
                # 'mixupLoss:{mix_loss.avg:.3f} '
                'CloLoss:{clo_loss.avg:.3f} '
                'AdvLoss:{adv_loss.avg:.3f} '
                'Acc:{acc.avg:.2%} '
                'CloAcc:{clo_acc.avg:.2%} '.format(
                epoch+1, batch_time=batch_time, data_time=data_time, lr=scheduler.get_lr()[0],
                total_loss = batch_total_loss, cla_loss=batch_cla_loss, pair_loss=batch_pair_loss,
                actrip_loss = batch_actrip_loss, fatrip_loss = batch_fatrip_loss,
                # mix_loss = batch_mixup_loss,
                # clo_loss=batch_clo_loss,  
                clo_loss=batch_clo_loss, adv_loss=batch_adv_loss, 
                acc=corrects, clo_acc=clothes_corrects))
    if config.learnablemargin or config.learnableleastmargin:
        logger.info(list(criterions['tri'].named_parameters()))

def generate_feature(features, pids, classifier, criterions, config):
    epoch = 20
    split_features = torch.chunk(features, 4, dim=0)
    split_pids = torch.chunk(pids, 4, dim=0)
    param_list = []
    for j, s_f in enumerate(split_features):
        params = torch.nn.Parameter(s_f.clone())
        optimizer = torch.optim.Adam([params], lr=config.TRAIN.OPTIMIZER.LR, weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
        # optimizer = torch.optim.SGD([params], lr=0.01, momentum=0.9, weight_decay=config.TRAIN.OPTIMIZER.WEIGHT_DECAY)
        
        for i in range(epoch):
            
            cos_dist_orig = (F.normalize(s_f, p=2, dim = 1) @ (F.normalize(s_f, p=2, dim=1).t())).mean(dim=0)
            cos_dist_diff = F.normalize(s_f, p=2, dim = 1) @ (F.normalize(params, p=2, dim=1).t())
            cos_dist_self = F.normalize(params, p=2, dim = 1) @ (F.normalize(params, p=2, dim=1).t())

            output = classifier(params)
            idloss = criterions['cla'](output, split_pids[j])
            loss = torch.abs(cos_dist_diff- cos_dist_orig).mean() + torch.abs(cos_dist_self-cos_dist_orig).mean() + idloss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        params.requires_grad = False
        param_list.append(params)
    
    return torch.cat(param_list, dim=0)


# def train_cal(config, epoch, model, classifier, clothes_classifier, criterions, optimizer, optimizer_cc, scheduler, trainloader, pid2clothes):
#     logger = logging.getLogger('reid.train')
#     batch_cla_loss = AverageMeter()
#     batch_pair_loss = AverageMeter()
#     batch_clo_loss = AverageMeter()
#     batch_adv_loss = AverageMeter()
#     batch_mixup_loss = AverageMeter()
#     corrects = AverageMeter()
#     clothes_corrects = AverageMeter()
#     batch_time = AverageMeter()
#     data_time = AverageMeter()
#     if config.LOSS.CROSSLOSS:
#         batch_wrong_clo_loss = AverageMeter()
#         wrong_clothes_corrects = AverageMeter()
    
#     if config.image_cross != "":
#         batch_icross_class_loss = AverageMeter()
#         batch_icross_loss = AverageMeter()
#         corrects_c = AverageMeter()
#     model.train()
#     classifier.train()
#     clothes_classifier.train()

#     # scaler = torch.cuda.amp.GradScaler(init_scale=1024)
#     end = time.time()   
#     for batch_idx, (imgs, pids, camids, clothes_ids, masks) in enumerate(trainloader):
#         # Get all positive clothes classes (belonging to the same identity) for each sample
#         pos_mask = pid2clothes[pids]
#         imgs, pids, clothes_ids, pos_mask, masks = imgs.cuda(), pids.cuda(), clothes_ids.cuda(), pos_mask.float().cuda(), masks.cuda()

#         # with torch.cuda.amp.autocast(enabled=True):
#         idx_shuff = list(range(pids.shape[0]))
#         random.shuffle(idx_shuff)
  
#         # Measure data loading time
#         data_time.update(time.time() - end)
#         # Forward
#         if config.TRAIN.SELFATTN or config.TRAIN.POSNEGSELFATTN:
#             pos_features, neg_features = model(imgs, masks, train=True, idx_shuff=idx_shuff, selfattn = True)
#             features = pos_features
#         elif config.image_cross != "":
#             features, features_cross, loss_crossimg = model(imgs, masks, train= True)
#         else:
#             pos_features = model(imgs, masks, train=True, idx_shuff=idx_shuff)
#             neg_features = pos_features
#             features = pos_features
        
#         if config.LOSS.USE_LC or config.LOSS.CROSSLOSS:
#             pred_clothes = clothes_classifier(features.detach())
#             # pred_clothes = clothes_classifier(neg_features)  # use clothes classifier to optimize the whole network in my experiment
#             _, clothes_preds = torch.max(pred_clothes.data, 1)
#             clothes_corrects.update(torch.sum(clothes_preds == clothes_ids.data).float()/clothes_ids.size(0), clothes_ids.size(0))


#         # Update the clothes discriminator
#         if config.LOSS.USE_LC:
#             clothes_loss = criterions['clo'](pred_clothes, clothes_ids)
#         else:
#             clothes_loss =  torch.tensor(0)
        
#         if epoch >= config.TRAIN.START_EPOCH_CC and config.LOSS.USE_LC:
#             optimizer_cc.zero_grad()
#             clothes_loss.backward()
#             optimizer_cc.step()
#         # Update the backbone
#             new_pred_clothes = clothes_classifier(features.detach())
#             _, clothes_preds = torch.max(new_pred_clothes.data, 1)
#             adv_loss = criterions['cal'](new_pred_clothes, clothes_ids, pos_mask)
#         # features = model(imgs, masks, train=True, idx_shuff=idx_shuff)
#         # attn_clothes = F.softmax(pred_clothes, dim=-1)
        
#         if config.MODEL.CROSSATTN:
#             dict_clothes = clothes_classifier.module.weight #class * dim
#             # f_cl = (attn_clothes.unsqueeze(2) * dict_clothes).sum(dim=1)
#             # f_cl = model.module._mha_block(dict_clothes.repeat(features.shape[0],1,1), features.unsqueeze(1))
#             f_cl = model.module._mha_block(pos_features.unsqueeze(1), dict_clothes.repeat(pos_features.shape[0],1,1))
#             f_id = pos_features - f_cl.squeeze(1)
#             features = f_id

#         outputs = classifier(features)
#         _, preds = torch.max(outputs.data, 1)
        
#         # Compute loss
#         cla_loss = criterions['cla'](outputs, pids)
#         pair_loss = criterions['tri'](features, pids)
        
#         # mixup_loss = criterions['mixup'](outputs, pids)

       

#         if config.LOSS.CROSSLOSS and epoch>=10:
#             # # ##clothes again adv Lc with f_id
#             wrong_pred_clothes = clothes_classifier(features)  # use clothes classifier to optimize the whole network in my experiment
#             _, wrong_clothes_preds = torch.max(wrong_pred_clothes.data, 1)
#             wrong_clothes_feature = torch.zeros_like(wrong_pred_clothes, device = wrong_pred_clothes.device)+1/wrong_pred_clothes.shape[-1]

#             wrong_clothes_loss = criterions['clo'](wrong_pred_clothes, wrong_clothes_feature)

#             wrong_clothes_corrects.update(torch.sum(wrong_clothes_preds == clothes_ids.data).float()/clothes_ids.size(0), clothes_ids.size(0))
#             batch_wrong_clo_loss.update(wrong_clothes_loss.item(), clothes_ids.size(0))

#         else:
#             wrong_clothes_loss = torch.tensor(0)

#         # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss + config.LOSS.MIXUP_LOSS_WEIGHT * mixup_loss + \
#         #     config.LOSS.CLO_LOSS_WEIGHT * clothes_loss
#         # loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss + wrong_clothes_loss + config.LOSS.CLO_LOSS_WEIGHT * clothes_loss
#         loss = cla_loss + config.LOSS.PAIR_LOSS_WEIGHT * pair_loss + wrong_clothes_loss
#         # loss = loss +  config.LOSS.MIXUP_LOSS_WEIGHT * mixup_loss
        
#         if config.image_cross != "":
#             outputs_cross = classifier(features_cross)
#             _, preds_cross = torch.max(outputs_cross, 1)
#             cla_loss_cross = criterions['cla'](outputs_cross, pids)
#             loss += cla_loss_cross + loss_crossimg
#             batch_icross_class_loss.update(cla_loss_cross.item(), pids.size(0))
#             batch_icross_loss.update(loss_crossimg.item(), pids.size(0))
#             corrects_c.update(torch.sum(preds_cross == pids.data).float()/pids.size(0), pids.size(0))

#         if epoch >= config.TRAIN.START_EPOCH_ADV:
#             loss += adv_loss   
#         # optimizer.zero_grad()
#         # loss.backward()
#         # optimizer.step()
#         optimizer.zero_grad()
#         # optimizer_cc.zero_grad()
#         # scaler.scale(loss).backward()
#         # scaler.step(optimizer_cc)
#         # scaler.step(optimizer)
#         loss.backward()
#         # optimizer_cc.step()
#         optimizer.step()
#         # scaler.update()
        
#         # statistics
#         corrects.update(torch.sum(preds == pids.data).float()/pids.size(0), pids.size(0))
#         batch_cla_loss.update(cla_loss.item(), pids.size(0))
#         batch_pair_loss.update(pair_loss.item(), pids.size(0))
#         batch_clo_loss.update(clothes_loss.item(), clothes_ids.size(0))
#         # batch_adv_loss.update(adv_loss.item(), clothes_ids.size(0))
#         # batch_mixup_loss.update(mixup_loss.item(), pids.size(0))
#         # measure elapsed time
#         batch_time.update(time.time() - end)
#         end = time.time()
#     if config.LOSS.CROSSLOSS:
#         logger.info('Epoch{0} '
#                     'Time:{batch_time.sum:.1f}s '
#                     'Data:{data_time.sum:.1f}s '
#                     'LR:{lr:.2e} '
#                     'ClaLoss:{cla_loss.avg:.3f} '
#                     'PairLoss:{pair_loss.avg:.3f} '
#                     'CloLoss:{clo_loss.avg:.3f} '
#                     'WrongCloLoss:{w_clo_loss.avg:.3f} '
#                     #   'AdvLoss:{adv_loss.avg:.3f} '
#                     'Acc:{acc.avg:.2%} '
#                     'CloAcc:{clo_acc.avg:.2%} '
#                     'WrongCloAcc:{w_clo_acc.avg:.2%} '.format(
#                     epoch+1, batch_time=batch_time, data_time=data_time, lr=scheduler.get_lr()[0],
#                     cla_loss=batch_cla_loss, pair_loss=batch_pair_loss, 
#                     clo_loss=batch_clo_loss,  w_clo_loss=batch_wrong_clo_loss,  
#                     #    clo_loss=batch_clo_loss, adv_loss=batch_adv_loss, 
#                     acc=corrects, clo_acc=clothes_corrects, w_clo_acc=wrong_clothes_corrects))
#     elif config.image_cross != "": 
#         logger.info('Epoch{0} '
#                     'Time:{batch_time.sum:.1f}s '
#                     'Data:{data_time.sum:.1f}s '
#                     'LR:{lr:.2e} '
#                     'ClaLoss:{cla_loss.avg:.3f} '
#                     'PairLoss:{pair_loss.avg:.3f} '
#                     # 'mixupLoss:{mix_loss.avg:.3f} '
#                     'ImageCross_class:{icross_class_loss.avg:.3f} '
#                     'ImageCross:{icross_loss.avg:.3f} '
#                     'Acc_cross:{acc_c.avg:.3f} '
#                     'Acc:{acc.avg:.2%} '
#                     'CloAcc:{clo_acc.avg:.2%} '.format(
#                     epoch+1, batch_time=batch_time, data_time=data_time, lr=scheduler.get_lr()[0],
#                     cla_loss=batch_cla_loss, pair_loss=batch_pair_loss,
#                     # mix_loss = batch_mixup_loss,
#                     icross_class_loss=batch_icross_class_loss,
#                     icross_loss=batch_icross_loss, acc_c=corrects_c, 
#                     acc=corrects, clo_acc=clothes_corrects))
#     else:
#         logger.info('Epoch{0} '
#                     'Time:{batch_time.sum:.1f}s '
#                     'Data:{data_time.sum:.1f}s '
#                     'LR:{lr:.2e} '
#                     'ClaLoss:{cla_loss.avg:.3f} '
#                     'PairLoss:{pair_loss.avg:.3f} '
#                     # 'mixupLoss:{mix_loss.avg:.3f} '
#                     'CloLoss:{clo_loss.avg:.3f} '
#                     #   'AdvLoss:{adv_loss.avg:.3f} '
#                     'Acc:{acc.avg:.2%} '
#                     'CloAcc:{clo_acc.avg:.2%} '.format(
#                     epoch+1, batch_time=batch_time, data_time=data_time, lr=scheduler.get_lr()[0],
#                     cla_loss=batch_cla_loss, pair_loss=batch_pair_loss,
#                     # mix_loss = batch_mixup_loss,
#                     clo_loss=batch_clo_loss,  
#                     #    clo_loss=batch_clo_loss, adv_loss=batch_adv_loss, 
#                     acc=corrects, clo_acc=clothes_corrects))

