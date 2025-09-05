import time
import cv2
import os
import gc
import datetime
from tqdm import tqdm
import logging
import numpy as np
import torch
import torch.nn.functional as F
from torch import distributed as dist
from data.dataset_loader import read_image
from tools.eval_metrics import evaluate, evaluate_with_clothes, evaluate_only_cloth_changing
from tools.gradcam import GradCAM
from tools.kr_reranking import kr_re_ranking, kr_re_ranking_ori
from tools.dynamic_kr_reranking import dynamic_kr_re_ranking
# from tools.gnn_reranking import gnn_reranking, gnn_reranking_lowcost, gnn_reranking_ori, gnn_reranking_ori_lowcost
# from tools.dynamic_gnn_reranking import dynamic_gnn_reranking, dynamic_gnn_reranking_lowcost
from tools.tsne_visualize import tsne
from tools.analysis import analysis
import matplotlib.pyplot as plt
import matplotlib.patches as patches
# import cv2
from matplotlib import cm
from PIL import Image
import seaborn as sns
VID_DATASET = ['ccvid']
import math

paths = []
def concat_all_gather(tensors, num_total_examples):
    '''
    Performs all_gather operation on the provided tensor list.
    '''
    outputs = []
    for tensor in tensors:
        tensor = tensor.cuda()
        tensors_gather = [tensor.clone() for _ in range(dist.get_world_size())]
        dist.all_gather(tensors_gather, tensor)
        output = torch.cat(tensors_gather, dim=0).cpu()
        # truncate the dummy elements added by DistributedInferenceSampler
        outputs.append(output[:num_total_examples])
    return outputs


@torch.no_grad()
def extract_img_feature(config, model, dataloader, clothes_classifier = None, get_neg = False):
    global paths
    features, id_features, cloth_features, id_vars, pids, camids, clothes_ids = [], [], [], [], torch.tensor([]), torch.tensor([]), torch.tensor([])
    n_features = []
    for batch_idx, (imgs, batch_pids, batch_camids, batch_clothes_ids, *mask) in enumerate(dataloader):
        flip_imgs = torch.flip(imgs, [3])
        imgs, flip_imgs = imgs.cuda(), flip_imgs.cuda()
        if config.MODEL.DECOUPLE:
            if config.MODEL.RELIABILITY:
                batch_features, batch_idf, batch_clothf, batch_idvar = model(imgs)
                batch_features_flip, batch_idf_flip, batch_clothf_flip, batch_idvar_flip = model(flip_imgs)
                # # incorporate features
                # batch_inc = torch.cat([batch_idf, batch_clothf], dim=1)
                # batch_inc_flip = torch.cat([batch_idf_flip, batch_clothf_flip], dim=1)
                # batch_idf = batch_inc
                # batch_clothf = batch_inc
                # batch_idf_flip = batch_inc_flip
                # batch_clothf_flip = batch_inc_flip
            else:
                batch_features, batch_idf, batch_clothf = model(imgs)
                batch_features_flip, batch_idf_flip, batch_clothf_flip = model(flip_imgs)

            batch_features += batch_features_flip
            batch_features = F.normalize(batch_features, p=2, dim=1)
            batch_idf += batch_idf_flip
            batch_idf = F.normalize(batch_idf, p=2, dim=1)
            batch_clothf += batch_clothf_flip
            batch_clothf = F.normalize(batch_clothf, p=2, dim=1)
            features.append(batch_features.cpu())
            id_features.append(batch_idf.cpu())
            cloth_features.append(batch_clothf.cpu())
            if config.MODEL.RELIABILITY:
                batch_idvar = 0.5 * (batch_idvar + batch_idvar_flip)
                batch_idvar = batch_idvar.mean(dim=1)
                print(batch_idvar.max().item(), batch_idvar.min().item())
                id_vars.append(batch_idvar)
        else:
            if config.TRAIN.SELFATTN or config.TRAIN.POSNEGSELFATTN:
                # pos_features, neg_features, *f_bef = model(imgs, selfattn = True)
                pos_features, neg_features, *f_bef = model(imgs, selfattn = True)
            else:
                pos_features = model(imgs)

            if config.TRAIN.SELFATTN or config.TRAIN.POSNEGSELFATTN:
                # pos_features_flip, neg_features_flip, *f_bef_flip = model(flip_imgs, selfattn = True)
                pos_features_flip, neg_features_flip, *f_bef_flip = model(flip_imgs, selfattn = True)
            else:
                pos_features_flip= model(flip_imgs)

            # batch_features = model(imgs)
            # batch_features_flip = model(flip_imgs)

            if config.MODEL.CROSSATTN:
                dict_clothes = clothes_classifier.module.weight #class * dim
                f_cl = model.module._mha_block(pos_features.unsqueeze(1), dict_clothes.repeat(pos_features.shape[0],1,1))
                f_id = pos_features - f_cl.squeeze(1)
                batch_features = f_id

                # dict_clothes = clothes_classifier.module.weight #class * dim
                f_cl_flip = model.module._mha_block(pos_features_flip.unsqueeze(1), dict_clothes.repeat(pos_features.shape[0],1,1))
                f_id_flip = pos_features - f_cl_flip.squeeze(1)
                batch_features_flip = f_id_flip
            else:
                batch_features = pos_features
                batch_features_flip = pos_features_flip


            batch_features += batch_features_flip
            batch_features = F.normalize(batch_features, p=2, dim=1)
            features.append(batch_features.cpu())

            if get_neg:
                neg_features += neg_features_flip
                neg_features = F.normalize(neg_features, p=2, dim=1)
                n_features.append(neg_features.cpu())
            if config.onetest:
                paths += mask[0]
        pids = torch.cat((pids, batch_pids.cpu()), dim=0)
        camids = torch.cat((camids, batch_camids.cpu()), dim=0)
        clothes_ids = torch.cat((clothes_ids, batch_clothes_ids.cpu()), dim=0)
    features = torch.cat(features, 0)
    if get_neg:
        n_features = torch.cat(n_features, 0)
        return features, pids, camids, clothes_ids, n_features
    if config.MODEL.DECOUPLE:
        id_features = torch.cat(id_features, 0)
        cloth_features = torch.cat(cloth_features, 0)
        if config.MODEL.RELIABILITY:
            id_vars = torch.cat(id_vars, 0)
            features = (features, id_features, cloth_features, id_vars)
        else:
            features = (features, id_features, cloth_features)

    return features, pids, camids, clothes_ids


@torch.no_grad()
def extract_vid_feature(model, dataloader, vid2clip_index, data_length):
    # In build_dataloader, each original test video is split into a series of equilong clips.
    # During test, we first extact features for all clips
    clip_features, clip_pids, clip_camids, clip_clothes_ids = [], torch.tensor([]), torch.tensor([]), torch.tensor([])
    for batch_idx, (vids, batch_pids, batch_camids, batch_clothes_ids) in enumerate(dataloader):
        if (batch_idx + 1) % 200==0:
            logger.info("{}/{}".format(batch_idx+1, len(dataloader)))
        vids = vids.cuda()
        batch_features = model(vids)
        clip_features.append(batch_features.cpu())
        clip_pids = torch.cat((clip_pids, batch_pids.cpu()), dim=0)
        clip_camids = torch.cat((clip_camids, batch_camids.cpu()), dim=0)
        clip_clothes_ids = torch.cat((clip_clothes_ids, batch_clothes_ids.cpu()), dim=0)
    clip_features = torch.cat(clip_features, 0)

    # Gather samples from different GPUs
    clip_features, clip_pids, clip_camids, clip_clothes_ids = \
        concat_all_gather([clip_features, clip_pids, clip_camids, clip_clothes_ids], data_length)

    # Use the averaged feature of all clips split from a video as the representation of this original full-length video
    features = torch.zeros(len(vid2clip_index), clip_features.size(1)).cuda()
    clip_features = clip_features.cuda()
    pids = torch.zeros(len(vid2clip_index))
    camids = torch.zeros(len(vid2clip_index))
    clothes_ids = torch.zeros(len(vid2clip_index))
    for i, idx in enumerate(vid2clip_index):
        features[i] = clip_features[idx[0] : idx[1], :].mean(0)
        features[i] = F.normalize(features[i], p=2, dim=0)
        pids[i] = clip_pids[idx[0]]
        camids[i] = clip_camids[idx[0]]
        clothes_ids[i] = clip_clothes_ids[idx[0]]
    features = features.cpu()

    return features, pids, camids, clothes_ids

@torch.no_grad()
def vis_attn(config, model, dataloader):
    self_attention_maps = []
    def save_self_attention_map(module, input, output):
        # module.multihead_attn refers to the cross-attention layer
        attn_weights = output[1]
        self_attention_maps.append(attn_weights)

    model.module.self_attn.register_forward_hook(save_self_attention_map)
    # for layer in model.transformer_encoder.layers:
    #     layer.self_attn.register_forward_hook(save_self_attention_map)

    for batch_idx, (imgs, batch_pids, batch_camids, batch_clothes_ids, *mask) in enumerate(dataloader):

        if batch_idx>=1: exit()
        # flip_imgs = torch.flip(imgs, [3])
        # imgs, flip_imgs = imgs.cuda(), flip_imgs.cuda()

        pos_features = model(imgs)
        # pos_features = pos_features.view(32, 2048, 288)
        # pos_features = F.normalize(pos_features, p= 2, dim=1 )

        for k in [0]:
            # scores = torch.matmul(pos_features[k:k+1].transpose(1,2), pos_features[0:1]) / math.sqrt(2048)  # (batch_size, num_heads, seq_len, seq_len)
            # scores = torch.matmul(pos_features[k:k+1].transpose(1,2), pos_features[0:1])  # (batch_size, num_heads, seq_len, seq_len)
            scores = self_attention_maps
            scores = scores[0][0]
            # attn_weights = torch.exp(scores)
            attn_weights = scores

            # attn_weights = torch.softmax(scores, dim=-1)
            # attn_weights = attn_weights.reshape(scores.shape)

            sam = attn_weights.reshape((24, 12, 24, 12))
            # sam = (sam-sam.min())*254/(sam.max()-sam.min())
            # sam = torch.clamp(sam, min = 0.0)*250

            fig, axs = plt.subplots(24, 24, figsize=(2*12*2, 4*24))
            fig.subplots_adjust(hspace=0.1)  # hspace 값을 작게 설정
            for i in tqdm(range(sam.shape[0])):
                for j in range(sam.shape[1]):
                    i_related = sam[i][j] # 1*288
                    # i_related = i_related.reshape([24,12])
                    img = imgs[0].permute(1, 2, 0).cpu().mul_(torch.tensor([0.229, 0.224, 0.225])).add_(torch.tensor(([0.485, 0.456, 0.406]))).numpy()  # (256, 128, 3)으로 변환
                    img = (img * 255).astype(np.uint8)  # 이미지를 0-255 범위로 변환
                    cross_img = imgs[k].permute(1, 2, 0).cpu().mul_(torch.tensor([0.229, 0.224, 0.225])).add_(torch.tensor(([0.485, 0.456, 0.406]))).numpy()  
                    cross_img = (cross_img * 255).astype(np.uint8) 

                    pos_feature_map = i_related.unsqueeze(-1).repeat(1, 1, 3)
                    pos_feature_map = (pos_feature_map-pos_feature_map.min())*254/(pos_feature_map.max()-pos_feature_map.min())
                    pos_feature_map = pos_feature_map.cpu().numpy()
                    pos_feature_map_resized = np.uint8(cv2.resize(pos_feature_map, (192, 384)))  #
                    pos_heatmap = cv2.applyColorMap(pos_feature_map_resized, cv2.COLORMAP_JET) 
                    pos_heatmap = cv2.cvtColor(pos_heatmap, cv2.COLOR_BGR2RGB)
                    pos_overlay = cv2.addWeighted(img, 0.7, pos_heatmap, 0.3, 0)                 
                    
                    rect = patches.Rectangle((j * 16, i * 16), 16, 16, linewidth=2, edgecolor='r', facecolor='none')
                    axs[i,2*j].add_patch(rect)
                    axs[i,2*j].imshow(cross_img)
                    axs[i,2*j].set_title("{},{}".format(j,i))
                    axs[i,2*j].axis('off')
                    axs[i,2*j+1].imshow(pos_overlay)
                    axs[i,2*j+1].set_title("{},{}".format(j,i))
                    axs[i,2*j+1].axis('off')

            if k==0:
                plt.savefig(os.path.join(config.OUTPUT,'selfattn_{}_{}_norm'.format(batch_pids[0], k)))
            else:
                plt.savefig(os.path.join(config.OUTPUT,'crossattn_{}_{}_norm'.format(batch_pids[0], k)))
            print('end')

def get_cam(config, model, dataloader, mode):


    cam_model = GradCAM(config, model, size=[config.DATA.WIDTH, config.DATA.HEIGHT], num_cls=config.MODEL.CA_DIM, layer_name='layer4')
    
    for batch_idx, (imgs, batch_pids, batch_camids, batch_clothes_ids, *mask) in enumerate(tqdm(dataloader)):
        flip_imgs = torch.flip(imgs, [3])
        imgs, flip_imgs = imgs.cuda(), flip_imgs.cuda()
        for i in range(len(imgs)):
            if mode == "train":
                # pids = [112, 120, 128, 109, 137, 29, 55, 101, 24, 16]
                # pids = [162, 182, 61, 202, 188, 4, 216, 328, 94, 97, 309, 30, 64, 323, 112, 156, 69, 60, 62, 72]
                pids = [5, 47, 58, 10, 4, 16, 25, 44, 3, 35, 48, 32, 57, 29, 49, 55, 51, 13, 22, 75]
            else:
                # pids = [162, 182, 61, 202, 188, 4, 216, 328, 94, 97]
                # pids = [112, 120, 128, 109, 137, 29, 55, 101, 24, 16, 86, 77, 64, 102, 8, 10, 30, 62, 13, 4]
                pids = [90, 79, 110, 74, 118, 99, 148, 52, 9, 8, 73, 104, 108, 25, 102, 29, 33, 101, 119, 49]
            # if  batch_pids[i] in pids:
            # if  os.path.isfile(os.path.join(config.OUTPUT,'./visualize_cam_res/{}/id{}_{}_{}.png'.format(mode, batch_pids[i], batch_camids[i], i))): continue
            input_img = imgs[i].permute(1, 2, 0).cpu().mul_(torch.tensor([0.229, 0.224, 0.225])).add_(torch.tensor(([0.485, 0.456, 0.406]))).numpy()
            input_img = (input_img * 255).astype(np.uint8)
            if not os.path.exists(os.path.join(config.OUTPUT,'visualize_cam_res/{}'.format(mode))):
                os.makedirs(os.path.join(config.OUTPUT,'visualize_cam_res/{}'.format(mode)))
            camimg = cam_model.forward(input_img)
            camimg = cv2.resize(camimg, (192, 384))
            # cv2.imwrite(os.path.join(config.OUTPUT,'./visualize_cam_res/q_diff/id{}_{}_{}.png'.format(batch_pids[i], batch_camids[i], i)), camimg)
            
            fig, axs = plt.subplots(1, 2, figsize=(10, 10))
            axs[0].imshow(input_img)
            axs[0].set_title("orig")
            axs[0].axis('off')

            camimg = cv2.cvtColor(camimg, cv2.COLOR_BGR2RGB)
            axs[1].imshow(camimg)
            axs[1].set_title("layer4")
            axs[1].axis('off')
            
            plt.savefig(os.path.join(config.OUTPUT,'./visualize_cam_res/{}/id{}_{}_{}.png'.format(mode, batch_pids[i], batch_camids[i], i)))
            plt.close('all') 
#test
# [162, 182, 61, 202, 188, 4, 216, 328, 94, 97]
# train
# [112, 120, 128, 109, 137, 29, 55, 101, 24, 16]
#['r', 'g', 'b', 'purple', 'grey', 'black', 'pink', 'yellow', 'brown', 'orange']
def visualize(config, model, queryloader, galleryloader, dataset, idvar, distmat, cmc_list, ap_list, index_list, topk):
    output_folder = os.path.join(config.OUTPUT, 'vis_cc_rr_ibfw')
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    dist_rank = np.argsort(distmat, axis=1)
    # cam_model = GradCAM(config, model, size=[config.DATA.WIDTH, config.DATA.HEIGHT], num_cls=config.MODEL.CA_DIM, layer_name=config.TEST.CAM_LAYER)
    vw = config.DATA.WIDTH // 2
    vh = config.DATA.HEIGHT // 2
    if hasattr(dataset, 'query_diff'):
        queryset = dataset.query_diff
    else:
        queryset = dataset.query
    
    subset = []
    for qi in range(len(queryset)):
        if not isinstance(cmc_list[qi], np.ndarray):
            continue
        cmc_topk = topk - sum(cmc_list[qi][:topk]) + 1
        ap = ap_list[qi]
        if cmc_topk > -1:
            subset.append(qi)
    print('%d selected identifications in %d queries' % (len(subset), len(queryset)))

    qidvar = idvar[:len(queryset)]
    gidvar = idvar[len(queryset):]
    for i, qi in tqdm(enumerate(subset)):
        if i % 1 == 0:
            cmc_topk = topk - sum(cmc_list[qi][:topk]) + 1
            ap = ap_list[qi]
            # do query CAM
            q_path, q_pid, q_camid, q_clothid = queryset[qi]
            q_imgname = os.path.basename(q_path)[:-4]
            q_rawimg = cv2.imread(q_path)
            q_inputimg = (queryloader.dataset[qi])[0]
            # q_camimg = cam_model.forward(q_rawimg)
            q_rawimg = cv2.resize(q_rawimg, (vw, vh))
            # q_camimg = cv2.resize(q_camimg, (vw, vh))
            # cv2.putText(q_rawimg, str(round(1 - (qidvar[qi].item()) ** 0.5,2)), (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 255), 2)
            # cv2.putText(q_rawimg, str(int(q_pid)), (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 255), 2)

            vis_rawimg = np.concatenate((q_rawimg, np.zeros((vh, 20, 3), dtype=np.uint8) + 255), axis=1)
            # vis_camimg = np.concatenate((q_camimg, np.zeros((vh, 20, 3), dtype=np.uint8)), axis=1)

            # do gallery CAM for top-k results
            for k in range(topk):
                # gi = dist_rank[qi][k]
                gi = index_list[qi][k]
                g_path, g_pid, g_camid, g_clothid = dataset.gallery[gi]
                g_imgname = os.path.basename(g_path)[:-4]
                g_rawimg = cv2.imread(g_path)
                g_rawimg = cv2.resize(g_rawimg, (vw, vh))
                g_inputimg = (galleryloader.dataset[gi])[0]
                # g_camimg = cam_model.forward(g_rawimg)
                # g_camimg = cv2.resize(g_camimg, (vw, vh))
                # cv2.putText(g_rawimg, str(round(1 - (gidvar[gi].item()) ** 0.5,2)), (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 255), 2)
                # cv2.putText(g_rawimg, str(int(g_pid)), (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 128, 255), 2)

                if g_pid == q_pid:
                    cv2.rectangle(g_rawimg, (0, 0), (vw - 1, vh - 1), (69, 128, 0), 2)
                else:
                    cv2.rectangle(g_rawimg, (0, 0), (vw - 1, vh - 1), (0, 0, 255), 2)
                vis_rawimg = np.concatenate((vis_rawimg, np.zeros((vh, 5, 3), dtype=np.uint8) + 255, g_rawimg), axis=1)
                # vis_camimg = np.concatenate((vis_camimg, np.zeros((vh, 5, 3), dtype=np.uint8), g_camimg), axis=1)
            
            # save image
            output_raw = '%s.jpg' % (q_imgname)
            # output_cam = '%d_q%d_topk%d_ap%d_cam.jpg' % (qi, q_pid, int(cmc_topk), int(ap * 100))
            cv2.imwrite(os.path.join(output_folder, output_raw), vis_rawimg)
            # cv2.imwrite(os.path.join(output_folder, output_cam), vis_camimg)


def test(config, epoch, model, queryloader, galleryloader, dataset):
    logger = logging.getLogger('reid.test')
    since = time.time()
    model.eval()
    local_rank = dist.get_rank()
    # Extract features 
    if config.DATA.DATASET in VID_DATASET:
        qf, q_pids, q_camids, q_clothes_ids = extract_vid_feature(model, queryloader, 
                                                                  dataset.query_vid2clip_index,
                                                                  len(dataset.recombined_query))
        gf, g_pids, g_camids, g_clothes_ids = extract_vid_feature(model, galleryloader, 
                                                                  dataset.gallery_vid2clip_index,
                                                                  len(dataset.recombined_gallery))
    else:
        qf, q_pids, q_camids, q_clothes_ids = extract_img_feature(config, model, queryloader)
        gf, g_pids, g_camids, g_clothes_ids = extract_img_feature(config, model, galleryloader)
        # Gather samples from different GPUs
        torch.cuda.empty_cache()
        #
        if config.MODEL.DECOUPLE:
            if config.MODEL.RELIABILITY:
                qf, qidf, qclothf, qidvar = qf
                gf, gidf, gclothf, gidvar = gf
                qf, qidf, qclothf, qidvar, q_pids, q_camids, q_clothes_ids = concat_all_gather([qf, qidf, qclothf, qidvar, q_pids, q_camids, q_clothes_ids], len(dataset.query))
                gf, gidf, gclothf, gidvar, g_pids, g_camids, g_clothes_ids = concat_all_gather([gf, gidf, gclothf, gidvar, g_pids, g_camids, g_clothes_ids], len(dataset.gallery))    
            else:
                qf, qidf, qclothf = qf
                gf, gidf, gclothf = gf
                qf, qidf, qclothf, q_pids, q_camids, q_clothes_ids = concat_all_gather([qf, qidf, qclothf, q_pids, q_camids, q_clothes_ids], len(dataset.query))
                gf, gidf, gclothf, g_pids, g_camids, g_clothes_ids = concat_all_gather([gf, gidf, gclothf, g_pids, g_camids, g_clothes_ids], len(dataset.gallery))
        else:
            qf, q_pids, q_camids, q_clothes_ids = concat_all_gather([qf, q_pids, q_camids, q_clothes_ids], len(dataset.query))
            gf, g_pids, g_camids, g_clothes_ids = concat_all_gather([gf, g_pids, g_camids, g_clothes_ids], len(dataset.gallery))
    torch.cuda.empty_cache()
    time_elapsed = time.time() - since
    logger.info("Extracted features for query set, obtained {} matrix".format(qf.shape))    
    logger.info("Extracted features for gallery set, obtained {} matrix".format(gf.shape))
    logger.info('Extracting features complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    ## Original feature
    # Compute distance matrix between query and gallery
    since = time.time()
    m, n = qf.size(0), gf.size(0)
    distmat_q_all = torch.zeros((m,n))
    qf, gf = qf.cuda(), gf.cuda()
    # Cosine similarity for original feature
    for i in range(m):
        distmat_q_all[i] = (- torch.mm(qf[i:i+1], gf.t())).cpu()
    distmat_q_all = distmat_q_all.numpy()
    q_pids, q_camids, q_clothes_ids = q_pids.numpy(), q_camids.numpy(), q_clothes_ids.numpy()
    g_pids, g_camids, g_clothes_ids = g_pids.numpy(), g_camids.numpy(), g_clothes_ids.numpy()
    time_elapsed = time.time() - since
    logger.info('Distance computing in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    since = time.time()
    
    if config.DATA.DATASET =='market':
        logger.info("Computing CMC and mAP for Original feature")
        cmc, mAP, cmc_list, ap_list, index_list = evaluate(distmat_q_all, q_pids, g_pids, q_camids, g_camids)
        logger.info("Results ---------------------------------------------------")
        logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
        logger.info("-----------------------------------------------------------")
        time_elapsed = time.time() - since
        logger.info('Using {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

        return cmc[0], mAP

    logger.info("Computing CMC and mAP for Original feature")
    cmc, mAP, cmc_list, ap_list, index_list = evaluate(distmat_q_all, q_pids, g_pids, q_camids, g_camids)
    logger.info("Results ---------------------------------------------------")
    logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
    logger.info("-----------------------------------------------------------")
    time_elapsed = time.time() - since
    logger.info('Using {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    if config.DATA.DATASET not in ['last', 'deepchange', 'vcclothes_sc', 'vcclothes_cc']:
        logger.info("Computing CMC and mAP only for the same clothes setting")
        cmc, mAP, cmc_list, ap_list, index_list = evaluate_with_clothes(distmat_q_all, q_pids, g_pids, q_camids, g_camids, q_clothes_ids, g_clothes_ids, mode='SC')
        logger.info("Results ---------------------------------------------------")
        logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
        logger.info("-----------------------------------------------------------")

        logger.info("Computing CMC and mAP only for clothes-changing")
        cmc, mAP, cmc_list, ap_list, index_list = evaluate_with_clothes(distmat_q_all, q_pids, g_pids, q_camids, g_camids, q_clothes_ids, g_clothes_ids, mode='CC')
        logger.info("Results ---------------------------------------------------")
        logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
        logger.info("-----------------------------------------------------------")

    # if epoch == -1 and config.TEST.VISUALIZE:
    #     logger.info('Generating visualization and CAM for clothes changing results')
    #     if config.MODEL.RELIABILITY:
    #         id_var = torch.cat((qidvar, gidvar), dim=0)
    #         visualize(config, model, queryloader, galleryloader, dataset, id_var, distmat_q_all, cmc_list, ap_list, index_list, 10)
    
    cmc_r = cmc[0]

    
    if config.MODEL.RELIABILITY:
        idrel = 1.0 - torch.cat((qidvar, gidvar), dim=0).cpu().numpy()
    # Decoupled feature re-ranking


    return cmc_r, mAP


def get_tsne(config, model, trainloader, queryloader_diff, galleryloader, dataset, c_classifier = None, onlytrain = False, savename = None):
    print('test')
    global paths
    get_neg = False
    dim=2
    # pids = torch.tensor([])
    # clothes_ids = torch.tensor([])
    # # for batch_idx, (imgs, batch_pids, batch_camids, batch_clothes_ids, *mask) in enumerate(trainloader):
    # #     pids = torch.cat((pids, batch_pids.cpu()), dim=0)
    # #     clothes_ids = torch.cat((clothes_ids, batch_clothes_ids.cpu()), dim=0)

    if get_neg == False:
        if not onlytrain:
            gf, g_pids, g_camids, g_clothes_ids = extract_img_feature(config, model, galleryloader, c_classifier, get_neg=get_neg)
            qdf, qd_pids, qd_camids, qd_clothes_ids = extract_img_feature(config, model, queryloader_diff, c_classifier, get_neg=get_neg)
            if os.path.basename(dataset.dataset_dir) != "prcc":
                g_camids = g_clothes_ids
                qd_camids = qd_clothes_ids
            tsne(torch.cat((qdf, gf), dim=0).detach().cpu().numpy(), None, torch.cat((qd_pids, g_pids), dim=0).cpu().numpy(), torch.cat((qd_camids, g_camids), dim=0).cpu().numpy(), dataset = dataset, mode = 'test', path = config.OUTPUT, no_clothes = True, dim=dim, savename = savename, paths = paths)
        print('train')
        tf, t_pids, t_camids, t_clothes_ids = extract_img_feature(config, model, trainloader, c_classifier, get_neg=get_neg)
        if os.path.basename(dataset.dataset_dir) != "prcc":
            t_camids = t_clothes_ids 
        # t_neg = torch.tensor([])
        tsne(tf.detach().cpu().numpy(), None, t_pids.cpu().numpy(), t_camids.cpu().numpy(), dataset = dataset, mode = 'train', path = config.OUTPUT, no_clothes = True, dim=dim, savename = savename, paths = paths)
    else:
        gf, g_pids, g_camids, g_clothes_ids, g_neg = extract_img_feature(config, model, galleryloader, c_classifier, get_neg=get_neg)
        qdf, qd_pids, qd_camids, qd_clothes_ids, q_neg = extract_img_feature(config, model, queryloader_diff, c_classifier, get_neg=get_neg)

        tsne(torch.cat((qdf, gf), dim=0).detach().cpu().numpy(), torch.cat((q_neg, g_neg), dim=0).detach().cpu().numpy(), torch.cat((qd_pids, g_pids), dim=0).cpu().numpy(), torch.cat((qd_camids, g_camids), dim=0).cpu().numpy(), dataset = dataset, mode = 'test', path = config.OUTPUT, dim=dim)
        
        tf, t_pids, t_camids, t_clothes_ids, t_neg = extract_img_feature(config, model, trainloader, c_classifier, get_neg=get_neg)
        
        tsne(tf.detach().cpu().numpy(), t_neg.detach().cpu().numpy(), t_pids.cpu().numpy(), t_camids.cpu().numpy(), dataset = dataset, mode = 'train', path = config.OUTPUT, dim=dim)

def get_dist_hist_per_id(config, model, trainloader, queryloader_diff, galleryloader, dataset, c_classifier = None, type = 'best'):
    s_time = time.time()
    print('test')
    get_neg = False
    gf, g_pids, g_camids, g_clothes_ids = extract_img_feature(config, model, galleryloader, c_classifier, get_neg=get_neg)
    qdf, qd_pids, qd_camids, qd_clothes_ids = extract_img_feature(config, model, queryloader_diff, c_classifier, get_neg=get_neg)

        
    gqd_f, gqd_pids, gqd_camids, gqd_clothes_ids  = torch.cat((qdf, gf), dim=0).cuda(), torch.cat((qd_pids, g_pids), dim=0).cuda(), torch.cat((qd_camids, g_camids), dim=0).cuda(), torch.cat((qd_clothes_ids, g_clothes_ids),dim=0).cuda() 
    gqd_camids = gqd_clothes_ids
    print('feature extracted')
    
    idmap = gqd_pids.unsqueeze(0) == gqd_pids.unsqueeze(1)
    clothesmap = gqd_camids.unsqueeze(0) == gqd_camids.unsqueeze(1)
    distmap = torch.mm(gqd_f, gqd_f.t())
    idmap.fill_diagonal_(0)
    clothesmap.fill_diagonal_(0)
    distmap.fill_diagonal_(0)
    ids= torch.unique(g_pids)
    for j, i in enumerate(ids):
        if not os.path.exists(os.path.join(config.OUTPUT,'histogram_{}'.format(type))):
            os.makedirs(os.path.join(config.OUTPUT,'histogram_{}'.format(type)))
        i_where = gqd_pids == i 
        list_id_diff = distmap[i_where][~idmap[i_where]].tolist()
        list_id_same_cl_diff = distmap[i_where][(idmap[i_where] & ~ clothesmap[i_where])].cpu().flatten().tolist()
        list_id_same_cl_same = distmap[i_where][(idmap[i_where] & clothesmap[i_where])].cpu().flatten().tolist()

        # print('plot')
        plt.figure(figsize=(10, 6))
        plt.hist(list_id_diff, bins=30, alpha = 0.5, color = "orange", label = "diff_id")
        # print('1')
        plt.hist(list_id_same_cl_diff, bins=30, alpha = 0.5, color = "blue",label = "same_id_diff_cl")
        # print('2')
        plt.hist(list_id_same_cl_same, bins=30, alpha = 0.5, color = "green", label = "same_id_same_cl")
        plt.yscale('log')
        plt.title("Histogram of Test Data")
        plt.xlabel("Distance")
        plt.ylabel("Rate")
        plt.legend()
        plt.savefig(os.path.join(config.OUTPUT, 'histogram_{}/test_{}.jpg'.format(type, j)))
        plt.close()
    print(time.time()-s_time)
    print('train')
    tf, t_pids, t_camids, t_clothes_ids = extract_img_feature(config, model, trainloader, c_classifier, get_neg=get_neg)
    t_camids = t_clothes_ids
    idmap = t_pids.unsqueeze(0) == t_pids.unsqueeze(1)
    clothesmap = t_camids.unsqueeze(0) == t_camids.unsqueeze(1)
    distmap = torch.mm(tf, tf.t())
    idmap.fill_diagonal_(0)
    clothesmap.fill_diagonal_(0)
    distmap.fill_diagonal_(0)
    ids= torch.unique(t_pids)
    print('feature extracted')
    for j, i in enumerate(ids):
        i_where = t_pids == i 
        list_id_diff = distmap[i_where][~idmap[i_where]].tolist()
        list_id_same_cl_diff = distmap[i_where][(idmap[i_where] & ~ clothesmap[i_where])].cpu().flatten().tolist()
        list_id_same_cl_same = distmap[i_where][(idmap[i_where] & clothesmap[i_where])].cpu().flatten().tolist()

        # print('plot')
        plt.figure(figsize=(10, 6))
        plt.hist(list_id_diff, bins=30, alpha = 0.5, color = "orange", label = "diff_id")
        # print('1')
        plt.hist(list_id_same_cl_diff, bins=30, alpha = 0.5, color = "blue",label = "same_id_diff_cl")
        # print('2')
        plt.hist(list_id_same_cl_same, bins=30, alpha = 0.5, color = "green", label = "same_id_same_cl")
        plt.yscale('log')
        plt.title("Histogram of Train Data")
        plt.xlabel("Distance")
        plt.ylabel("Rate")
        plt.legend()
        plt.savefig(os.path.join(config.OUTPUT, 'histogram_{}/train{}.jpg'.format(type, j)))
        plt.close()
    print(time.time()-s_time)

def get_dist_hist(config, model, trainloader, queryloader_diff, galleryloader, dataset, c_classifier = None, type = 'best'):
    s_time = time.time()
    print('test')
    get_neg = False
    gf, g_pids, g_camids, g_clothes_ids = extract_img_feature(config, model, galleryloader, c_classifier, get_neg=get_neg)
    qdf, qd_pids, qd_camids, qd_clothes_ids = extract_img_feature(config, model, queryloader_diff, c_classifier, get_neg=get_neg)

    gqd_f, gqd_pids, gqd_camids, gqd_clothes_ids  = torch.cat((qdf, gf), dim=0).cuda(), torch.cat((qd_pids, g_pids), dim=0).cuda(), torch.cat((qd_camids, g_camids), dim=0).cuda(), torch.cat((qd_clothes_ids, g_clothes_ids),dim=0).cuda() 
    gqd_camids = gqd_clothes_ids
    print('feature extracted')
    idmap = torch.triu(gqd_pids.unsqueeze(0) == gqd_pids.unsqueeze(1), diagonal=1)
    clothesmap = torch.triu(gqd_camids.unsqueeze(0) == gqd_camids.unsqueeze(1), diagonal=1)
    distmap = torch.triu(torch.mm(gqd_f, gqd_f.t()), diagonal=1)
    list_id_diff = distmap[~idmap].tolist()
    list_id_same_cl_diff = distmap[(idmap & ~ clothesmap)].cpu().flatten().tolist()
    list_id_same_cl_same = distmap[(idmap & clothesmap)].cpu().flatten().tolist()

    print('plot')
    plt.figure(figsize=(10, 6))
    plt.hist(list_id_diff, bins=30, alpha = 0.5, color = "orange", label = "diff_id")
    print('1')
    plt.hist(list_id_same_cl_diff, bins=30, alpha = 0.5, color = "blue",label = "same_id_diff_cl")
    print('2')
    plt.hist(list_id_same_cl_same, bins=30, alpha = 0.5, color = "green", label = "same_id_same_cl")
    plt.yscale('log')
    plt.title("Histogram of Test Data")
    plt.xlabel("Distance")
    plt.ylabel("Rate")
    plt.legend()
    plt.savefig(os.path.join(config.OUTPUT, 'dist_histogram_test_{}.jpg'.format(type)))
    plt.close()
    print(time.time()-s_time)
    print('train')
    tf, t_pids, t_camids, t_clothes_ids = extract_img_feature(config, model, trainloader, c_classifier, get_neg=get_neg)
    t_camids = t_clothes_ids
    print('feature extracted')
    idmap = torch.triu(t_pids.unsqueeze(0) == t_pids.unsqueeze(1), diagonal=1)
    clothesmap = torch.triu(t_camids.unsqueeze(0) == t_camids.unsqueeze(1), diagonal=1)
    distmap = torch.triu(torch.mm(tf, tf.t()), diagonal=1)
    list_id_diff = distmap[~idmap].tolist()
    list_id_same_cl_diff = distmap[(idmap & ~ clothesmap)].cpu().flatten().tolist()
    list_id_same_cl_same = distmap[(idmap & clothesmap)].cpu().flatten().tolist()

    print('plot')
    plt.figure(figsize=(10, 6))
    plt.hist(list_id_diff, bins=30, alpha = 0.5, color = "orange", label = "diff_id")
    print('1')
    plt.hist(list_id_same_cl_diff, bins=30, alpha = 0.5, color = "blue",label = "same_id_diff_cl")
    print('2')
    plt.hist(list_id_same_cl_same, bins=30, alpha = 0.5, color = "green", label = "same_id_same_cl")
    plt.yscale('log')
    plt.title("Histogram of Train Data")
    plt.xlabel("Distance")
    plt.ylabel("Rate")
    plt.legend()
    plt.savefig(os.path.join(config.OUTPUT, 'dist_histogram_train_{}.jpg'.format(type)))
    plt.close()
    print(time.time()-s_time)


@torch.no_grad()
def countmap_maxpool(config, model, dataloader):
    model.train()
    if not os.path.exists(os.path.join(config.OUTPUT,'visualize_countmap_maxpool')):
                os.makedirs(os.path.join(config.OUTPUT,'visualize_countmap_maxpool'))
    for batch_idx, (imgs, batch_pids, batch_camids, batch_clothes_ids, *mask) in enumerate(dataloader):
        if batch_idx>=3: continue
        # flip_imgs = torch.flip(imgs, [3])
        imgs = imgs.cuda()
        features =  model(imgs)
        s = features.shape
        max_pos = (features.view(s[0], s[1], -1)).max(dim=2)[1]
        for i in tqdm(range(len(imgs))):
            count = torch.zeros([24, 12])
            for j in max_pos[i]:
                count[j//s[3]][j%s[3]]+=1
            countmap = count.cpu().numpy()
            countmap_resized = np.uint8(cv2.resize(255*(countmap)/countmap.max(), (192, 384)))
            pos_heatmap = cv2.applyColorMap(countmap_resized, cv2.COLORMAP_JET)
            pos_heatmap = cv2.cvtColor(pos_heatmap, cv2.COLOR_BGR2RGB)

            img = imgs[i].permute(1, 2, 0).cpu().mul_(torch.tensor([0.229, 0.224, 0.225])).add_(torch.tensor(([0.485, 0.456, 0.406]))).numpy()
            img = (img * 255).astype(np.uint8)
            pos_overlay = cv2.addWeighted(img, 0.7, pos_heatmap, 0.3, 0)
            fig, axs = plt.subplots()
            plt.imshow(pos_overlay)
            plt.savefig(os.path.join(config.OUTPUT,'visualize_countmap_maxpool/id{}_{}.png'.format( batch_pids[i], i)))
            plt.close()

@torch.no_grad()
def show_activation(config, model, dataloader):
    model.train()
    for batch_idx, (imgs, batch_pids, batch_camids, batch_clothes_ids, *mask) in enumerate(dataloader):
        if batch_idx>=3: continue
        flip_imgs = torch.flip(imgs, [3])
        imgs, flip_imgs = imgs.cuda(), flip_imgs.cuda()

        if config.TRAIN.SELFATTN or config.TRAIN.POSNEGSELFATTN:
            # pos_features, neg_features, *f_bef = model(imgs, selfattn = True)
            pos_features, neg_features, *f_bef = model(imgs, selfattn = True)
        else:
            pos_features, neg_features, *f_bef = model(imgs)


        # batch_features = model(imgs)
        # batch_features_flip = model(flip_imgs)

        # print(f_bef[1].max(), f_bef[1].min())
        print((f_bef[0] - f_bef[1]).max(), (f_bef[0] - f_bef[1]).min())
        print(((f_bef[1])).max(), ((f_bef[1])).min())
        print(pos_features.max(), pos_features.min())
        # print((pos_features-f_bef[0]).max(), (pos_features-f_bef[0]).min())
        print(neg_features.max(), neg_features.min())
        # print((neg_features-f_bef[0]).max(), (neg_features-f_bef[0]).min())
        for p in range(1): 
            # if p==0: continue  
            if not os.path.exists(os.path.join(config.OUTPUT,'visualize_train_ep20_{}'.format(p+1))):
                os.makedirs(os.path.join(config.OUTPUT,'visualize_train_ep20_{}'.format(p+1)))
            for i in tqdm(range(imgs.shape[0])):
                    # 1. 이미지와 feature map 가져오기
                    img = imgs[i].permute(1, 2, 0).cpu().mul_(torch.tensor([0.229, 0.224, 0.225])).add_(torch.tensor(([0.485, 0.456, 0.406]))).numpy()  # (256, 128, 3)으로 변환
                    img = (img * 255).astype(np.uint8)  # 이미지를 0-255 범위로 변환
                    c_img = imgs[(i//2)*2+1-i%2].permute(1, 2, 0).cpu().mul_(torch.tensor([0.229, 0.224, 0.225])).add_(torch.tensor(([0.485, 0.456, 0.406]))).numpy()  # (256, 128, 3)으로 변환
                    c_img = (c_img * 255).astype(np.uint8)  # 이미지를 0-255 범위로 변환
                    
                    feature_map = (f_bef[1][i]**(p+1)).mean(dim=0).unsqueeze(-1).repeat(1, 1, 3)
                    # feature_map = (f_bef[0][i]**(p+1))[j].unsqueeze(-1).repeat(1, 1, 3)
                    feature_map = (feature_map-feature_map.min())*254/(feature_map.max()-feature_map.min())
                    feature_map = feature_map.cpu().numpy()
                    feature_map_resized = np.uint8(cv2.resize(feature_map, (192, 384)))  #
                    heatmap = cv2.applyColorMap(feature_map_resized, cv2.COLORMAP_JET) 
                    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                    overlay = cv2.addWeighted(img, 0.7, heatmap, 0.3, 0)

                    pos_feature_map = ((pos_features[i])**(p+1)).mean(dim=0).unsqueeze(-1).repeat(1, 1, 3)
                    # pos_feature_map = ((pos_features[i])**(p+1))[j].unsqueeze(-1).repeat(1, 1, 3)
                    pos_feature_map = (pos_feature_map-pos_feature_map.min())*254/(pos_feature_map.max()-pos_feature_map.min())
                    pos_feature_map = pos_feature_map.cpu().numpy()
                    pos_feature_map_resized = np.uint8(cv2.resize(pos_feature_map, (192, 384)))  #
                    pos_heatmap = cv2.applyColorMap(pos_feature_map_resized, cv2.COLORMAP_JET) 
                    pos_heatmap = cv2.cvtColor(pos_heatmap, cv2.COLOR_BGR2RGB)
                    pos_overlay = cv2.addWeighted(img, 0.7, pos_heatmap, 0.3, 0)
                    
                    neg_feature_map = ((f_bef[0][i])**(p+1)).mean(dim=0).unsqueeze(-1).repeat(1, 1, 3)
                    neg_feature_map = (neg_feature_map-neg_feature_map.min())*254/(neg_feature_map.max()-neg_feature_map.min())
                    neg_feature_map = neg_feature_map.cpu().numpy()
                    neg_feature_map_resized = np.uint8(cv2.resize(neg_feature_map, (192, 384)))
                    neg_heatmap = cv2.applyColorMap(neg_feature_map_resized, cv2.COLORMAP_JET)  
                    neg_heatmap = cv2.cvtColor(neg_heatmap, cv2.COLOR_BGR2RGB)
                    neg_overlay = cv2.addWeighted(img, 0.7, neg_heatmap, 0.3, 0)
                    
                    d_pos_feature_map = (((f_bef[0][i]-f_bef[1][i]))**(p+1)).mean(dim=0).unsqueeze(-1).repeat(1, 1, 3)
                    d_pos_feature_map = (d_pos_feature_map-d_pos_feature_map.min())*254/(d_pos_feature_map.max()-d_pos_feature_map.min())
                    d_pos_feature_map = d_pos_feature_map.cpu().numpy()
                    d_pos_feature_map_resized = np.uint8(cv2.resize(d_pos_feature_map, (192, 384)))  #
                    d_pos_heatmap = cv2.applyColorMap(d_pos_feature_map_resized, cv2.COLORMAP_JET) 
                    d_pos_heatmap = cv2.cvtColor(d_pos_heatmap, cv2.COLOR_BGR2RGB)
                    d_pos_overlay = cv2.addWeighted(img, 0.7, d_pos_heatmap, 0.3, 0)
                    
                    d_neg_feature_map = ((neg_features[i])**(p+1)).mean(dim=0).unsqueeze(-1).repeat(1, 1, 3)
                    d_neg_feature_map = (d_neg_feature_map-d_neg_feature_map.min())*254/(d_neg_feature_map.max()-d_neg_feature_map.min())
                    d_neg_feature_map = d_neg_feature_map.cpu().numpy()
                    d_neg_feature_map_resized = np.uint8(cv2.resize(d_neg_feature_map, (192, 384)))
                    d_neg_heatmap = cv2.applyColorMap(d_neg_feature_map_resized, cv2.COLORMAP_JET)  
                    d_neg_heatmap = cv2.cvtColor(d_neg_heatmap, cv2.COLOR_BGR2RGB)
                    d_neg_overlay = cv2.addWeighted(img, 0.7, d_neg_heatmap, 0.3, 0)
                    # 5. 결과를 저장 (BGR에서 RGB로 변환 후 저장)

                    fig, axs = plt.subplots(1, 7, figsize=(35, 10))
                    axs[0].imshow(img)
                    axs[0].set_title("orig")
                    axs[0].axis('off')
                    axs[1].imshow(c_img)
                    axs[1].set_title("orig")
                    axs[1].axis('off')

                    axs[2].imshow(overlay)
                    axs[2].set_title("Before")
                    axs[2].axis('off')

                    axs[3].imshow(pos_overlay)
                    axs[3].set_title("Self Attention")
                    axs[3].axis('off')

                    axs[4].imshow(d_pos_overlay)
                    axs[4].set_title("Cross Attention")
                    axs[4].axis('off')

                    axs[5].imshow(neg_overlay)
                    axs[5].set_title("After_cross")
                    axs[5].axis('off')

                    axs[6].imshow(d_neg_overlay)
                    axs[6].set_title("After_self")
                    axs[6].axis('off')


                    plt.savefig(os.path.join(config.OUTPUT,'visualize_train_ep20_{}/id{}_{}.png'.format(p+1, batch_pids[i], i)))
                    plt.close()
def test_prcc(config, epoch, model, queryloader_same, queryloader_diff, galleryloader, dataset, c_classifier = None):
    logger = logging.getLogger('reid.test')
    since = time.time()
    model.eval()
    # Extract features for query set
    qsf, qs_pids, qs_camids, qs_clothes_ids = extract_img_feature(config, model, queryloader_same, c_classifier)
    qdf, qd_pids, qd_camids, qd_clothes_ids = extract_img_feature(config, model, queryloader_diff, c_classifier)
    # Extract features for gallery set
    gf, g_pids, g_camids, g_clothes_ids = extract_img_feature(config, model, galleryloader, c_classifier)
    # Gather samples from different GPUs
    torch.cuda.empty_cache()

    qsf, qs_pids, qs_camids, qs_clothes_ids = concat_all_gather([qsf, qs_pids, qs_camids, qs_clothes_ids], len(dataset.query_same))
    qdf, qd_pids, qd_camids, qd_clothes_ids = concat_all_gather([qdf, qd_pids, qd_camids, qd_clothes_ids], len(dataset.query_diff))
    gf, g_pids, g_camids, g_clothes_ids = concat_all_gather([gf, g_pids, g_camids, g_clothes_ids], len(dataset.gallery))
    time_elapsed = time.time() - since
    
    logger.info("Extracted features for query set (with same clothes), obtained {} matrix".format(qsf.shape))
    logger.info("Extracted features for query set (with different clothes), obtained {} matrix".format(qdf.shape))
    logger.info("Extracted features for gallery set, obtained {} matrix".format(gf.shape))
    logger.info('Extracting features complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    ## Original Feature
    # Compute distance matrix between query and gallery
    m, n, k = qsf.size(0), qdf.size(0), gf.size(0)
    distmat_same = torch.zeros((m, k))
    distmat_diff = torch.zeros((n, k))
    qsf, qdf, gf = qsf.cuda(), qdf.cuda(), gf.cuda()
    # Cosine similarity
    for i in range(m):
        distmat_same[i] = (- torch.mm(qsf[i:i+1], gf.t())).cpu()
    for i in range(n):
        distmat_diff[i] = (- torch.mm(qdf[i:i+1], gf.t())).cpu()
    distmat_same = distmat_same.numpy()
    distmat_diff = distmat_diff.numpy()
    qs_pids, qs_camids, qs_clothes_ids = qs_pids.numpy(), qs_camids.numpy(), qs_clothes_ids.numpy()
    qd_pids, qd_camids, qd_clothes_ids = qd_pids.numpy(), qd_camids.numpy(), qd_clothes_ids.numpy()
    g_pids, g_camids, g_clothes_ids = g_pids.numpy(), g_camids.numpy(), g_clothes_ids.numpy()

    logger.info("Computing CMC and mAP for Original feature")
    logger.info("Computing CMC and mAP for the same clothes setting")
    cmc, mAP, cmc_list, ap_list, index_list = evaluate(distmat_same, qs_pids, g_pids, qs_camids, g_camids)
    logger.info("Results ---------------------------------------------------")
    logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
    logger.info("-----------------------------------------------------------")

    logger.info("Computing CMC and mAP only for clothes changing")
    cmc, mAP, cmc_list, ap_list, index_list = evaluate(distmat_diff, qd_pids, g_pids, qd_camids, g_camids)
    logger.info("Results ---------------------------------------------------")
    logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
    logger.info("-----------------------------------------------------------")
    
    if epoch == -1 and config.TEST.VISUALIZE:
        logger.info('Generating visualization and CAM for clothes changing results')
        visualize(config, model, queryloader_diff, galleryloader, dataset, distmat_diff, cmc_list, ap_list, index_list, 10)
    
    cmc_r = cmc[0]
    bestmAP = mAP

    return cmc_r, mAP

@torch.no_grad()
def extract_img_feature_dual(config, model_irrel, model_rel , dataloader, clothes_classifier = None, get_neg = False):
    global paths
    features, id_features, cloth_features, id_vars, pids, camids, clothes_ids = [], [], [], [], torch.tensor([]), torch.tensor([]), torch.tensor([])
    n_features = []
    for batch_idx, (imgs, batch_pids, batch_camids, batch_clothes_ids, *mask) in enumerate(dataloader):
        flip_imgs = torch.flip(imgs, [3])
        imgs, flip_imgs = imgs.cuda(), flip_imgs.cuda()

        batch_features_irrel = model_irrel(imgs)
        batch_features_flip_irrel = model_irrel(flip_imgs)

        batch_features_irrel += batch_features_flip_irrel
        
        batch_features_rel = model_rel(imgs)
        batch_features_flip_rel = model_rel(flip_imgs)

        batch_features_rel += batch_features_flip_rel
        batch_features = F.normalize(torch.cat((batch_features_irrel, batch_features_rel), dim=1), p=2, dim=1)
        features.append(batch_features.cpu())

        pids = torch.cat((pids, batch_pids.cpu()), dim=0)
        camids = torch.cat((camids, batch_camids.cpu()), dim=0)
        clothes_ids = torch.cat((clothes_ids, batch_clothes_ids.cpu()), dim=0)
    features = torch.cat(features, 0)

    return features, pids, camids, clothes_ids
def test_dual(config, epoch, model_irrel, model_rel, queryloader, galleryloader, dataset):
    logger = logging.getLogger('reid.test')
    since = time.time()
    model_rel.eval()
    model_irrel.eval()
    local_rank = dist.get_rank()
    # Extract features 

    qf, q_pids, q_camids, q_clothes_ids = extract_img_feature_dual(config, model_irrel, model_rel, queryloader)
    gf, g_pids, g_camids, g_clothes_ids = extract_img_feature_dual(config, model_irrel, model_rel, galleryloader)
    # Gather samples from different GPUs
    torch.cuda.empty_cache()

    qf, q_pids, q_camids, q_clothes_ids = concat_all_gather([qf, q_pids, q_camids, q_clothes_ids], len(dataset.query))
    gf, g_pids, g_camids, g_clothes_ids = concat_all_gather([gf, g_pids, g_camids, g_clothes_ids], len(dataset.gallery))
    torch.cuda.empty_cache()
    time_elapsed = time.time() - since
    logger.info("Extracted features for query set, obtained {} matrix".format(qf.shape))    
    logger.info("Extracted features for gallery set, obtained {} matrix".format(gf.shape))
    logger.info('Extracting features complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    ## Original feature
    # Compute distance matrix between query and gallery
    since = time.time()
    m, n = qf.size(0), gf.size(0)
    distmat_q_all = torch.zeros((m,n))
    qf, gf = qf.cuda(), gf.cuda()
    # Cosine similarity for original feature
    for i in range(m):
        distmat_q_all[i] = (- torch.mm(qf[i:i+1], gf.t())).cpu()
    distmat_q_all = distmat_q_all.numpy()
    q_pids, q_camids, q_clothes_ids = q_pids.numpy(), q_camids.numpy(), q_clothes_ids.numpy()
    g_pids, g_camids, g_clothes_ids = g_pids.numpy(), g_camids.numpy(), g_clothes_ids.numpy()
    time_elapsed = time.time() - since
    logger.info('Distance computing in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    since = time.time()
    
    if config.DATA.DATASET =='market':
        logger.info("Computing CMC and mAP for Original feature")
        cmc, mAP, cmc_list, ap_list, index_list = evaluate(distmat_q_all, q_pids, g_pids, q_camids, g_camids)
        logger.info("Results ---------------------------------------------------")
        logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
        logger.info("-----------------------------------------------------------")
        time_elapsed = time.time() - since
        logger.info('Using {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

        return cmc[0], mAP

    logger.info("Computing CMC and mAP for Original feature")
    cmc, mAP, cmc_list, ap_list, index_list = evaluate(distmat_q_all, q_pids, g_pids, q_camids, g_camids)
    logger.info("Results ---------------------------------------------------")
    logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
    logger.info("-----------------------------------------------------------")
    time_elapsed = time.time() - since
    logger.info('Using {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    if config.DATA.DATASET not in ['last', 'deepchange', 'vcclothes_sc', 'vcclothes_cc']:
        logger.info("Computing CMC and mAP only for the same clothes setting")
        cmc, mAP, cmc_list, ap_list, index_list = evaluate_with_clothes(distmat_q_all, q_pids, g_pids, q_camids, g_camids, q_clothes_ids, g_clothes_ids, mode='SC')
        logger.info("Results ---------------------------------------------------")
        logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
        logger.info("-----------------------------------------------------------")

        logger.info("Computing CMC and mAP only for clothes-changing")
        cmc, mAP, cmc_list, ap_list, index_list = evaluate_with_clothes(distmat_q_all, q_pids, g_pids, q_camids, g_camids, q_clothes_ids, g_clothes_ids, mode='CC')
        logger.info("Results ---------------------------------------------------")
        logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
        logger.info("-----------------------------------------------------------")

    # if epoch == -1 and config.TEST.VISUALIZE:
    #     logger.info('Generating visualization and CAM for clothes changing results')
    #     if config.MODEL.RELIABILITY:
    #         id_var = torch.cat((qidvar, gidvar), dim=0)
    #         visualize(config, model, queryloader, galleryloader, dataset, id_var, distmat_q_all, cmc_list, ap_list, index_list, 10)
    
    cmc_r = cmc[0]
    return cmc_r, mAP

def test_prcc_dual(config, epoch, model_irrel, model_rel, queryloader_same, queryloader_diff, galleryloader, dataset, c_classifier = None):
    logger = logging.getLogger('reid.test')
    since = time.time()
    model_irrel.eval()
    model_rel.eval()
    # Extract features for query set
    qsf, qs_pids, qs_camids, qs_clothes_ids = extract_img_feature_dual(config, model_irrel, model_rel, queryloader_same, c_classifier)
    qdf, qd_pids, qd_camids, qd_clothes_ids = extract_img_feature_dual(config, model_irrel, model_rel, queryloader_diff, c_classifier)
    # Extract features for gallery set
    gf, g_pids, g_camids, g_clothes_ids = extract_img_feature_dual(config, model_irrel, model_rel, galleryloader, c_classifier)
    # Gather samples from different GPUs
    torch.cuda.empty_cache()

    qsf, qs_pids, qs_camids, qs_clothes_ids = concat_all_gather([qsf, qs_pids, qs_camids, qs_clothes_ids], len(dataset.query_same))
    qdf, qd_pids, qd_camids, qd_clothes_ids = concat_all_gather([qdf, qd_pids, qd_camids, qd_clothes_ids], len(dataset.query_diff))
    gf, g_pids, g_camids, g_clothes_ids = concat_all_gather([gf, g_pids, g_camids, g_clothes_ids], len(dataset.gallery))
    time_elapsed = time.time() - since
    
    logger.info("Extracted features for query set (with same clothes), obtained {} matrix".format(qsf.shape))
    logger.info("Extracted features for query set (with different clothes), obtained {} matrix".format(qdf.shape))
    logger.info("Extracted features for gallery set, obtained {} matrix".format(gf.shape))
    logger.info('Extracting features complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    ## Original Feature
    # Compute distance matrix between query and gallery
    m, n, k = qsf.size(0), qdf.size(0), gf.size(0)
    distmat_same = torch.zeros((m, k))
    distmat_diff = torch.zeros((n, k))
    qsf, qdf, gf = qsf.cuda(), qdf.cuda(), gf.cuda()
    # Cosine similarity
    for i in range(m):
        distmat_same[i] = (- torch.mm(qsf[i:i+1], gf.t())).cpu()
    for i in range(n):
        distmat_diff[i] = (- torch.mm(qdf[i:i+1], gf.t())).cpu()
    distmat_same = distmat_same.numpy()
    distmat_diff = distmat_diff.numpy()
    qs_pids, qs_camids, qs_clothes_ids = qs_pids.numpy(), qs_camids.numpy(), qs_clothes_ids.numpy()
    qd_pids, qd_camids, qd_clothes_ids = qd_pids.numpy(), qd_camids.numpy(), qd_clothes_ids.numpy()
    g_pids, g_camids, g_clothes_ids = g_pids.numpy(), g_camids.numpy(), g_clothes_ids.numpy()

    logger.info("Computing CMC and mAP for Original feature")
    logger.info("Computing CMC and mAP for the same clothes setting")
    cmc, mAP, cmc_list, ap_list, index_list = evaluate(distmat_same, qs_pids, g_pids, qs_camids, g_camids)
    logger.info("Results ---------------------------------------------------")
    logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
    logger.info("-----------------------------------------------------------")

    logger.info("Computing CMC and mAP only for clothes changing")
    cmc, mAP, cmc_list, ap_list, index_list = evaluate(distmat_diff, qd_pids, g_pids, qd_camids, g_camids)
    logger.info("Results ---------------------------------------------------")
    logger.info('top1:{:.1%} top5:{:.1%} top10:{:.1%} top20:{:.1%} mAP:{:.1%}'.format(cmc[0], cmc[4], cmc[9], cmc[19], mAP))
    logger.info("-----------------------------------------------------------")
    
    if epoch == -1 and config.TEST.VISUALIZE:
        logger.info('Generating visualization and CAM for clothes changing results')
        visualize(config, model, queryloader_diff, galleryloader, dataset, distmat_diff, cmc_list, ap_list, index_list, 10)
    
    cmc_r = cmc[0]
    bestmAP = mAP

    return cmc_r, mAP

