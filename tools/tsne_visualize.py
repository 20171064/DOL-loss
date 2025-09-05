import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import random
import cv2
import os.path as osp
import torch.nn.functional as F
import os
from PIL import Image
import umap
t_model = None
def knnsearch(qf, gf, k=100):
    assert k <= gf.shape[0]
    dist = np.linalg.norm(gf - qf, ord=2, axis=1, keepdims=False)
    topk = np.argsort(dist)[:k].tolist()
    return topk

def plot(qdata, gdata, knndata, figname):
    pointsize = 3
    fontsize = 2
    plt.figure()
    qx, qy, q_seq, q_id, q_clothid, q_imgpath = qdata
    gx, gy, g_seq, g_id, g_clothid, g_imgpath = gdata
    knnx, knny, knn_seq, knn_id, knn_clothid, knn_imgpath = knndata
    g_seq = list(map(str, g_seq))
    knn_seq = list(map(str, knn_seq))
    knn_posid = [i for i, x in enumerate(knn_id) if x == q_id[0]]
    knn_negid = [i for i, x in enumerate(knn_id) if x != q_id[0]]
    knn_color = []
    for i in range(len(knn_clothid)):
        if knn_id[i] != q_id[0]:
            color = 'grey'
        else:
            color = 'g' if knn_clothid[i] == q_clothid[0] else 'r'
        knn_color.append(color)
    g_color = ['g' if i == q_clothid[0] else 'r' for i in g_clothid]

    # gallery
    for i in range(len(gx)):
        plt.scatter(gx[i], gy[i], s=pointsize, c=g_color[i], marker='o')
        plt.text(gx[i], gy[i], g_seq[i], fontsize=fontsize)

    # knn
    for i in knn_posid:
        plt.scatter(knnx[i], knny[i], s=pointsize, c=knn_color[i], marker='o')
        plt.text(knnx[i], knny[i], knn_seq[i], fontsize=fontsize)
    for i in knn_negid:
        plt.scatter(knnx[i], knny[i], s=pointsize, c=knn_color[i], marker='^')
        plt.text(knnx[i], knny[i], knn_seq[i], fontsize=fontsize)
    
    # query
    for i in range(len(qx)):
        plt.scatter(qx[i], qy[i], s=pointsize, c='b', marker='o')
        # plt.text(qx[i], qy[i], q_seq[i], fontsize=fontsize, color=(1.0, 0.0, 0.0))

    plt.savefig(figname, dpi=1000, bbox_inches='tight')

def tsne_neighbor(qf, gf, qidf, gidf, qclothf, gclothf, q_pids, g_pids, q_clothids, g_clothids, dataset, plot_id):
    '''
        qf, qidf, qclothf: numpy ndarray, N_q * d
        gf, gidf, gclothf: numpy ndarray, N_g * d
        q_pids, q_clothids: N_q * 1
        g_pids, g_clothids: N_g * 1
    '''
    queryset = dataset.query
    galleryset = dataset.gallery
    qnum, gnum = qf.shape[0], gf.shape[0]

    ## do t-SNE
    model_tsne = TSNE(n_components=2, init='pca')
    idf_t = model_tsne.fit_transform(np.concatenate((qidf, gidf), axis=0))
    qidf_t = idf_t[:qnum]
    gidf_t = idf_t[qnum:]
    clothf_t = model_tsne.fit_transform(np.concatenate((qclothf, gclothf), axis=0))
    qclothf_t = clothf_t[:qnum]
    gclothf_t = clothf_t[qnum:]

    ## select query sample for plotting
    qidx = []
    qidy = []
    qclothx = []
    qclothy = []
    qi_list = []
    for i, q_pid in enumerate(q_pids):
        if q_pid == plot_id:
            qi_list.append(i)
    for i, qi in enumerate(qi_list):
        print('%d: %s' % (i, queryset[qi][0]), end='\n')
    # qi = random.choice(qi_list)
    qi = qi_list[2]
    qidx.append(qidf_t[qi][0])
    qidy.append(qidf_t[qi][1])
    qclothx.append(qclothf_t[qi][0])
    qclothy.append(qclothf_t[qi][1])
    q_seq = [qi]
    q_id = [plot_id]
    q_clothid = [q_clothids[qi]]
    q_imgpath = [queryset[qi][0]]

    ## select gallery samples
    gidx = []
    gidy = []
    gclothx = []
    gclothy = []
    g_seq = []
    g_id = []
    g_clothid = []
    g_imgpath = []
    for i, g_pid in enumerate(g_pids):
        if g_pid == plot_id and g_clothids[i] != q_clothid[0]:
            gidx.append(gidf_t[i][0])
            gidy.append(gidf_t[i][1])
            gclothx.append(gclothf_t[i][0])
            gclothy.append(gclothf_t[i][1])
            g_id.append(g_pid)
            g_clothid.append(g_clothids[i])
            g_imgpath.append(galleryset[i][0])
            g_seq.append(i)

    ## select k-nearest neighbor in id space
    id_knn = knnsearch(qidf_t[qi], gidf_t, k=100)
    idknnx = []
    idknny = []
    idknn_seq = []
    idknn_id = []
    idknn_clothid = []
    idknn_imgpath = []
    for i in id_knn:
        idknnx.append(gidf_t[i][0])
        idknny.append(gidf_t[i][1])
        idknn_id.append(g_pids[i])
        idknn_clothid.append(g_clothids[i])
        idknn_imgpath.append(galleryset[i][0])
        idknn_seq.append(i)
    qid_data = (qidx, qidy, q_seq, q_id, q_clothid, q_imgpath)
    gid_data = (gidx, gidy, g_seq, g_id, g_clothid, g_imgpath)
    knnid_data = (idknnx, idknny, idknn_seq, idknn_id, idknn_clothid, idknn_imgpath)
    ## plot in id-feature space
    plot(qid_data, gid_data, knnid_data, figname='tsne-id.jpg')

    ## select k-nearest neighbor in clothes space
    clo_knn = knnsearch(qclothf_t[qi], gclothf_t, k=100)
    cloknnx = []
    cloknny = []
    cloknn_seq = []
    cloknn_id = []
    cloknn_clothid = []
    cloknn_imgpath = []
    for i in clo_knn:
        cloknnx.append(gclothf_t[i][0])
        cloknny.append(gclothf_t[i][1])
        cloknn_id.append(g_pids[i])
        cloknn_clothid.append(g_clothids[i])
        cloknn_imgpath.append(galleryset[i][0])
        cloknn_seq.append(i)
    qcloth_data = (qclothx, qclothy, q_seq, q_id, q_clothid, q_imgpath)
    gcloth_data = (gclothx, gclothy, g_seq, g_id, g_clothid, g_imgpath)
    knnclo_data = (cloknnx, cloknny, cloknn_seq, cloknn_id, cloknn_clothid, cloknn_imgpath)
    ## plot in clothes-feature space
    plot(qcloth_data, gcloth_data, knnclo_data, figname='tsne-cloth.jpg')

    ## show query image
    query_image = cv2.imread(q_imgpath[0])
    cv2.imwrite('./query.jpg', query_image)
    print('finished.')

def tsne(gidf, gclothf, g_pids, g_clothids, gidvar=None, dataset=None, mode = 'train', path = './', no_clothes = False, dim = 2, savename = None, paths = []):
    global t_model
    g_pids = g_pids.astype(int)
    g_clothids = g_clothids.astype(int)
    # queryset = dataset.query
    if mode =='train':
        galleryset = dataset.train
    else:
        galleryset = dataset.gallery
    
    perp = 30
    # f = tsne_model.fit_transform(gf)
    pid_set = list(set(g_pids))
    if len(pid_set)>=20:
        pid_selected = random.sample(pid_set, 20)
    # print(pid_selected)
    dataset_name = os.path.basename(dataset.dataset_dir)
    # pid_selected = [16, 32, 105, 145]
    if dataset_name == 'prcc':
        if mode == "train":
            pid_selected = [112, 120, 128, 109, 137, 29, 55, 101, 24, 16, 86, 77, 64, 102, 8, 10, 30, 62, 13, 4]
        else:
            pid_selected = [162, 182, 61, 202, 188, 4, 216, 328, 94, 97, 309, 30, 64, 323, 112, 156, 69, 60, 62, 72]
    if dataset_name == 'LTCC_ReID':
        if mode == "train":
            pid_selected = [27, 0, 6, 29, 21, 53, 73, 18, 75, 65]
            pid_selected = [5, 47, 58, 10, 4, 16, 25, 44, 3, 35, 48, 32, 57, 29, 49, 55, 51, 13, 22, 75]
        else:
            pid_selected = [145, 121, 139, 46, 20, 108, 101, 105, 77, 32]
            pid_selected = [90, 79, 110, 74, 118, 99, 148, 52, 9, 8, 73, 104, 108, 25, 102, 29, 33, 101, 119, 49]
    if dataset_name == 'VC-Clothes':
        perp = 10
        if mode == 'train':
            # pid_selected = [11, 110, 56]
            pid_selected = [11, 110, 56, 191, 20, 229, 33, 166, 49, 46, 187, 117, 170, 66, 124, 179, 120, 136, 125, 200]
        else:
            # pid_selected = [139, 71, 260]
            pid_selected = [139, 71, 260, 126, 507, 459, 483, 393, 223, 106, 502, 28, 399, 435, 3, 453, 273, 239, 112, 324]
    
#     [2173, 8841, 923, 4124, 1904, 7794, 7143, 7463, 9950, 6129, 3374, 1470, 7703, 444, 6274, 6897, 9388, 36, 10641, 7087]
# /root/workplace/FAIM/tools/tsne_visualize.py:232: UserWarning: *c* argument looks like a single numeric RGB or RGBA sequence, which should be avoided as value-mapping will have precedence in case its length matches with *x* & *y*.  Please use the *color* keyword-argument or provide a 2D array with a single row if you intend to specify the same RGB or RGBA value for all points.
#   ax.scatter(f[i, 0], f[i, 1], c=colors[i], marker=markers[i], s=40, label = pid_selected.index(pids[i]))
# train
# [755, 319, 747, 4314, 116, 997, 4743, 1158, 3052, 1082, 3123, 1272, 3398, 4753, 4240, 965, 1345, 932, 3838, 4433]
    
    # pid_selected = pid_set
    pid_selected = pid_selected[:10]
    tsne_model = TSNE(n_components=dim, metric = 'cosine', perplexity = perp)
    # tsne_model = TSNE(n_components=dim, metric = 'cosine', perplexity = perp)
    print(pid_selected)
    index_selected = np.concatenate([np.where(g_pids == x)[0] for x in pid_selected])
    
    gidf = gidf[index_selected]
    # if savename:
    #     if savename == 'before':
    #         t_model = umap.UMAP(n_components=2, random_state=42).fit(gidf)
    #     f = t_model.transform(gidf)
    # else:
    f = tsne_model.fit_transform(gidf)
    pids = g_pids[index_selected]
    # galleryset = [galleryset[i] for i in index_selected]
    # gidvar = gidvar[index_selected]
    # texts_1 = [osp.basename(x[0])[:-4].split('_')[-1] for x in galleryset]
    # texts_2 = [str(round(1 - (gidvar[i]) ** 0.5, 2)) for i in range(gidvar.shape[0])]
    g_clothids = g_clothids[index_selected]
    clothids = g_clothids % 12

    fig = plt.figure(figsize=(30,16))
    if dim==3:
        ax = fig.add_subplot(111, projection='{}d'.format(dim))
    else:
        ax = fig.add_subplot()
    colormap = ['r', 'g', 'b', 'purple', 'grey', 'black', 'pink', 'yellow', 'brown', 'orange']
    colormap = ['r', 'g', 'b', 'purple', 'grey', 'black', 'pink', 'yellow', 'brown', 'orange', np.array([0.23776691, 0.78594962, 0.76105171]), np.array([0.49654839, 0.88047284, 0.41907467]), np.array([0.5966737 , 0.39258231, 0.59957535]), np.array([0.85960849, 0.68845214, 0.34749781]), np.array([0.87655688, 0.75049782, 0.89262747]), np.array([0.64851784, 0.68362996, 0.5368684 ]), np.array([0.87473843, 0.95994748, 0.2071937 ]), np.array([0.25956789, 0.77013184, 0.84859719]), np.array([0.57455694, 0.64302631, 0.51153791]), np.array([0.18248042, 0.38749985, 0.43968677])]
    # print(colormap)
    if dataset_name == 'prcc':
        markermap = ['o', 'v', '1', 'x', '*']
    else:
        markermap = {0:'o', 1:'v', 2:'.', 3:'P', 4:'D', 5:'*', 6:'^', 7:'>', 8:'<', 9:'X', 10:'p', 11:'d'}
    colors = [colormap[(pid_selected.index(pi))%20] for pi in pids]
    markers = [markermap[ci] for ci in clothids]
    
    if len(paths)>0:
        width = 4000
        height = 3000
        max_dim = 400
        full_image = Image.new('RGBA', (width, height))
        tx = f[:, 0]
        ty = f[:, 1]
        tx = (tx-np.min(tx)) / (np.max(tx) - np.min(tx))
        ty = (ty-np.min(ty)) / (np.max(ty) - np.min(ty))
        for img, x, y in zip(paths, tx, ty):
            tile = Image.open(img)
            tile = tile.resize((128, 256))

            full_image.paste(tile, (int((width-max_dim)*x), int((height-max_dim)*y)), mask=tile.convert('RGBA'))
        plt.figure(figsize = (28,21))
        plt.imshow(full_image)
    else:
        for i in range(0, f.shape[0], 1):
            if dim==2:
                ax.scatter(f[i, 0], f[i, 1], c=colors[i], marker=markers[i], s=40, label = pid_selected.index(pids[i]))
            elif dim==3:
                ax.scatter(f[i, 0], f[i, 1], f[i, 2], c=colors[i], marker=markers[i], s=40, label = pid_selected.index(pids[i]))
    
    plt.show()
    if savename:
        plt.savefig(os.path.join(path, '{}_all_tsne_id_{}d_all_{}'.format(mode, dim, len(pid_selected))+savename+'.jpg'))
    else:
        plt.savefig(os.path.join(path, '{}_all_tsne_id_{}d_all_{}.jpg'.format(mode, dim, len(pid_selected))))
