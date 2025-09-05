
import glob
import re
import numpy as np
import os.path as osp
import torch

class RegDBDataset(object):
    dataset_dir = 'RegDB'

    def __init__(self, root='',  pid_begin=0, **kwargs):
        super(RegDBDataset, self).__init__()
        
        self.pid_begin = pid_begin
        self.dataset_dir = osp.join(root, self.dataset_dir)
        # self.train_dir = osp.join(self.dataset_dir, 'train')
        # self.test_dir = osp.join(self.dataset_dir, 'test')

        self._check_before_run()
        train,  num_train_pids, num_train_cam, num_train_imgs, pid2cam = self._process_dir(self.dataset_dir, mode = 'train')
        query, num_query_pids, num_query_cam, num_query_imgs, _ = self._process_dir(self.dataset_dir, mode = 'query')
        gallery, num_gallery_pids, num_gallery_cam, num_gallery_imgs, _ = self._process_dir(self.dataset_dir, mode = 'gallery')

        num_total_pids = num_train_pids + num_query_pids
        num_total_imgs = num_train_imgs + num_query_imgs + num_gallery_imgs
        num_test_imgs = num_query_imgs + num_gallery_imgs 
        # num_total_cam = num_train_clothes + num_test_clothes

        print("=> RegDB loaded")
        print("Dataset statistics:")
        print("  ----------------------------------------")
        print("  subset   | # ids | # images | # cam")
        print("  ----------------------------------------")
        print("  train    | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_train_cam))
        # print("  test     | {:5d} | {:8d} | {:9d}".format(num_test_pids, num_test_imgs, num_test_cam))
        print("  query    | {:5d} | {:8d} |".format(num_query_pids, num_query_imgs))
        print("  gallery  | {:5d} | {:8d} |".format(num_gallery_pids, num_gallery_imgs))
        print("  ----------------------------------------")
        print("  total    | {:5d} | {:8d} |".format(num_total_pids, num_total_imgs))
        print("  ----------------------------------------")

        self.train = train
        self.query = query
        self.gallery = gallery
        self.num_train_pids = num_train_pids
        self.num_train_clothes = num_train_cam
        self.pid2cloth = pid2cam
        # self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        # self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        # self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)
    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        # if not osp.exists(self.train_dir):
        #     raise RuntimeError("'{}' is not available".format(self.train_dir))
        # if not osp.exists(self.test_dir):
        #     raise RuntimeError("'{}' is not available".format(self.test_dir))

    def _process_dir(self, dir_path, mode = 'train'):
        assert osp.isdir(dir_path)
        assert mode in ['train', 'gallery', 'query']

        def loadIdx(index):
            Lines = index.readlines()
            idx = []
            for line in Lines:
                tmp = line.strip('\n')
                tmp = tmp.split(' ')
                idx.append(tmp)
            return idx

        num = '1'
        if mode == 'train':
            index_RGB = loadIdx(open(dir_path + '/idx/train_visible_'+num+'.txt','r'))
            index_IR  = loadIdx(open(dir_path + '/idx/train_thermal_'+num+'.txt','r'))
        else:
            index_RGB = loadIdx(open(dir_path + '/idx/test_visible_'+num+'.txt','r'))
            index_IR  = loadIdx(open(dir_path + '/idx/test_thermal_'+num+'.txt','r'))

        if mode == 'gallery':
            img_paths = [dir_path + '/' + path for path, _ in index_RGB]
        elif mode == 'query':
            img_paths = [dir_path + '/' + path for path, _ in index_IR]
        else:
            img_paths = [dir_path + '/' + path for path, _ in index_RGB] + [dir_path + '/' + path for path, _ in index_IR]

        pid_container = set()
        cam_container = set()
        for img_idx, path in enumerate(img_paths):
            pid = int(path.split('/')[-2])  # no need to relabel
            camid = int(path.split('/')[-3] == 'Thermal') 

            pid_container.add(pid)
            cam_container.add(camid)
        
        
        num_pids = len(pid_container)
        num_clothes = len(cam_container)
        id_map = dict(zip(list(pid_container), range(num_pids)))
        dataset = []
        pid2cloth = np.zeros((num_pids, num_clothes))

        for img_idx, path in enumerate(img_paths):
            if mode == 'train':
                pid = int(id_map[int(path.split('/')[-2])])  # no need to relabel
            else:
                pid = int(path.split('/')[-2])
            camid = int(path.split('/')[-3] == 'Thermal')
            # img_path = osp.join(dir_path, path)
            dataset.append((path, self.pid_begin+pid, camid, camid))
            if mode =='train':
                pid2cloth[pid, camid] = 1

        # print(cam_container, 'cam_container')
        # check if pid starts from 0 and increments with 1
        # for idx, pid in enumerate(pid_container):
        #     assert idx == pid, "See code comment for explanation"
        return dataset, num_pids, num_clothes, len(dataset), pid2cloth