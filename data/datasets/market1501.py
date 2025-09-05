# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import glob
import re
import numpy as np
import os.path as osp

class Market1501(object):
    """
    Market1501
    Reference:
    Zheng et al. Scalable Person Re-identification: A Benchmark. ICCV 2015.
    URL: http://www.liangzheng.org/Project/project_reid.html

    Dataset statistics:
    # identities: 1501 (+1 for background)
    # images: 12936 (train) + 3368 (query) + 15913 (gallery)
    """
    dataset_dir = 'market1501'

    def __init__(self, root='',  train_with_mask=False, test_with_mask=False, pid_begin = 0, **kwargs):
        super(Market1501, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.query_dir = osp.join(self.dataset_dir, 'query')
        self.gallery_dir = osp.join(self.dataset_dir, 'bounding_box_test')

        self._check_before_run()
        self.pid_begin = pid_begin
        train, num_train_pids, num_train_cam, num_train_imgs, pid2cam = self._process_dir(self.train_dir, relabel=True)
        query , num_query_pids, num_query_cam, num_query_imgs, _ = self._process_dir(self.query_dir, relabel=False)
        gallery, num_gallery_pids, num_gallery_cam, num_gallery_imgs, _ = self._process_dir(self.gallery_dir, relabel=False)

        num_total_pids = num_train_pids + num_query_pids
        num_total_imgs = num_train_imgs + num_query_imgs + num_gallery_imgs
        num_test_imgs = num_query_imgs + num_gallery_imgs 
        # num_total_cam = num_train_clothes + num_test_clothes

        print("=> Market1501 loaded")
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
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))

    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        pattern = re.compile(r'([-\d]+)_c(\d)')

        pid_container = set()
        cam_container = set()
        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            pid_container.add(pid)
            cam_container.add(camid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}

        num_pids = len(pid_container)
        num_clothes = len(cam_container)

        dataset = []
        pid2cloth = np.zeros((num_pids, num_clothes))

        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            if pid == -1: continue  # junk images are just ignored
            assert 0 <= pid <= 1501  # pid == 0 means background
            assert 1 <= camid <= 6
            camid -= 1  # index starts from 0
            if relabel: pid = pid2label[pid]
            dataset.append((img_path, self.pid_begin + pid, camid, camid))
            if relabel: pid2cloth[pid, camid] = 1

        return dataset, len(pid_container), len(cam_container), len(dataset), pid2cloth