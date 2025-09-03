# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import json
import logging
import sys
import os
from collections import namedtuple
Corner = namedtuple('Corner', 'x1 y1 x2 y2')

import cv2
from pysot.datasets.image_loader import jpeg4py_loader_w_failsafe as image_loader
import os
import numpy as np
from torch.utils.data import Dataset
import torch
from pysot.utils.bbox import center2corner, Center
from pysot.datasets.augmentation import Augmentation
from pysot.core.config import cfg
import matplotlib.pyplot as plt
import random
from pysot.utils.tensor import TensorDict


logger = logging.getLogger("global")

# setting opencv
pyv = sys.version[0]
if pyv[0] == '3':
    cv2.ocl.setUseOpenCL(False)


def stack_tensors(x):
    if isinstance(x, (list, tuple)) and isinstance(x[0], torch.Tensor):
        return torch.stack(x)
    return x


class SubDataset(object):
    def __init__(self, name, root, anno, frame_range, num_use, start_idx, num_train=5, num_test=1):
        cur_path = os.path.dirname(os.path.realpath(__file__))
        self.name = name
        self.root = root
        self.anno = os.path.join(cur_path, anno)
        self.frame_range = frame_range
        self.num_use = num_use
        self.start_idx = start_idx
        self.num_train = num_train
        self.num_test = num_test
        logger.info("loading " + name)
        with open(self.anno, 'r') as f:
            meta_data = json.load(f)
            meta_data = self._filter_zero(meta_data)

        for video in list(meta_data.keys()):
            for track in meta_data[video]:
                frames = meta_data[video][track]
                frames = list(map(int,
                              filter(lambda x: x.isdigit(), frames.keys())))
                frames.sort()
                meta_data[video][track]['frames'] = frames
                if len(frames) <= 0:
                    logger.warning("{}/{} has no frames".format(video, track))
                    del meta_data[video][track]

        for video in list(meta_data.keys()):
            if len(meta_data[video]) <= 0:
                logger.warning("{} has no tracks".format(video))
                del meta_data[video]

        self.labels = meta_data
        self.num = len(self.labels)
        self.num_use = self.num if self.num_use == -1 else self.num_use
        self.videos = list(meta_data.keys())
        logger.info("{} loaded".format(self.name))
        self.path_format = '{}.{}.{}.jpg'
        self.pick = self.shuffle()

    def _filter_zero(self, meta_data):
        meta_data_new = {}
        for video, tracks in meta_data.items():
            new_tracks = {}
            for trk, frames in tracks.items():
                new_frames = {}
                for frm, bbox in frames.items():
                    if not isinstance(bbox, dict):
                        if len(bbox) == 4:
                            x1, y1, x2, y2 = bbox
                            w, h = x2 - x1, y2 - y1
                        else:
                            w, h = bbox
                        if w <= 0 or h <= 0:
                            continue
                    new_frames[frm] = bbox
                if len(new_frames) > 0:
                    new_tracks[trk] = new_frames
            if len(new_tracks) > 0:
                meta_data_new[video] = new_tracks
        return meta_data_new

    def log(self):
        logger.info("{} start-index {} select [{}/{}] path_format {}".format(
            self.name, self.start_idx, self.num_use,
            self.num, self.path_format))

    def shuffle(self):
        lists = list(range(self.start_idx, self.start_idx + self.num))
        pick = []
        while len(pick) < self.num_use:
            np.random.shuffle(lists)
            pick += lists
        return pick[:self.num_use]

    def get_image_anno(self, video, track, frame):

        if len(frame) == 1:
            frame = "{:06d}".format(frame[0])
            image_path = os.path.join(self.root, video,
                                  # path_format就是{frame}.{track}.{x或者z}.jpg，frame代表这个文件夹中有多少帧图片，track是00~x的视频序列号
                                  self.path_format.format(frame, track, 'x'))
            image_anno = self.labels[video][track][frame]
            return [image_path], [image_anno]
        image_path = []
        image_anno = []
        for f in frame:
            f = "{:06d}".format(f)
            image_p = os.path.join(self.root, video,
                                   # path_format就是{frame}.{track}.{x或者z}.jpg，frame代表这个文件夹中有多少帧图片，track是00~x的视频序列号
                                   self.path_format.format(f, track, 'x'))
            image_a = self.labels[video][track][f]
            image_path.append(image_p)
            image_anno.append(image_a)
        return image_path, image_anno

    def get_positive_pair(self, index):
        video_name = self.videos[index]
        video = self.labels[video_name]
        track_list = list(video.keys())
        track = np.random.choice(track_list)
        track_info = video[track]
        frames = track_info['frames']

        template_inds = [np.random.randint(0, len(frames)) for i in range(self.num_test)]
        template_ind = np.random.randint(0, len(frames))
        left = max(template_ind - self.frame_range, 0)
        right = min(template_ind + self.frame_range, len(frames) - 1) + 1
        # right = len(frames)
        search_inds = frames[left:right]

        try:
            search_inds = np.random.choice(search_inds, self.num_train, replace=False)
        except:
            search_inds = np.random.choice(search_inds, self.num_train, replace=True)

        template_ind = [frames[s] for s in template_inds]

        return self.get_image_anno(video_name, track, template_ind), \
            self.get_image_anno(video_name, track, search_inds)

    def _get_positive_pair(self, index):
        video_name = self.videos[index]
        video = self.labels[video_name]
        track_list = list(video.keys())
        track = np.random.choice(track_list)
        track_info = video[track]
        frames = track_info['frames']

        sample_idx_max = len(frames) - self.num_train

        if sample_idx_max <=1:

            template_ind = np.random.randint(0, len(frames))

            left = max(template_ind - self.frame_range, 0)
            right = min(template_ind + self.frame_range, len(frames) - 1) + 1
            # right = len(frames)
            search_inds = frames[left:right]

            try:
                search_inds = np.random.choice(search_inds, self.num_train, replace=False)
            except:
                search_inds = np.random.choice(search_inds, self.num_train)

            search_inds.sort()


            template_frame = [frames[template_ind]]

            search_frames = [frames[s] for s in search_inds]
            return self.get_image_anno(video_name, track, template_frame), \
                self.get_image_anno(video_name, track, search_frames)

        while sample_idx_max <= 1:
            track_list.remove(track)
            if len(track_list) > 0:

                track = np.random.choice(track_list)
                track_info = video[track]
                frames = track_info['frames']
                sample_idx_max = len(frames) - self.num_train
            elif len(track_list) <= 0:
                index += 1
                try:
                    video_name = self.videos[index]
                except:
                    index -= 1
                    video_name = self.videos[index]
                video = self.labels[video_name]
                # obj 00 01 02 ....
                track_list = list(video.keys())
                track = np.random.choice(track_list)
                track_info = video[track]
                frames = track_info['frames']
                sample_idx_max = len(frames) - self.num_train

        template_ind = np.random.randint(0, sample_idx_max - 1)

        right = len(frames)

        search_inds = list(range(template_ind, right))

        search_inds = np.random.choice(search_inds, self.num_train, replace=False)

        search_inds.sort()

        template_frame = [frames[template_ind]]

        search_frames = [frames[s] for s in search_inds]
        return self.get_image_anno(video_name, track, template_frame), \
            self.get_image_anno(video_name, track, search_frames)

    def get_random_target_template(self, index=-1):
        if index == -1:
            index = np.random.randint(0, self.num)
        video_name = self.videos[index]
        video = self.labels[video_name]
        track = np.random.choice(list(video.keys()))
        track_info = video[track]
        frames = track_info['frames']
        frame = [np.random.choice(frames)]
        return self.get_image_anno(video_name, track, frame)

    def get_random_target_search(self, index=-1):
        if index == -1:
            index = np.random.randint(0, self.num)
        video_name = self.videos[index]
        video = self.labels[video_name]
        track_list = list(video.keys())
        track = np.random.choice(track_list)
        track_info = video[track]
        frames = track_info['frames']

        while len(frames)-1 < self.num_train:
            # track_list is img number
            track_list.remove(track)

            if len(track_list) > 0:
                track = np.random.choice(track_list)
                track_info = video[track]
                frames = track_info['frames']
            elif len(track_list) <= 0:
                try:
                    index += 1
                    video_name = self.videos[index]
                except:
                    index -= 1
                    video_name = self.videos[index]
                video = self.labels[video_name]
                track_list = list(video.keys())
                track = np.random.choice(track_list)
                track_info = video[track]
                frames = track_info['frames']

        search_inds = list(range(0, len(frames)))
        search_inds = np.random.choice(search_inds, self.num_train, replace=False)
        search_inds.sort()
        search_frames = [frames[s] for s in search_inds]
        return self.get_image_anno(video_name, track, search_frames)

    def __len__(self):
        return self.num


class TrkDataset(Dataset):
    def __init__(self,):
        super(TrkDataset, self).__init__()

        # create sub dataset
        self.all_dataset = []
        start = 0
        self.num = 0
        num_test = 1
        num_train = 5
        for name in cfg.DATASET.NAMES:
            subdata_cfg = getattr(cfg.DATASET, name)
            sub_dataset = SubDataset(
                    name,
                    subdata_cfg.ROOT,
                    subdata_cfg.ANNO,
                    subdata_cfg.FRAME_RANGE,
                    subdata_cfg.NUM_USE,
                    start,
                    num_train=num_train,
                    num_test=num_test
                )
            start += sub_dataset.num
            self.num += sub_dataset.num_use

            sub_dataset.log()
            self.all_dataset.append(sub_dataset)

        # data augmentation
        self.template_aug = Augmentation(
                cfg.DATASET.TEMPLATE.SHIFT,
                cfg.DATASET.TEMPLATE.SCALE,
                cfg.DATASET.TEMPLATE.BLUR,
                cfg.DATASET.TEMPLATE.FLIP,
                cfg.DATASET.TEMPLATE.COLOR
            )
        self.search_aug = Augmentation(
                cfg.DATASET.SEARCH.SHIFT,
                cfg.DATASET.SEARCH.SCALE,
                cfg.DATASET.SEARCH.BLUR,
                cfg.DATASET.SEARCH.FLIP,
                cfg.DATASET.SEARCH.COLOR
            )
        videos_per_epoch = cfg.DATASET.VIDEOS_PER_EPOCH
        self.num = videos_per_epoch if videos_per_epoch > 0 else self.num

        self.pick = self.shuffle()

    def shuffle(self):
        pick = []
        m = 0
        while m < self.num:
            p = []
            for sub_dataset in self.all_dataset:
                sub_p = sub_dataset.pick
                p += sub_p
            np.random.shuffle(p)
            pick += p
            m = len(pick)
        logger.info("shuffle done!")
        logger.info("dataset length {}".format(self.num))
        return pick[:self.num]

    def _find_dataset(self, index):
        for dataset in self.all_dataset:
            if dataset.start_idx + dataset.num > index:
                return dataset, index - dataset.start_idx

    def _get_bbox(self, image, shape):
        #print(image.shape)
        imh, imw = image.shape[:2]
        if len(shape) == 4:
            w, h = shape[2]-shape[0], shape[3]-shape[1]
        else:
            w, h = shape
        context_amount = 0.5
        exemplar_size = cfg.TRAIN.EXEMPLAR_SIZE
        wc_z = w + context_amount * (w+h)
        hc_z = h + context_amount * (w+h)
        s_z = np.sqrt(wc_z * hc_z)
        scale_z = exemplar_size / s_z
        w = w*scale_z
        h = h*scale_z
        cx, cy = imw//2, imh//2
        bbox = center2corner(Center(cx, cy, w, h))
        return bbox

    def iou(self, reference, proposals):
        # Intersection box
        tl = torch.max(reference[:, :2], proposals[:, :2])
        br = torch.min(reference[:, :2] + reference[:, 2:], proposals[:, :2] + proposals[:, 2:])
        sz = (br - tl).clamp(0)

        # Area
        intersection = sz.prod(dim=1)
        union = reference[:, 2:].prod(dim=1) + proposals[:, 2:].prod(dim=1) - intersection
        return intersection / union

    def perturb_box(self, box, min_iou=0.5, sigma_factor=0.1):
        if isinstance(sigma_factor, list):
            # If list, sample one sigma_factor as current sigma factor
            c_sigma_factor = random.choice(sigma_factor)
        else:
            c_sigma_factor = sigma_factor

        if not isinstance(c_sigma_factor, torch.Tensor):
            c_sigma_factor = c_sigma_factor * torch.ones(4)

        perturb_factor = np.sqrt(box[2] * box[3]) * c_sigma_factor

        # Multiple tries to ensure that the perturbed box has iou > min_iou with the input box
        for _ in range(10):
            c_x = box[0] + 0.5 * box[2]
            c_y = box[1] + 0.5 * box[3]
            c_x_per = random.gauss(c_x, perturb_factor[0])
            c_y_per = random.gauss(c_y, perturb_factor[1])

            w_per = random.gauss(box[2], perturb_factor[2])
            h_per = random.gauss(box[3], perturb_factor[3])

            box_per = torch.Tensor([c_x_per - 0.5 * w_per, c_y_per - 0.5 * h_per, w_per, h_per])

            box = torch.Tensor(box)
            box_iou = self.iou(box.view(1, 4), box_per.view(1, 4))

            # If there is sufficient overlap, return
            if box_iou > min_iou:

                return box_per, box_iou

            # Else, reduce the perturb factor
            perturb_factor *= 0.9

        return box_per, box_iou

    def _generate_proposals(self, box):

        num_proposals = 16

        proposals = torch.zeros((num_proposals, 4))
        gt_iou = torch.zeros(num_proposals)
        for i in range(num_proposals):
            proposals[i, :], gt_iou[i] = self.perturb_box(box, min_iou=0.1, sigma_factor=[0.03, 0.05, 0.1, 0.2, 0.3])

        # Map to [-1, 1]
        gt_iou = gt_iou * 2 - 1
        return proposals, gt_iou

    def __len__(self):
        # self.num = VIDEOS_PER_EPOCH = 600000
        return self.num

    def __getitem__(self, index):

        index = self.pick[index]

        dataset, index = self._find_dataset(index)

        gray = cfg.DATASET.GRAY and cfg.DATASET.GRAY > np.random.random()

        neg = cfg.DATASET.NEG and cfg.DATASET.NEG > np.random.random()

        if neg:
            template = dataset.get_random_target_template(index)
            search = np.random.choice(self.all_dataset).get_random_target_search()
        else:

            template, search = dataset.get_positive_pair(index)

        template_image = [image_loader(template[0][i]) for i in range(dataset.num_test)]

        search_image = [image_loader(search[0][i]) for i in range(dataset.num_train)]

        if template_image[0] is None:
            print('error image:', template[0][0])

        # get bounding box
        template_box = [self._get_bbox(template_image[i], template[1][i]) for i in range(dataset.num_test)]

        search_box = [self._get_bbox(search_image[i], search[1][i]) for i in range(dataset.num_train)]

        template_list = [self.template_aug(template_image[i], template_box[i], cfg.TRAIN.EXEMPLAR_SIZE, gray=gray) for i in range(dataset.num_test)]

        search_list = [self.search_aug(search_image[i], search_box[i], cfg.TRAIN.SEARCH_SIZE, gray=gray) for i in range(dataset.num_train)]

        search = []
        bbox = []
        template = []
        target_box = []
        for i in range(dataset.num_train):
            search.append(search_list[i][0])
            bbox.append(search_list[i][1])
        for i in range(dataset.num_test):
            template.append(template_list[i][0])
            target_box.append(template_list[i][1])
        if neg:

            bbox = [Corner(0.0, 0.0, 0.0, 0.0) for i in range(dataset.num_train)]

        cls = [np.zeros((cfg.TRAIN.OUTPUT_SIZE, cfg.TRAIN.OUTPUT_SIZE), dtype=np.int64) for i in range(dataset.num_train)]

        template = [template[i].transpose((2, 0, 1)).astype(np.float32) for i in range(dataset.num_test)]
        search = [search[i].transpose((2, 0, 1)).astype(np.float32) for i in range(dataset.num_train)]
        iou_proposals = []
        gt_ious = []
        for b in bbox:
            # xywh
            box = [b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1]
            norm_box = [box[0] / cfg.TRACK.INSTANCE_SIZE, box[1] / cfg.TRACK.INSTANCE_SIZE, box[2] / cfg.TRACK.INSTANCE_SIZE, box[3] / cfg.TRACK.INSTANCE_SIZE]
            #box_xywh = [norm_box[0] - 0.5 * norm_box[2], norm_box[1] - 0.5 * norm_box[3], norm_box[2], norm_box[3]]
            iou_proposal, gt_iou = self._generate_proposals(norm_box)

            iou_proposals.append(iou_proposal)
            gt_ious.append(gt_iou)

        iou_proposals = torch.stack(iou_proposals, dim=0)
        gt_ious = torch.stack(gt_ious, dim=0)

        data = TensorDict({
                'template_images': template,
                'search_images': search,
                'label_cls': cls,
                'neg': neg,
                'search_anno': [np.array([bbox[i].x1, bbox[i].y1, bbox[i].x2, bbox[i].y2]) for i in range(dataset.num_train)],
                'template_anno': [np.array([target_box[i].x1, target_box[i].y1, target_box[i].x2, target_box[i].y2]) for i in range(dataset.num_test)],
                'name': dataset.name,
                'search_proposals': iou_proposals,
                'proposal_iou': gt_ious
        })
        return data

