#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import unicode_literals
import json
from os.path import join, exists
import os
import pandas as pd

dataset_path = '/media/soonki/data/Evaluation/TrackingNet'

#train_sets = ['TRAIN_0', 'TRAIN_1', 'TRAIN_2', 'TRAIN_3', 'TRAIN_4', 'TRAIN_5', 'TRAIN_6', 'TRAIN_7', 'TRAIN_8', 'TRAIN_9', 'TRAIN_10', 'TRAIN_11']
test_sets = ['TEST']
d_sets = {'videos_tset': test_sets}
# d_sets = {'videos_test': test_sets}


def parse_and_sched(dl_dir='.'):
    js = {}
    for d_set in d_sets:
        for dataset in d_sets[d_set]:
            anno_path = os.path.join(dataset_path, dataset, 'anno')
            anno_files = os.listdir(anno_path)
            for video in anno_files:
                # video = _3GIPsDKoVk_0.txt
                video_name = video
                # video_dir = _3GIPsDKoVk_0
                video_dir = video_name.split(".")[0]
                js[video_dir] = {}
                js[video_dir]["video_dir"] = video_dir
                img_list = os.listdir(os.path.join(dataset_path, dataset, 'zips', video_dir))
                img_num = len(img_list)
                img_list_new = []
                for img in img_list:
                    img = int(img.split(".")[0])
                    img_list_new.append(img)
                img_list_new = sorted(img_list_new)
                img_name_list = []
                for img in img_list_new:
                    img_name = video_dir + '/' + str(img) + '.jpg'
                    img_name_list.append(img_name)
                #print(img_name_list)
                js[video_dir]["img_names"] = img_name_list

                gt_path = os.path.join(anno_path, video)
                f = open(gt_path, 'r')
                # TrackingNet中只有一个标注，即len(groundtruth) = 1
                groundtruth = f.readlines()
                f.close()
                bboxes = []
                for idx, gt_line in enumerate(groundtruth):
                    # [x, y, w, h] ==> 左上角和宽高
                    gt_image = gt_line.strip().split(',')
                    """
                    bbox = [int(float(gt_image[0])),                            # xmin
                            int(float(gt_image[1])),                            # ymin
                            int(float(gt_image[0])) + int(float(gt_image[2])),  # xmax
                            int(float(gt_image[1])) + int(float(gt_image[3]))]  # ymax
                    """
                    bbox = [int(float(gt_image[0])),                            # xmin
                            int(float(gt_image[1])),                            # ymin
                            int(float(gt_image[2])),
                            int(float(gt_image[3]))]
                    bboxes.append(bbox)
                print(len(bboxes), img_num)
                if len(bboxes) != img_num:
                    for idx in range(img_num):
                        if idx < len(bboxes):
                            continue
                        bboxes.append([0, 0, 0, 0])

                js[video_dir]["init_rect"] = bboxes[0]
                js[video_dir]["gt_rect"] = bboxes

            # indent代表字段前面有多少空格, 默认为None：无缩进无换行； 0： 无缩进有换行； >0： 有缩进有换行
            # json.dump(js, open('test.json', 'w'), indent=4, sort_keys=True)
            json.dump(js, open('test.json', 'w'), indent=None, sort_keys=False)

        print(d_set+': All videos downloaded')


if __name__ == '__main__':
    parse_and_sched()
