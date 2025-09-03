from __future__ import unicode_literals
import json
from os.path import join, exists
import os
import pandas as pd


dataset_path = '/media/soonki/1/WebUAV-3M'
train_sets = ["Train"]
val_sets = ["Val"]
test_sets = ["Test"]

d_sets = {"videos_val": val_sets}


def parse_and_sched():
    js = {}

    for d_set in d_sets:
        for dataset in d_sets[d_set]:
            videos = os.listdir(join(dataset_path, dataset))
            for video in videos:
                video = dataset + '/' +video
                gt_path = join(dataset_path, video, 'groundtruth_rect.txt')
                f = open(gt_path, 'r')
                groundtruth = f.readlines()
                f.close()

                for idx, gt_line in enumerate(groundtruth):
                    gt_image = gt_line.strip().split(',')
                    frame = '%06d' % (int(idx))
                    obj = '%02d' % (int(0))
                    bbox = [int(float(gt_image[0])),
                            int(float(gt_image[1])),
                            int(float(gt_image[0])) + int(float(gt_image[2])),
                            int(float(gt_image[1])) + int(float(gt_image[3]))]
                    x1 = bbox[0]
                    y1 = bbox[1]
                    w = bbox[2]
                    h = bbox[3]

                    if x1 < 0 or y1 < 0 or w <= 0 or h <= 0:
                        continue

                    if video not in js:
                        js[video] = {}
                    if obj not in js[video]:
                        js[video][obj] = {}

                    js[video][obj][frame] = bbox

            if d_set == 'videos_train':
                json.dump(js, open('train.json', 'w'), indent=4, sort_keys=True)
            elif d_set == 'videos_val':
                json.dump(js, open("val.json", 'w'), indent=4, sort_keys=True)

            print(d_set + ": All Videos")


if __name__ == "__main__":
    parse_and_sched()


