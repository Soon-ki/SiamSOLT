from os.path import join, isdir
from os import  listdir, mkdir, makedirs
import cv2
import numpy as np
from concurrent import futures
import sys
import time
import json
import os

dataset_path = "/media/soonki/1/WebUAV-3M"

sub_sets = ['Train']


def printProgress(iteration, total, prefix='', suffix='', decimals=1, barLength=100):
    formatStr = "{0:." + str(decimals) + "f}"
    percents = formatStr.format(100 * (iteration / float(total)))
    filledLength = int(round(barLength * iteration / float(total)))
    bar = '' * filledLength + '-' * (barLength - filledLength)
    sys.stdout.write('\r%s |%s| %s%s %s' % (prefix, bar, percents, '%', suffix)),

    if iteration == total:
        sys.stdout.write('\x1b[2k\r')
    sys.stdout.flush()


def crop_hwc(image, bbox, out_sz, padding=(0, 0, 0)):
    a = (out_sz - 1) / (bbox[2] - bbox[0])
    b = (out_sz - 1) / (bbox[3] - bbox[1])
    c = -a * bbox[0]
    d = -b * bbox[1]
    # c & d : note that translation of the target
    # a & b : diag of the matrix that is used for scale, exemplify of shrink
    # 0 & 0 : diag of the matrix is used for rotation
    mapping = np.array([[a, 0, c], [0, b, d]]).astype(np.float32)

    crop = cv2.warpAffine(image, mapping, (out_sz, out_sz), borderMode=cv2.BORDER_CONSTANT, borderValue=padding)
    return crop


def pos_s_2_bbox(pos, s):
    # cx,cy,w,h 转换成 x1,y1,x2,y2
    return [pos[0] - s/2, pos[1] - s/2, pos[0] + s/2, pos[1] + s/2]


def crop_like_SiamFC(image, bbox, context_amount=0.5, exemplar_size=127, instance_size=255, padding=(0, 0, 0)):
    # (x1+x2)/2 , (y1+y2)/2
    target_pos = [(bbox[2]+bbox[0])/2., (bbox[3]+bbox[1])/2.]
    target_size = [bbox[2]-bbox[0], bbox[3]-bbox[1]]

    # wc_z = w + (w+h)/2
    wc_z = target_size[1] + context_amount * sum(target_size)
    # hc_z = h + (w+h)/2
    hc_z = target_size[0] + context_amount * sum(target_size)
    s_z = np.sqrt(wc_z * hc_z)
    scale_z = exemplar_size / s_z

    d_search = (instance_size - exemplar_size) / 2
    pad = d_search / scale_z
    s_x = s_z + 2  * pad

    z = crop_hwc(image, pos_s_2_bbox(target_pos, s_z), exemplar_size, padding)
    x = crop_hwc(image, pos_s_2_bbox(target_pos, s_x), instance_size, padding)

    return z, x


def crop_video(video, crop_path, instance_size, sub_set):
    video_crop_base_path = join(crop_path, sub_set, video)
    if not isdir(video_crop_base_path):
        makedirs(video_crop_base_path)

    gt_path = join(dataset_path, sub_set, video, "groundtruth_rect.txt")
    images_path = join(dataset_path, sub_set, video, 'img')
    f = open(gt_path, 'r')
    groundtruth = f.readlines()
    f.close()

    for idx, gt_line in enumerate(groundtruth):
        gt_image = gt_line.strip().split(',')
        bbox = [int(float(gt_image[0])),
                int(float(gt_image[1])),
                int(float(gt_image[0])) + int(float(gt_image[2])),
                int(float(gt_image[1])) + int(float(gt_image[3]))]
        im = cv2.imread(join(images_path, str(idx+1).zfill(6)+'.jpg'))
        avg_chans = np.mean(im, axis=(0, 1))

        z, x = crop_like_SiamFC(im, bbox, instance_size=instance_size, padding=avg_chans)
        cv2.imwrite(join(video_crop_base_path, '{:06d}.{:02d}.z.jpg'.format(int(idx), int(0))), z)
        cv2.imwrite(join(video_crop_base_path, '{:06d}.{:02d}.x.jpg'.format(int(idx), int(0))), x)


def main(instance_size=511, num_threads=14):
    crop_path = '/media/soonki/1/WebUAV-3M/crop{:d}'.format(instance_size)

    if not isdir(crop_path):
        mkdir(crop_path)

    for sub_set in sub_sets:
        videos = listdir(join(dataset_path, sub_set))

        n_videos = len(videos)

        with futures.ProcessPoolExecutor(max_workers=num_threads) as executor:
            fs = [executor.submit(crop_video, video, crop_path, instance_size, sub_set) for video in videos]

            for i, f in enumerate(futures.as_completed(fs)):
                printProgress(i, n_videos, prefix='train', suffix='Done', barLength=40)


if __name__ == "__main__":
    since = time.time()
    main()
    time_elapsed = time.time() - since
    print("Total complete in {:.0f}m {:0f}s".format(time_elapsed // 60, time_elapsed % 60))