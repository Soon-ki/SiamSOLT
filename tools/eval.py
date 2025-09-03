from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import os
import argparse

import cv2
import numpy as np
from glob import glob
from tqdm import tqdm
from multiprocessing import Pool
from toolkit.datasets import OTBDataset, UAVDataset, LaSOTDataset, NFSDataset, GOT10kDataset, VOTLTDataset, VOTDataset
from toolkit.evaluation import OPEBenchmark, AccuracyRobustnessBenchmark, EAOBenchmark, F1Benchmark
from toolkit.visualization.draw_success_precision import draw_success_precision
from toolkit.utils.load_text import load_text


COLOR = {"AiA": (255, 128, 0),
         "OSTrack": (255, 0, 128),  # qing
         "SiamGAT": (128, 0, 0),    # pink
         "Ours": (0, 255, 255) }    # blue

"""
COLOR = {"ATOM":(247,247,9),
         "DaSiamRPN":(143,204,151),
         "DiMP":(85,170,85),
         "PrDiMP":(9,247,159),
         "SiamBAN":(77,97,179),
         "SiamCAR":(107,94,162),
         "SiamGAT":(151,9,247),
         "SiamRPN++":(170,85,170),
         "KYS":(147, 147, 47),
         "Ours":(250, 0, 0)}
"""

parser = argparse.ArgumentParser(description='tracking evaluation')
parser.add_argument('--tracker_path', '-p', type=str, default='./results', help='tracker result path')
# GOT  LaSOT  NFS30 NFS240 OTB100 UAV123
parser.add_argument('--dataset', '-d', type=str, default='UAV123', help='dataset name')
parser.add_argument('--num', '-n', default=1, type=int, help='number of thread to eval')
parser.add_argument('--tracker_prefix', '-t', default='', type=str, help='tracker name')
parser.add_argument('--show_video_level', '-s', dest='show_video_level', action='store_true')
parser.set_defaults(show_video_level=True)
args = parser.parse_args()


def draw_bbx(dataset, video_name, start_frame=0):
    dataset_path = dataset.tracker_path

    tracker_names = dataset.tracker_names
    gt_names = dataset.videos.keys()
    video = dataset.videos
    tracker_bboxes = {}
    len_tracker = len(tracker_names)
    length = 0
    for tracker_name in tracker_names:
        path = os.path.join(dataset_path, tracker_name, video_name + '.txt')
        tracker_bbox = load_text(path, delimiter=',')
        tracker_bboxes[tracker_name] = tracker_bbox
        if length == 0:
            length = tracker_bbox.shape[0]
    if dataset.name == "NFS30":
        frame_path = os.path.join('/Evaluation', dataset.name, video_name, '30', video_name)
        nz = 5
    elif dataset.name == "NFS240":
        frame_path = os.path.join('/Evaluation', dataset.name, video_name, '240', video_name)
        nz = 5
    elif dataset.name == "LaSOT" :
        frame_path = os.path.join('/Evaluation', dataset.name, video_name, 'img')
        nz = 8
    elif dataset.name == "OTB100":
        frame_path = os.path.join('/Evaluation', dataset.name, video_name, 'img')
        nz = 4
    elif dataset.name == "UAV123":
        frame_path = os.path.join('/Evaluation', dataset.name, video_name)
        nz = 6

    gt_bbox = np.array(dataset.videos[video_name].gt_traj).astype(np.int)

    for idx in range(start_frame, length+1):

        imgs = []
        gt = gt_bbox[idx - 1]
        frame = os.path.join(frame_path, '{frame:0{nz}}.jpg'.format(frame=idx, nz=nz))
        # h, w, c = [720, 1280, 3]
        im = cv2.imread(frame)
        c = 0
        for tracker_name in tracker_names:
            tracker_bbox = tracker_bboxes[tracker_name]
            bbox = tracker_bbox[idx-1].astype(np.int)
            clr = COLOR[tracker_name]

            im = cv2.rectangle(im, (bbox[0], bbox[1]), (bbox[0]+bbox[2], bbox[1]+bbox[3]),  color=clr, thickness=2)
            c = c + 1
        im = cv2.rectangle(im, (gt[0], gt[1]), (gt[0]+gt[2], gt[1]+gt[3]), color=(0, 255, 0), thickness=2)
        cv2.putText(im, str(idx), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 4)
        cv2.imshow(video_name, im)
        cv2.waitKey(30000)
    cv2.destroyAllWindows()


def show_all_in_one(imgs, show_size=(256, 256), blank_size=2, window_name=None):
    sub_h, sub_w = imgs[0].shape[:2]
    col = int(show_size[1] / (sub_w + blank_size))
    row = int(show_size[0] / (sub_h + blank_size))
    shape = [show_size[0], show_size[1]]
    for i in range(2, len(imgs[0].shape)):
        shape.append(imgs[0].shape[i])

    merge_img = np.zeros(tuple(shape), imgs[0].dtype)
    max_cnt = len(imgs)
    cnt = 0
    for i in range(row):
        if cnt >= max_cnt:
            break
        for j in range(col):
            if cnt < max_cnt:
                im = imgs[cnt]
                t_h_start = i * (sub_h + blank_size)
                t_w_start = j * (sub_w + blank_size)
                t_h_end = t_h_start + im.shape[0]
                t_w_end = t_w_start + im.shape[1]
                merge_img[t_h_start:t_h_end, t_w_start:t_w_end] = im
                cnt = cnt +1
            else:
                break
    cv2.namedWindow(window_name)
    cv2.imshow(window_name, merge_img)


def main():
    tracker_dir = os.path.join(args.tracker_path, args.dataset)
    if 'GOT' not in args.dataset:
        trackers = glob(os.path.join(args.tracker_path, args.dataset, args.tracker_prefix+'*'))
        trackers = [x.split('/')[-1] for x in trackers]

        assert len(trackers) > 0
    else:

            trackers = glob(os.path.join(args.tracker_path, args.dataset, args.tracker_prefix + '*'))
            trackers = [x.split('/')[-1] for x in trackers]
            assert len(trackers) > 0

    args.num = min(args.num, len(trackers))
    root = os.path.join('/Evaluation', args.dataset)

    if 'OTB' in args.dataset:
        dataset = OTBDataset(args.dataset, root)
        dataset.set_tracker(tracker_dir, trackers)
        benchmark = OPEBenchmark(dataset)
        success_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_success, trackers), desc='eval success', total=len(trackers), ncols=100):
                success_ret.update(ret)
        precision_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_precision, trackers), desc='eval precision', total=len(trackers), ncols=100):
                precision_ret.update(ret)
        benchmark.show_result(success_ret, precision_ret, show_video_level=args.show_video_level)
        draw_bbx(dataset, 'video_name', start_frame=1)
    elif 'LaSOT' == args.dataset or 'LaSOT_ext' == args.dataset:
        dataset = LaSOTDataset(args.dataset, root)
        dataset.set_tracker(tracker_dir, trackers)
        benchmark = OPEBenchmark(dataset)
        success_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_success, trackers), desc='eval success', total=len(trackers), ncols=100):
                success_ret.update(ret)
        precision_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_precision, trackers), desc='eval precision', total=len(trackers), ncols=100):
                precision_ret.update(ret)
        norm_precision_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_norm_precision, trackers), desc='eval norm precision', total=len(trackers), ncols=100):
                norm_precision_ret.update(ret)
        benchmark.show_result(success_ret, precision_ret, norm_precision_ret, show_video_level=args.show_video_level)
        draw_bbx(dataset, 'cat-video_name', start_frame=1)
    elif 'UAV123' in args.dataset:
        dataset = UAVDataset(args.dataset, root)

        dataset.set_tracker(tracker_dir, trackers)
        benchmark = OPEBenchmark(dataset)
        success_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_success, trackers), desc='eval success', total=len(trackers), ncols=100):
                success_ret.update(ret)
        precision_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_precision, trackers), desc='eval precision', total=len(trackers), ncols=100):
                precision_ret.update(ret)
        benchmark.show_result(success_ret, precision_ret, show_video_level=args.show_video_level)
        draw_bbx(dataset, 'video_name', start_frame=1)

    elif 'GOT' in args.dataset:
        dataset = GOT10kDataset(args.dataset, root)

        dataset.set_tracker(tracker_dir, trackers)
        benchmark = OPEBenchmark(dataset)
        success_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_success, trackers), desc='eval success', total=len(trackers), ncols=100):
                success_ret.update(ret)
        precision_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_precision, trackers), desc='eval precision', total=len(trackers), ncols=100):
                precision_ret.update(ret)
        benchmark.show_result(success_ret, precision_ret, show_video_level=args.show_video_level)

    elif 'NFS30' in args.dataset:
        dataset = NFSDataset(args.dataset, root)

        dataset.set_tracker(tracker_dir, trackers)

        benchmark = OPEBenchmark(dataset)
        success_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_success, trackers), desc='eval success', total=len(trackers), ncols=100):
                success_ret.update(ret)
        precision_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_precision, trackers), desc='eval precision', total=len(trackers), ncols=100):
                precision_ret.update(ret)
        benchmark.show_result(success_ret, precision_ret, show_video_level=args.show_video_level)
        draw_bbx(dataset, 'video_name', 1)

    elif 'NFS240' in args.dataset:
        dataset = NFSDataset(args.dataset, root)

        dataset.set_tracker(tracker_dir, trackers)
        benchmark = OPEBenchmark(dataset)
        success_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_success, trackers), desc='eval success', total=len(trackers), ncols=100):
                success_ret.update(ret)
        precision_ret = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval_precision, trackers), desc='eval precision', total=len(trackers), ncols=100):
                precision_ret.update(ret)
        benchmark.show_result(success_ret, precision_ret, show_video_level=args.show_video_level, helight_threshold=0.7)
        draw_bbx(dataset, 'video_name', start_frame=1)

    elif args.dataset in ['VOT2016', 'VOT2017', 'VOT2018', 'VOT2019']:
        dataset = VOTLTDataset(args.dataset, root)
        dataset.set_tracker(tracker_dir, trackers)
        ar_benchmark = AccuracyRobustnessBenchmark(dataset)
        ar_result = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(ar_benchmark.eval, trackers), desc='eval ar', total=len(trackers), ncols=100):
                ar_result.update(ret)

        benchmark = EAOBenchmark(dataset)
        eao_result = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval, trackers), desc='eval eao', total=len(trackers), ncols=100):
                eao_result.update(ret)
        ar_benchmark.show_result(ar_result, eao_result, show_video_level=args.show_video_level)
    elif 'VOT2018-LT' == args.dataset or 'VOT2019-LT' == args.dataset or 'VOT2022-LT' == args.dataset:
        dataset = VOTLTDataset(args.dataset, root)
        dataset.set_tracker(tracker_dir, trackers)
        benchmark = F1Benchmark(dataset)
        f1_result = {}
        with Pool(processes=args.num) as pool:
            for ret in tqdm(pool.imap_unordered(benchmark.eval, trackers), desc='eval f1', total=len(trackers), ncols=100):
                f1_result.update(ret)
        benchmark.show_result(f1_result, show_video_level=args.show_video_level)

    draw_success_precision(success_ret, trackers, dataset.videos, attr=dataset.name, precision_ret=precision_ret, norm_precision_ret=None, bold_name='Ours', axis=[0, 1])


if __name__ == "__main__":
    main()
