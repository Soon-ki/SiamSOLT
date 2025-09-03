import argparse
import importlib
import os
import random
import warnings

warnings.filterwarnings('ignore')

import cv2 as cv
import numpy as np
import torch.backends.cudnn
import torch.distributed as dist


import _init_paths


class Settings:
    """
    Training settings, e.g. the paths to datasets and networks.
    """

    def __init__(self):
        self.set_default()

    def set_default(self):
        self.use_gpu = True


def run_training(local_rank):

    settings = Settings()
    settings.rank = local_rank
    expr_module = importlib.import_module('tools.train_settings')
    expr_func = getattr(expr_module, 'run')

    expr_func(settings)


def main():
    parser = argparse.ArgumentParser(description='run a train scripts in train_settings')
    parser.add_argument('--local_rank', type=int, default=0, help='node rank for distributed training')
    args = parser.parse_args()
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(args.local_rank)
    run_training(args.local_rank)


if __name__ == '__main__':
    main()
