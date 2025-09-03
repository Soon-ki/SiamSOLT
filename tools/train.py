# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import argparse
import gc
import logging
import os
import time
import math
import json
import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tensorboardX import SummaryWriter
from torch.nn.utils import clip_grad_norm_
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from pysot.utils.lr_scheduler import build_lr_scheduler
from pysot.utils.log_helper import init_log, print_speed, add_file_handler
from pysot.utils.distributed import dist_init, reduce_gradients, average_reduce, get_rank, get_world_size
from pysot.utils.model_load import load_pretrain, restore_from
from pysot.utils.average_meter import AverageMeter
from pysot.utils.misc import describe, commit
from pysot.models.solt import ModelBuilder
from pysot.datasets.multi_samples import TrkDataset
from pysot.core.config import cfg
import matplotlib.pyplot as plt
from prefetch_generator import BackgroundGenerator


logger = logging.getLogger('global')
parser = argparse.ArgumentParser(description='siamsolt tracking')
parser.add_argument('--cfg', type=str, default='../experiments/siamsolt/config.yaml',
                    help='configuration of tracking')
parser.add_argument('--seed', type=int, default=123456,
                    help='random seed')
parser.add_argument('--local_rank', type=int, default=0,
                    help='compulsory for pytorch launcer')
args = parser.parse_args()



class DataLoaderX(DataLoader):
    def __iter__(self):
        return BackgroundGenerator(super().__iter__())


def seed_torch(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_data_loader():
    logger.info("build train dataset")
    # train_dataset
    train_dataset = TrkDataset()
    logger.info("build dataset done")

    train_sampler = DistributedSampler(train_dataset)
    train_loader = DataLoaderX(train_dataset,
                               batch_size=cfg.TRAIN.BATCH_SIZE,
                               num_workers=cfg.TRAIN.NUM_WORKERS,
                               pin_memory=True,
                               sampler=train_sampler)

    return train_loader


def build_opt_lr(model, current_epoch=0):
    # The last 10 epoch

    if current_epoch >= cfg.BACKBONE.TRAIN_EPOCH:
            for param in model.backbone.parameters():
                param.requires_grad = True
            for m in model.backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.train()

    else:
            for param in model.backbone.parameters():
                param.requires_grad = False
            for m in model.backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            # SET CHANNEL_REDUCE PARAMETERS
            for layer in cfg.BACKBONE.CHANNEL_REDUCE_LAYERS:
                for param in getattr(model.backbone, layer).parameters():
                    param.requires_grad = True

    trainable_params = []

    trainable_params += [{'params': filter(lambda x: x.requires_grad, model.backbone.parameters()), 'lr': cfg.BACKBONE.LAYERS_LR * cfg.TRAIN.BASE_LR}]

    trainable_params += [{'params': model.car_head.parameters(), 'lr': cfg.TRAIN.BASE_LR}]


    if cfg.TRAIN.ATTENTION:

        trainable_params += [{'params': model.attention.parameters(), 'lr': cfg.TRAIN.BASE_LR}]


    optimizer = torch.optim.SGD(trainable_params,
                                momentum=cfg.TRAIN.MOMENTUM,
                                weight_decay=cfg.TRAIN.WEIGHT_DECAY)

    lr_scheduler = build_lr_scheduler(optimizer, epochs=cfg.TRAIN.EPOCH)
    lr_scheduler.step(cfg.TRAIN.START_EPOCH)
    return optimizer, lr_scheduler


def log_grads(model, tb_writer, tb_index):
    def weights_grads(model):
        grad = {}
        weights = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad[name] = param.grad
                weights[name] = param.data
        return grad, weights

    grad, weights = weights_grads(model)
    feature_norm, car_norm = 0, 0
    for k, g in grad.items():
        _norm = g.data.norm(2)
        weight = weights[k]
        w_norm = weight.norm(2)
        if 'feature' in k:
            feature_norm += _norm ** 2
        else:
            car_norm += _norm ** 2

        tb_writer.add_scalar('grad_all/'+k.replace('.', '/'),
                             _norm, tb_index)
        tb_writer.add_scalar('weight_all/'+k.replace('.', '/'),
                             w_norm, tb_index)
        tb_writer.add_scalar('w-g/'+k.replace('.', '/'),
                             w_norm/(1e-20 + _norm), tb_index)
    tot_norm = feature_norm + car_norm
    tot_norm = tot_norm ** 0.5
    feature_norm = feature_norm ** 0.5
    car_norm = car_norm ** 0.5

    tb_writer.add_scalar('grad/tot', tot_norm, tb_index)
    tb_writer.add_scalar('grad/feature', feature_norm, tb_index)
    tb_writer.add_scalar('grad/car', car_norm, tb_index)


def train(train_loader, model, optimizer, lr_scheduler, tb_writer, model_name):
    cur_lr = lr_scheduler.get_cur_lr()
    rank = dist.get_rank()

    average_meter = AverageMeter()

    def is_valid_number(x):
        return not(math.isnan(x) or math.isinf(x) or x > 1e4)

    world_size = torch.cuda.device_count()
    num_per_epoch = len(train_loader.dataset) // \
        cfg.TRAIN.EPOCH // (cfg.TRAIN.BATCH_SIZE * world_size)
    start_epoch = cfg.TRAIN.START_EPOCH
    epoch = start_epoch

    if not os.path.exists(cfg.TRAIN.SNAPSHOT_DIR) and \
            dist.get_rank() == 0:
        os.makedirs(cfg.TRAIN.SNAPSHOT_DIR)

    logger.info("model\n{}".format(describe(model.module)))
    end = time.time()
    for idx, data in enumerate(train_loader):

        if epoch != idx // num_per_epoch + start_epoch:
            epoch = idx // num_per_epoch + start_epoch

            if dist.get_rank() == 0:

                torch.save(
                    {'epoch': epoch,
                     'state_dict': model.module.state_dict(),
                     'optimizer': optimizer.state_dict()},
                    cfg.TRAIN.SNAPSHOT_DIR + '/' + model_name + '/' + 'checkpoint_e%d.pth' % (epoch))
                print("pth:", cfg.TRAIN.SNAPSHOT_DIR + '/' + model_name + '/' + 'checkpoint_e%d.pth' % (epoch))

            if cfg.BACKBONE.TRAIN_EPOCH == epoch:
                logger.info('start training backbone.')
                optimizer, lr_scheduler = build_opt_lr(model.module, epoch)
                logger.info("model\n{}".format(describe(model.module)))

            lr_scheduler.step(epoch)
            cur_lr = lr_scheduler.get_cur_lr()
            logger.info('epoch: {}'.format(epoch + 1))

            torch.cuda.empty_cache()
            gc.collect()

        tb_idx = idx
        if idx % num_per_epoch == 0 and idx != 0:
            for idx, pg in enumerate(optimizer.param_groups):
                logger.info('epoch {} lr {}'.format(epoch+1, pg['lr']))
                if rank == 0:
                    tb_writer.add_scalar('lr/group{}'.format(idx+1),
                                         pg['lr'], tb_idx)
            del pg

        data_time = average_reduce(time.time() - end)
        if rank == 0:
            tb_writer.add_scalar('time/data', data_time, tb_idx)

        outputs = model(data)
        loss = outputs['total_loss'].mean()
        optimizer.zero_grad()
        if is_valid_number(loss.data.item()):

            loss.backward()
            #reduce_gradients(model)

            if rank == 0 and cfg.TRAIN.LOG_GRADS:
                log_grads(model.module, tb_writer, tb_idx)

            clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP)
        optimizer.step()

        batch_time = time.time() - end
        batch_info = {}
        batch_info['batch_time'] = average_reduce(batch_time)
        batch_info['data_time'] = average_reduce(data_time)
        for k, v in sorted(outputs.items()):
            batch_info[k] = average_reduce(v.mean().data.item())

        average_meter.update(**batch_info)


        if rank == 0:
            for k, v in batch_info.items():
                tb_writer.add_scalar(k, v, tb_idx)

            if (idx+1) % cfg.TRAIN.PRINT_FREQ == 0:
                info = "Epoch: [{}][{}/{}] lr: {:.6f}\n".format(
                            epoch+1, (idx+1) % num_per_epoch,
                            num_per_epoch, cur_lr)
                for cc, (k, v) in enumerate(batch_info.items()):
                    if cc % 2 == 0:
                        info += ("\t{:s}\t").format(
                                getattr(average_meter, k))
                    else:
                        info += ("{:s}\n").format(
                                getattr(average_meter, k))

                logger.info(info)
                print_speed(idx+1+start_epoch*num_per_epoch,
                            average_meter.batch_time.avg,
                            cfg.TRAIN.EPOCH * num_per_epoch)

        del batch_info, loss, outputs, data

        end = time.time()


def train_test(train_loader):
    for idx, data in enumerate(train_loader):
        #if idx >= 0:
        #    continue
        print('****************************************')
        print('template=', len(data['template']))
        print('search=', len(data['search']))
        print('label_cls=', len(data['label_cls']))
        print('target_box=', data['target_box'].shape)
        print('search_box=', len(data['bbox']))
        logger.info(idx)


def main(settings):
    seed_torch(args.seed)

    logger.info("init done")
    model_name = 'solt'

    cfg.merge_from_file(args.cfg)
    if settings.rank == 0:
        if not os.path.exists(cfg.TRAIN.LOG_DIR):
            os.makedirs(cfg.TRAIN.LOG_DIR)
        init_log('global', logging.INFO)
        if cfg.TRAIN.LOG_DIR:
            add_file_handler('global',
                             os.path.join(cfg.TRAIN.LOG_DIR, 'logs.txt'),
                             logging.INFO)

        logger.info("Version Information: \n{}\n".format(commit()))
        logger.info("config \n{}".format(json.dumps(cfg, indent=4)))

    model = ModelBuilder().train().cuda()
    if settings.rank != -1:
        model = DDP(model, device_ids=[settings.rank], find_unused_parameters=True)
        settings.device = torch.device('cuda:%d' % settings.rank)
    else:
        settings.device = torch.device('cuda:0')

    if cfg.BACKBONE.PRETRAINED and cfg.TRAIN.START_EPOCH == 0:
        cur_path = os.path.dirname(os.path.realpath(__file__))

        backbone_path = os.path.join(cur_path, cfg.BACKBONE.PRETRAINED)

        load_pretrain(model.module.backbone, backbone_path)

    if settings.rank == 0 and cfg.TRAIN.LOG_DIR:
        tb_writer = SummaryWriter(cfg.TRAIN.LOG_DIR)
    else:
        tb_writer = None

    train_loader = build_data_loader()

    if cfg.TRAIN.START_EPOCH == cfg.BACKBONE.TRAIN_EPOCH:
        optimizer, lr_scheduler = build_opt_lr(model.module,
                                               cfg.TRAIN.START_EPOCH - 1)
    else:
        optimizer, lr_scheduler = build_opt_lr(model.module,
                                               cfg.TRAIN.START_EPOCH)


    if cfg.TRAIN.RESUME:
        logger.info("resume from {}".format(cfg.TRAIN.RESUME))
        assert os.path.isfile(cfg.TRAIN.RESUME), '{} is not a valid file.'.format(cfg.TRAIN.RESUME)
        try:
            model, optimizer, cfg.TRAIN.START_EPOCH =  restore_from(model.module, optimizer, cfg.TRAIN.RESUME)

        except:
            model = load_pretrain(model.module, cfg.TRAIN.RESUME)

    elif cfg.TRAIN.PRETRAINED:
        if cfg.TRAIN.START_EPOCH == 0:
            model = load_pretrain(model.module, cfg.TRAIN.PRETRAINED)
        else:
            model, optimizer = load_pretrain(model.module, cfg.TRAIN.PRETRAINED, optimizer)

    model = DDP(model, device_ids=[settings.rank], find_unused_parameters=True)

    if cfg.TRAIN.START_EPOCH == cfg.BACKBONE.TRAIN_EPOCH:
        optimizer, lr_scheduler = build_opt_lr(model.module,
                                               cfg.TRAIN.START_EPOCH)

    logger.info(lr_scheduler)
    logger.info("model prepare done")

    train(train_loader, model, optimizer, lr_scheduler, tb_writer, model_name)


if __name__ == '__main__':
    class Settings:
        """
        Training settings, e.g. the paths to datasets and networks.
        """

        def __init__(self):
            self.set_default()

        def set_default(self):
            self.use_gpu = True


    parser = argparse.ArgumentParser(description='run a train scripts in train_settings')
    parser.add_argument('--local_rank', type=int, default=0, help='node rank for distributed training')
    parser.add_argument('--seed', type=int, default=123456, help='random seed')
    args = parser.parse_args()

    settings = Settings()
    settings.rank = args.local_rank
    settings.seed = args.seed

    main(settings)
