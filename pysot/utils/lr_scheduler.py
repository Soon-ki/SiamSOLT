# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import math

import numpy as np
from torch.optim.lr_scheduler import _LRScheduler

from pysot.core.config import cfg


class LRScheduler(_LRScheduler):
    def __init__(self, optimizer, last_epoch=-1):
        if 'lr_spaces' not in self.__dict__:
            raise Exception('lr_spaces must be set in "LRSchduler"')
        super(LRScheduler, self).__init__(optimizer, last_epoch)

    def get_cur_lr(self):
        return self.lr_spaces[self.last_epoch]

    def get_lr(self):
        epoch = self.last_epoch
        return [self.lr_spaces[epoch] * pg['initial_lr'] / self.start_lr
                for pg in self.optimizer.param_groups]

    def __repr__(self):
        return "({}) lr spaces: \n{}".format(self.__class__.__name__,
                                             self.lr_spaces)


class LogScheduler(LRScheduler):
    def __init__(self, optimizer, start_lr=0.03, end_lr=5e-4,
                 epochs=50, last_epoch=-1, **kwargs):
        self.start_lr = start_lr
        self.end_lr = end_lr
        self.epochs = epochs
        self.lr_spaces = np.logspace(math.log10(start_lr),
                                     math.log10(end_lr),
                                     epochs)

        super(LogScheduler, self).__init__(optimizer, last_epoch)


class MultiStepLogScheduler(LRScheduler):
    #  比LogScheduler还陡峭
    def __init__(self, optimizer, start_lr=0.01, end_lr=None,
                 steps=[0, 10, 20, 30, 40], mult=0.5, epochs=50,
                 last_epoch=-1, **kwargs):
        if end_lr is not None:
            if start_lr is None:
                start_lr = end_lr / (mult ** (len(steps)))
            else:
                mult = math.pow(end_lr/start_lr, 1. / len(steps))
        self.start_lr = start_lr
        self.lr_spaces = self._build_lr(start_lr, steps, mult, epochs)
        self.mult = mult
        self.steps = steps

        super(MultiStepLogScheduler, self).__init__(optimizer, last_epoch)

    def _build_lr(self, start_lr, steps, mult, epochs):
        lr = [0] * epochs
        lr[0] = start_lr

        assert steps[0] == 0

        len_steps = len(steps)
        if steps[len_steps-1] < epochs:
            steps.append(epochs)
        len_steps = len(steps) - 1
        log_lrs = []
        for ls in range(1, len_steps):
            start = start_lr * (mult ** (ls-1))
            end = start_lr * (mult ** ls)
            log_lr = np.logspace(math.log10(start),
                                     math.log10(end),
                                     steps[ls])

            for s in range(steps[ls]):
                log_lrs.append(log_lr[s])


        return np.array(log_lrs, dtype=np.float32)



class MultiStepCosScheduler(LRScheduler):
    #  比LogScheduler还陡峭
    def __init__(self, optimizer, start_lr=0.01, end_lr=None,
                 steps=[0, 10, 20, 30, 40], mult=0.5, epochs=50,
                 last_epoch=-1, **kwargs):
        if end_lr is not None:
            if start_lr is None:
                start_lr = end_lr / (mult ** (len(steps)))
            else:
                mult = math.pow(end_lr/start_lr, 1. / len(steps))
        self.start_lr = start_lr
        self.lr_spaces = self._build_lr(start_lr, steps, mult, epochs)
        self.mult = mult
        self.steps = steps

        super(MultiStepCosScheduler, self).__init__(optimizer, last_epoch)

    def _build_lr(self, start_lr, steps, mult, epochs):
        lr = [0] * epochs
        lr[0] = start_lr

        assert steps[0] == 0

        len_steps = len(steps)
        if steps[len_steps-1] < epochs:
            steps.append(epochs)
        len_steps = len(steps) - 1
        cos_lrs = []
        for ls in range(1, len_steps):
            start = start_lr * (mult ** (ls-1))
            end = start_lr * (mult ** ls)
            index = np.arange(steps[ls]).astype(np.float32)

            cos_lr = end + (start - end) * (1. + np.cos(index * np.pi / epochs)) * 0.5

            for s in range(steps[ls]):
                cos_lrs.append(cos_lr[s])


        return np.array(cos_lrs, dtype=np.float32)


class StepScheduler(LRScheduler):
    def __init__(self, optimizer, start_lr=0.01, end_lr=None,
                 step=10, mult=0.1, epochs=50, last_epoch=-1, **kwargs):
        if end_lr is not None:
            if start_lr is None:
                start_lr = end_lr / (mult ** (epochs // step))
            else:  # for warm up policy
                mult = math.pow(end_lr/start_lr, 1. / (epochs // step))
        self.start_lr = start_lr
        self.lr_spaces = self.start_lr * (mult**(np.arange(epochs) // step))
        self.mult = mult
        self._step = step

        super(StepScheduler, self).__init__(optimizer, last_epoch)


class MultiStepScheduler(LRScheduler):
    def __init__(self, optimizer, start_lr=0.01, end_lr=None,
                 steps=[10, 20, 30, 40], mult=0.5, epochs=50,
                 last_epoch=-1, **kwargs):
        if end_lr is not None:
            if start_lr is None:
                start_lr = end_lr / (mult ** (len(steps)))
            else:
                mult = math.pow(end_lr/start_lr, 1. / len(steps))
        self.start_lr = start_lr
        self.lr_spaces = self._build_lr(start_lr, steps, mult, epochs)
        self.mult = mult
        self.steps = steps

        super(MultiStepScheduler, self).__init__(optimizer, last_epoch)

    def _build_lr(self, start_lr, steps, mult, epochs):
        lr = [0] * epochs
        lr[0] = start_lr
        for i in range(1, epochs):
            lr[i] = lr[i-1]
            if i in steps:
                lr[i] *= mult
        return np.array(lr, dtype=np.float32)


class LinearStepScheduler(LRScheduler):
    def __init__(self, optimizer, start_lr=0.01, end_lr=0.005,
                 epochs=50, last_epoch=-1, **kwargs):
        self.start_lr = start_lr
        self.end_lr = end_lr
        self.lr_spaces = np.linspace(start_lr, end_lr, epochs)
        super(LinearStepScheduler, self).__init__(optimizer, last_epoch)


class CosStepScheduler(LRScheduler):
    def __init__(self, optimizer, start_lr=0.01, end_lr=0.005,
                 epochs=50, last_epoch=-1, **kwargs):
        self.start_lr = start_lr
        self.end_lr = end_lr
        self.lr_spaces = self._build_lr(start_lr, end_lr, epochs)

        super(CosStepScheduler, self).__init__(optimizer, last_epoch)

    def _build_lr(self, start_lr, end_lr, epochs):
        index = np.arange(epochs).astype(np.float32)
        lr = end_lr + (start_lr - end_lr) * (1. + np.cos(index * np.pi / epochs)) * 0.5
        return lr.astype(np.float32)


class WarmUPScheduler(LRScheduler):
    def __init__(self, optimizer, warmup, normal, epochs=50, last_epoch=-1):
        warmup = warmup.lr_spaces  # [::-1]
        normal = normal.lr_spaces
        self.lr_spaces = np.concatenate([warmup, normal])
        self.start_lr = normal[0]

        super(WarmUPScheduler, self).__init__(optimizer, last_epoch)


LRs = {
    'log': LogScheduler,
    'step': StepScheduler,
    'multi-step': MultiStepScheduler,
    'linear': LinearStepScheduler,
    'cos': CosStepScheduler,
    'multi-step-log': MultiStepLogScheduler,
    'multi-step-cos': MultiStepCosScheduler
}


def _build_lr_scheduler(optimizer, config, epochs=50, last_epoch=-1):
    return LRs[config.TYPE](optimizer, last_epoch=last_epoch,
                            epochs=epochs, **config.KWARGS)


def _build_warm_up_scheduler(optimizer, epochs=50, last_epoch=-1):
    warmup_epoch = cfg.TRAIN.LR_WARMUP.EPOCH
    sc1 = _build_lr_scheduler(optimizer, cfg.TRAIN.LR_WARMUP,
                              warmup_epoch, last_epoch)
    sc2 = _build_lr_scheduler(optimizer, cfg.TRAIN.LR,
                              epochs - warmup_epoch, last_epoch)
    return WarmUPScheduler(optimizer, sc1, sc2, epochs, last_epoch)


def build_lr_scheduler(optimizer, epochs=50, last_epoch=-1):
    if cfg.TRAIN.LR_WARMUP.WARMUP:
        return _build_warm_up_scheduler(optimizer, epochs, last_epoch)
    else:
        return _build_lr_scheduler(optimizer, cfg.TRAIN.LR,
                                   epochs, last_epoch)


if __name__ == '__main__':
    import torch.nn as nn
    from torch.optim import SGD
    import matplotlib.pyplot as plt
    import numpy as np


    class Net(nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            self.conv = nn.Conv2d(10, 10, kernel_size=3)

    def lr_list(lr):
        lrs = []
        for i in range(50):
            lr.step(epoch=i)
            lrs.append(lr.get_cur_lr())
        return lrs

    x_axis = np.linspace(1, 50, 50)
    fig = plt.figure()
    ax1 = fig.add_subplot(171)
    ax2 = fig.add_subplot(172)
    ax3 = fig.add_subplot(173)
    ax4 = fig.add_subplot(174)
    ax5 = fig.add_subplot(175)
    ax6 = fig.add_subplot(176)
    ax7 = fig.add_subplot(177)

    net = Net().parameters()
    optimizer = SGD(net, lr=0.01)
    cfg.TRAIN.LR_WARMUP.WARMUP = False
    # test1
    step = {
            'type': 'step',
            'start_lr': 0.01,
            'step': 10,
            'mult': 0.5
            }
    lr = StepScheduler(optimizer, start_lr=step['start_lr'], step=step['step'], mult=step['mult'])

    steplrs = lr_list(lr)
    ax1.plot(x_axis, steplrs)
    ax1.set_title('StepScheduler')

    log = {
            'type': 'log',
            'start_lr': 0.01,
            'end_lr': 0.00005,
            }
    lr = LogScheduler(optimizer, start_lr=log['start_lr'], end_lr=log['end_lr'])

    loglrs = lr_list(lr)
    ax2.plot(x_axis, loglrs)
    ax2.set_title('LogScheduler')

    multi_step = {
            'type': 'multi-step',
            "start_lr": 0.01,
            "mult": 0.5,
            "steps": [10, 15, 20]
            }
    lr = MultiStepScheduler(optimizer, start_lr=multi_step['start_lr'], mult=multi_step['mult'], steps=multi_step['steps'])

    multisteplrs = lr_list(lr)
    ax3.plot(x_axis, multisteplrs)
    ax3.set_title('MultiStepScheduler')

    cos = {
            "type": 'cos',
            'start_lr': 0.01,
            'end_lr': 0.0005,
            }
    lr = CosStepScheduler(optimizer, start_lr=cos['start_lr'], end_lr=cos['end_lr'])

    coslrs = lr_list(lr)
    ax4.plot(x_axis, coslrs)
    ax4.set_title('CosStepScheduler')

    multisteplog = {
        "type": 'multisteplog',
        'start_lr': 0.01,
        "mult": 0.5,
        "steps": [0, 10, 20, 30, 40],
    }
    lr = MultiStepLogScheduler(optimizer, start_lr=multisteplog['start_lr'], mult=multisteplog['mult'], steps=multisteplog['steps'])

    multisteploglrs = lr_list(lr)

    ax5.plot(x_axis, multisteploglrs)
    ax5.set_title('MultiStepLogScheduler')

    multistepcos = {
        "type": 'multistepcos',
        'start_lr': 0.01,
        "mult": 0.5,
        "steps": [0, 10, 20, 30, 40],
    }
    lr = MultiStepCosScheduler(optimizer, start_lr=multistepcos['start_lr'], mult=multistepcos['mult'],
                               steps=multistepcos['steps'])

    multistepcoslrs = lr_list(lr)

    ax6.plot(x_axis, multistepcoslrs)
    ax6.set_title('MultiStepCosScheduler')

    plt.tight_layout()  # 自动调整子图参数，使之填充整个图形区域
    plt.show()

