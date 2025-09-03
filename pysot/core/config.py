# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

from yacs.config import CfgNode as CN

__C = CN()

cfg = __C

__C.META_ARC = "siamsolt_googlenet"

__C.CUDA = False

# ------------------------------------------------------------------------ #
# Training options
# ------------------------------------------------------------------------ #
__C.TRAIN = CN()

__C.TRAIN.EXEMPLAR_SIZE = 192
__C.TRAIN.BACKBONE_MULTIPLIER = 0.1
__C.TRAIN.INSTANCE_SIZE = 384
__C.TRAIN.SEARCH_SIZE = 384
__C.TRAIN.OUTPUT_SIZE = 25

__C.TRAIN.RESUME = ''

__C.TRAIN.PRETRAINED = ''

__C.TRAIN.LOG_DIR = 'pth'

__C.TRAIN.SNAPSHOT_DIR = 'pth'

__C.TRAIN.EPOCH = 20

__C.TRAIN.START_EPOCH = 0

__C.TRAIN.BATCH_SIZE = 32

__C.TRAIN.NUM_WORKERS = 12 # 1

__C.TRAIN.MOMENTUM = 0.9

__C.TRAIN.WEIGHT_DECAY = 0.0001

__C.TRAIN.CLS_WEIGHT = 1.0

__C.TRAIN.LOC_WEIGHT = 3.0

__C.TRAIN.CEN_WEIGHT = 1.0

__C.TRAIN.IOU_WEIGHT = 2.0

__C.TRAIN.GIOU_WEIGHT = 2.0

__C.TRAIN.L1_WEIGHT = 5.0

__C.TRAIN.PRINT_FREQ = 1

__C.TRAIN.LOG_GRADS = False

__C.TRAIN.GRAD_CLIP = 10.0

__C.TRAIN.BASE_LR = 0.001

__C.TRAIN.LR = CN()

__C.TRAIN.LR.TYPE = 'log'

__C.TRAIN.LR.KWARGS = CN(new_allowed=True)

__C.TRAIN.LR_WARMUP = CN()

__C.TRAIN.LR_WARMUP.WARMUP = True

__C.TRAIN.LR_WARMUP.TYPE = 'step'

__C.TRAIN.LR_WARMUP.EPOCH = 5

__C.TRAIN.LR_WARMUP.KWARGS = CN(new_allowed=True)

__C.TRAIN.NUM_CLASSES = 2

__C.TRAIN.NUM_CONVS = 4

__C.TRAIN.PRIOR_PROB = 0.01

__C.TRAIN.LOSS_ALPHA = 0.25

__C.TRAIN.LOSS_GAMMA = 2.0

# ------------------------------------------------------------------------ #
# Dataset options
# ------------------------------------------------------------------------ #
__C.DATASET = CN(new_allowed=True)
__C.DATASET.SAMPLER_MODE = 'causal'
__C.DATASET.MAX_GAP = 200
# Augmentation
# for template
__C.DATASET.TEMPLATE = CN()
__C.DATASET.TEMPLATE.NUM = 1
__C.DATASET.TRAIN_CLS = False
# for detail discussion
__C.DATASET.TEMPLATE.SHIFT = 4

__C.DATASET.TEMPLATE.SCALE = 0.05

__C.DATASET.TEMPLATE.BLUR = 0.0

__C.DATASET.TEMPLATE.FLIP = 0.0

__C.DATASET.TEMPLATE.COLOR = 1.0

__C.DATASET.SEARCH = CN()
__C.DATASET.SEARCH.NUM = 1
__C.DATASET.SEARCH.SHIFT = 64

__C.DATASET.SEARCH.SCALE = 0.18

__C.DATASET.SEARCH.BLUR = 0.0

__C.DATASET.SEARCH.FLIP = 0.0

__C.DATASET.SEARCH.COLOR = 1.0

# for detail discussion
__C.DATASET.NEG = 0.0

__C.DATASET.GRAY = 0.0

#__C.DATASET.NAMES = ('VID', 'COCO', 'DET', 'YOUTUBEBB', 'GOT', 'LaSOT', 'TrackingNet')
__C.DATASET.NAMES = ['YOUTUBEBB']
__C.DATASET.DATASETS_NAME = ['coco_seq', 'got10k', 'imagenetvid', 'lasot', 'tnl2k', 'trackingnet', 'webuav']
__C.DATASET.DATASETS_RATIO = [1, 1, 1, 1, 1, 1, 1]

__C.DATASET.COCO_DIR = CN()
__C.DATASET.COCO_DIR.ROOT = '/coco2017'

__C.DATASET.GOT10K_DIR = CN()
__C.DATASET.GOT10K_DIR.ROOT = '/GOT-10K/train_data'

__C.DATASET.IMAGENETVID_DIR = CN()
__C.DATASET.IMAGENETVID_DIR.ROOT = '/Imagenet/ILSVRC2015_VID'

__C.DATASET.LASOT_DIR = CN()
__C.DATASET.LASOT_DIR.ROOT = '/LaSOT/LaSOTBenchmark'

__C.DATASET.TNL2K_DIR = CN()
__C.DATASET.TNL2K_DIR.ROOT = '/TNL2K_CVPR2021/TNL2K_train_subset'

__C.DATASET.TRACKINGNET_DIR = CN()
__C.DATASET.TRACKINGNET_DIR.ROOT = '/trackingnet'

__C.DATASET.WEBUAV_DIR = CN()
__C.DATASET.WEBUAV_DIR.ROOT = '/WebUAV-3M/Train'


__C.DATASET.VID = CN()
__C.DATASET.VID.ROOT = '/vid_crop/crop511'
__C.DATASET.VID.ANNO = 'training_dataset/vid/train.json'
__C.DATASET.VID.FRAME_RANGE = 100
__C.DATASET.VID.NUM_USE = 100000  # repeat until reach NUM_USE

__C.DATASET.YOUTUBEBB = CN()
__C.DATASET.YOUTUBEBB.ROOT = '/ytbb/train'
__C.DATASET.YOUTUBEBB.ANNO = 'training_dataset/yt_bb/train.json'
__C.DATASET.YOUTUBEBB.FRAME_RANGE = 3
__C.DATASET.YOUTUBEBB.NUM_USE = 200000

__C.DATASET.COCO = CN()
__C.DATASET.COCO.ROOT = '/coco_crop/crop511'
__C.DATASET.COCO.ANNO = 'training_dataset/coco/train2017.json'
__C.DATASET.COCO.FRAME_RANGE = 1
__C.DATASET.COCO.NUM_USE = 100000

__C.DATASET.DET = CN()
__C.DATASET.DET.ROOT = '/det_crop/crop511'
__C.DATASET.DET.ANNO = 'training_dataset/det/train.json'
__C.DATASET.DET.FRAME_RANGE = 1
__C.DATASET.DET.NUM_USE = 200000

__C.DATASET.GOT = CN()
__C.DATASET.GOT.ROOT = '2/GOT-10K_crop/crop511'
__C.DATASET.GOT.ANNO = 'training_dataset/got10k/train.json'
__C.DATASET.GOT.FRAME_RANGE = 100
__C.DATASET.GOT.NUM_USE = 200000

__C.DATASET.LaSOT = CN()
__C.DATASET.LaSOT.ROOT = '/LaSOT_crop/LaSOTBenchmark/crop511'
__C.DATASET.LaSOT.ANNO = 'training_dataset/lasot/train.json'
__C.DATASET.LaSOT.FRAME_RANGE = 100
__C.DATASET.LaSOT.NUM_USE = 200000

__C.DATASET.TrackingNet = CN()
__C.DATASET.TrackingNet.ROOT = '/trackingnet_crop/crop511'
__C.DATASET.TrackingNet.ANNO = 'training_dataset/trackingnet/train.json'
__C.DATASET.TrackingNet.FRAME_RANGE = 100
__C.DATASET.TrackingNet.NUM_USE = 200000

__C.DATASET.WebUAV = CN()
__C.DATASET.WebUAV.ROOT = '/WebUAV/crop511'
__C.DATASET.WebUAV.ANNO = 'training_dataset/webuav/train.json'
__C.DATASET.WebUAV.FRAME_RANGE = 100
__C.DATASET.WebUAV.NUM_USE = 200000

__C.DATASET.VOS = CN()
__C.DATASET.VOS.ROOT = '/vos_crop/crop511'
__C.DATASET.VOS.ANNO = 'training_dataset/vos/train.json'
__C.DATASET.VOS.FRAME_RANGE = 4
__C.DATASET.VOS.NUM_USE = 600000

__C.DATASET.VIDEOS_PER_EPOCH = 800000
# ------------------------------------------------------------------------ #
# Backbone options
# ------------------------------------------------------------------------ #
__C.MODEL = CN()
__C.MODEL.HEAD_TYPE = 'CENTER'
__C.MODEL.HIDDEN_DIM = 256
__C.MODEL.HEAD_NUM_CHANNELS = 256
__C.MODEL.DROP_PATH_RATE = 0.1
__C.MODEL.RETURN_INTER = False
__C.MODEL.RETURN_STAGES = []
__C.MODEL.EXTRA_MERGER = False
__C.MODEL.NUM_OBJECT_QUERIES = 1

__C.MODEL.BACKBONE = CN()
__C.MODEL.BACKBONE.STRIDE = 16
__C.MODEL.BACKBONE.CAT_MODE = 'direct'
__C.MODEL.BACKBONE.MID_PE = False
__C.MODEL.BACKBONE.SEP_SEG = False
__C.MODEL.BACKBONE.MERGE_LAYER = 0
__C.MODEL.BACKBONE.ADD_CLS_TOKEN = False
__C.MODEL.BACKBONE.TOKEN_LEN = 1
__C.MODEL.BACKBONE.CLS_TOKEN_USE_MODE = 'ignore'
__C.MODEL.BACKBONE.ATTN_TYPE = 'concat'

__C.MODEL.BACKBONE.CE_LOC = [3, 6, 9]
__C.MODEL.BACKBONE.CE_KEEP_RATIO = [0.7, 0.7, 0.7]
__C.MODEL.BACKBONE.CE_TEMPLATE_RANGE = 'CTR_POINT'
__C.MODEL.BACKBONE.CE_START_EPOCH = 10
__C.MODEL.BACKBONE.CE_WARM_EPOCH = 20


__C.BACKBONE = CN()

# Backbone type, current only support googlenet;alexnet;
__C.BACKBONE.TYPE = 'googlenet'

__C.BACKBONE.KWARGS = CN(new_allowed=True)

# Pretrained backbone weights
__C.BACKBONE.PRETRAINED = ''

# Train backbone layers
__C.BACKBONE.TRAIN_LAYERS = []

# Train channel_layer
__C.BACKBONE.CHANNEL_REDUCE_LAYERS = []

# Layer LR
__C.BACKBONE.LAYERS_LR = 0.1

# Crop_pad
__C.BACKBONE.CROP_PAD = 4

# Switch to train layer
__C.BACKBONE.TRAIN_EPOCH = 10

# Backbone offset
__C.BACKBONE.OFFSET = 13

# Backbone stride
__C.BACKBONE.STRIDE = 8

# ------------------------------------------------------------------------ #
# Tracker options
# ------------------------------------------------------------------------ #
__C.TRACK = CN()

# SiamGAT
__C.TRAIN.ATTENTION = True

__C.TRACK.TYPE = 'SiamSOLT'

# Scale penalty
__C.TRACK.PENALTY_K = 0.04

# Window influence
__C.TRACK.WINDOW_INFLUENCE = 0.44

# Interpolation learning rate
__C.TRACK.LR = 0.4

# Exemplar size
__C.TRACK.EXEMPLAR_SIZE = 127
__C.TRACK.TEMPLATE_FACTOR = 2.0
__C.TRACK.TEMPLATE_CENTER_JITTER = 0
__C.TRACK.TEMPLATE_SCALE_JITTER = 0
# Instance size
__C.TRACK.INSTANCE_SIZE = 287
__C.TRACK.SEARCH_FACTOR = 4.0
__C.TRACK.SEARCH_CENTER_JITTER = 3
__C.TRACK.SEARCH_SCALE_JITTER = 0.25
# Context amount
__C.TRACK.CONTEXT_AMOUNT = 0.5

__C.TRACK.STRIDE = 8

__C.TRACK.OFFSET = 45

__C.TRACK.SCORE_SIZE = 25

__C.TRACK.hanming = True

__C.TRACK.REGION_S = 0.1

__C.TRACK.REGION_L = 0.44

__C.TRACK.DEFAULT = [10, 2, 0.7]
# ------------------------------------------------------------------------ #
# HP_SEARCH parameters
# ------------------------------------------------------------------------ #
__C.HP_SEARCH = CN()

__C.HP_SEARCH.OTB100 = [0.29467999, 0.31743263, 0.5815472776]
__C.HP_SEARCH.GOT_10k = [0.6902, 0.05106, 0.2986]
__C.HP_SEARCH.GOT_10k_val = [0.72723143, 0.00501944, 0.450350]
__C.HP_SEARCH.UAV123 = [0.3391, 0.06687, 0.1413]
__C.HP_SEARCH.LaSOT = [0.39408, 0.023479, 0.325776]
__C.HP_SEARCH.NFS30 = [0.6621, 0.03215, 0.2275]
__C.HP_SEARCH.NFS240 = [0.44715285, 0.026548, 0.2903311]
__C.HP_SEARCH.VOT2018_LT = [0.46229, 0.45815, 0.37706]
__C.HP_SEARCH.VOT2019_LT = [0.46229, 0.45815, 0.37706]
__C.HP_SEARCH.VOT2022_LT = [0.46229, 0.45815, 0.37706]