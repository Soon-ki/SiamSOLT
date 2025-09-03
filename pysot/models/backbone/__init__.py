# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

from pysot.models.backbone.googlenet_ou import Inception3_ou

BACKBONES = {
              'googlenet_ou': Inception3_ou,
            }


def get_backbone(name, **kwargs):
    backbone = BACKBONES[name](**kwargs)
    return backbone

