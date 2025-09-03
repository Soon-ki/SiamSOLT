import argparse
import os
import warnings
import sys

warnings.filterwarnings('ignore')

curPath = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(curPath)[0]
sys.path.append(rootPath)

def parse_args():
    """
    Args for training.
    """

    parser = argparse.ArgumentParser(description='parse args for training')
    # For train
    parser.add_argument('--script', type=str, default='train', help='training script name')
    parser.add_argument('--config', type=str, default='config', help='yaml configure file name')
    parser.add_argument('--save', type=str, default='/train_result',
                        help='root directory to save checkpoints, logs, and tensorboard')
    parser.add_argument('--mode', type=str, choices=['single', 'multiple'], default='single',
                        help='train on single gpu or multiple gpus')
    parser.add_argument('--nproc', type=int, help='number of GPUs per node')  # Specify when mode is multiple

    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    if args.mode == 'single':
        train_cmd = 'python run_training.py'
    elif args.mode == 'multiple':
        train_cmd = 'python -m torch.distributed.launch --nproc_per_node %d ' \
                    '--master_addr 127.0.0.2 --master_port 6666 run_training.py ' \
                    % args.nproc
    else:
        raise ValueError("ERROR: mode should be 'single' or 'multiple'")
    os.system(train_cmd)



if __name__ == '__main__':
    main()
