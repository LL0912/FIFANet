import argparse
import sys
import os
import torch
from trainer_apis import build_trainer
from infer_apis import build_infer
from utils import read_config,set_random_seed
import torch.distributed as dist
# torch.backends.cudnn.enabled = False
def Argparse():
    parser = argparse.ArgumentParser(description='Infrared small target detection training')
    parser.add_argument('-c', '--cfg', type=str, default="/home/ll20/code/SITS_Cls/config/single_image_dataset/EuroCrops/SK_Mulevel.py",help='File path of config')
    parser.add_argument('-r', '--random_seed', type=int, default=None, help='Random seed')
    parser.add_argument('-t', '--train_mode', type=str, default='train_mode', help='train mode, test mode and infer mode')
    parser.add_argument('-dp', '--data_parallel', action='store_false', default=True, help='test mode')
    parser.add_argument("--local-rank", type=int,default=-1, help="Automatically passed by distributed launcher (DO NOT SET MANUALLY)")
    return parser.parse_args()


if __name__ == "__main__":
    args = Argparse()
    if args.train_mode != 'infer_mode':
        config = read_config(args.cfg, "train_config")
        # 定位到 trainer.params.meta
        meta = config['trainer']['params']['meta']

        # 注入配置文件路径
        meta.update(config_path=args.cfg)

        # 注入随机种子
        random_seed = args.random_seed
        if random_seed is not None:
            set_random_seed(random_seed)
            meta.update(random_seed=random_seed)

        # 注入设备相关参数
        if args.data_parallel:
            meta.update(use_ddp=True)
            meta.update(local_rank=int(os.environ["LOCAL_RANK"]))
        else:
            meta.setdefault('use_ddp', False)
            meta.setdefault('gpu_ids', [0])

        trainer = build_trainer(config)

        if args.train_mode == 'train_mode':
            trainer.run()
        elif args.train_mode == 'test_mode':
            trainer.test()
    else:
        config = read_config(args.cfg,"infer_config")

        infer = build_infer(config)
        
        infer.infer_image()


        


