from utils import DATASETS, build_from_cfg
import torch.utils.data as Data
def build_data_loader(cfg,batch_size,num_workers,shuffle):
    dataset=build_from_cfg(cfg, DATASETS)
    data_loader = Data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return data_loader

def build_dataset(cfg):
    dataset=build_from_cfg(cfg, DATASETS)
    return dataset