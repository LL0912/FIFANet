from abc import ABC, abstractmethod
import os
import shutil
import torch
from utils.logging_tool import basic_logging
from utils.scalar_recorder import ScalarRecorder
from utils.dict_recorder import DictRecorder

class BaseTrainer(ABC):
    def __init__(self, model,dataset, loss_function, optimizer, lr_scheduler, meta):
        self.cfg_model = model
        self.cfg_dataset = dataset
        self.cfg_loss_function = loss_function
        self.cfg_optimizer = optimizer
        self.cfg_lr_scheduler = lr_scheduler
        self.meta = meta
      
        self.recoder = dict()
        self._build_device()
        self._build_log()
        self._copy_config()

    def _build_scalar_recoder(self):
        return ScalarRecorder()

    def _build_dict_recorder(self):
        return DictRecorder()

    def _build_device(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _build_log(self):
        folder_path = os.path.join(self.meta["save_path"],self.meta["model_name"])
        self.save_path =folder_path

        if not os.path.exists(folder_path):
            print("create save folder path!")
            os.makedirs(folder_path, exist_ok=True)
        else:
            print(folder_path,"folder path already exists")
        
        #add logging
        self.logger = basic_logging(self.meta["model_name"],folder_path)
        

    def _copy_config(self):
        config_name = os.path.basename(self.meta['config_path'])
        shutil.copyfile(self.meta['config_path'], os.path.join(self.save_path, config_name))

    def clip_recoder_grad_norm(self, model, grad_l2_norm):
        if not (self.meta['clip_grad'] is None):
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.meta['clip_grad'])

        total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), 2.0) for p in model.parameters()]), 2.0)
        grad_l2_norm.update_scalar(total_norm.item())

    # @abstractmethod
    # def _build_train_dataloader(self):
    #     pass


    # @abstractmethod
    # def _train(self, epoch):
    #     pass

    # @abstractmethod
    # def _validation(self, epoch,data_loader,val_mode):
    #     pass

    # @abstractmethod
    # def _save_checkpoint(self,epoch):
    #     pass

    @abstractmethod
    def run(self, validation=True):
        pass
