from utils import TRAINER
from .base_trainer import BaseTrainer
from loss import build_loss_function
from optimizer import build_optimizer, build_lr_scheduler
from models import build_model
from datasets import build_dataset
import torch
from utils import SegmentationMetricTPFNFP
import os
import time,datetime
from tqdm import tqdm



@TRAINER.register_module(name="ISTDTrainer")
class ISTDTrainer(BaseTrainer):
    def __init__(self, model,dataset, loss_function, optimizer, lr_scheduler, meta):
        super(ISTDTrainer,self).__init__(model=model,dataset=dataset, loss_function=loss_function, optimizer=optimizer, lr_scheduler=lr_scheduler, meta=meta)

        self.basic_loss_fn = build_loss_function(**self.cfg_loss_function)[0]
        self.model=build_model(self.cfg_model)
        self.cfg_optimizer['params'].update(params=self.model.parameters())
        self.optimizer = build_optimizer(self.cfg_optimizer)
        self.cfg_lr_scheduler['params'].update(optimizer=self.optimizer)
        self.scheduler = build_lr_scheduler(self.cfg_lr_scheduler)

        #是否使用DistributedDataParallel 
        self.use_ddp = self.meta["use_ddp"]
        if not self.use_ddp and self.len_gpu > 1:
            self.model = torch.nn.DataParallel(self.model, device_ids=self.device_ids)
            self.model.to(self.device)
        elif self.use_ddp and self.len_gpu > 1:
            self.model = self.model.cuda(self.meta["local_rank"])
            self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
            self.model.to(self.device)
            self.model = torch.nn.parallel.DistributedDataParallel(self.model, device_ids=[self.meta["local_rank"]], output_device=self.meta["local_rank"],find_unused_parameters=True)
            
    def _build_device(self):
        self.device_ids = [int(i) for i in self.cfg_trainer["params"]["gpu_ids"]]
        self.len_gpu = len(self.device_ids)
        if not self.use_ddp and self.len_gpu > 1:
            if torch.cuda.is_available():
                self.device = torch.device("cuda:%d" % self.device_ids[0])
        elif self.use_ddp and self.len_gpu > 1:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            if torch.cuda.is_available():
                self.world_size = torch.cuda.device_count() # 总GPU数
                self.local_rank=int(os.environ["LOCAL_RANK"]) 
                torch.cuda.set_device(self.local_rank)
                torch.distributed.init_process_group(
                    backend="nccl", init_method="env://", rank=self.local_rank, world_size=self.world_size)
        else:
            self.device = torch.device("cpu")
        
    def _build_recoder(self):
        self.loss_recorder = self._build_scalar_recoder()
        self.grad_l2_norm = self._build_scalar_recoder()
        self.val_recorder_epoch = self._build_dict_recorder()
        self.test_recorder_epoch = self._build_dict_recorder()
        self.val_recorder_fold = self._build_dict_recorder()
        self.test_recorder_fold = self._build_dict_recorder()
        self.metric=SegmentationMetricTPFNFP(nclass=1)
        self.best_miou = 0
        self.iter_num=0

    def _reset_recorder(self):
        self.loss_recorder.reset()
        self.grad_l2_norm.reset()
        self.val_recorder_epoch.reset()
        self.test_recorder_epoch.reset()
    
    def _build_train_dataloader(self,fold):

        self.cfg_dataset["params"].update(fold_num=fold)
        self.cfg_dataset["params"].update(mode="train")
        train_dataset=build_dataset(self.cfg_dataset)
        train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=self.cfg_dataset["batch_size"], shuffle=self.cfg_dataset["shuffle"], num_workers=self.cfg_dataset["num_workers"], pin_memory=True)
        self.cfg_dataset["params"].update(mode="val")
        self.cfg_dataset["params"].update(istraining=False)
        val_dataset=build_dataset(self.cfg_dataset)
        val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=self.cfg_dataset["batch_size"], shuffle=self.cfg_dataset["shuffle"], num_workers=self.cfg_dataset["num_workers"], pin_memory=True)
        self.cfg_dataset["params"].update(mode="test")
        test_dataset=build_dataset(self.cfg_dataset)
        test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=self.cfg_dataset["batch_size"], shuffle=self.cfg_dataset["shuffle"], num_workers=self.cfg_dataset["num_workers"], pin_memory=True)
        return train_dataloader, val_dataloader, test_dataloader


    def _train_one_epoch(self, train_loader,epoch):
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        base_log = "Epoch-Iter: [{:d}/{:d}]  || Loss: {:.4f}={:.4f}+{:.4f} || " \
                   "Cost Time: {}"
        
        for idx, batch in enumerate(train_loader):
            self.optimizer.zero_grad()

            batch_data, batch_masks = batch
            batch_data = batch_data.to(self.device)
            batch_masks = batch_masks.to(self.device)

            pred_logits = self.model(batch_data)
         
            all_loss = self.basic_loss_fn(pred_logits.sigmoid(), batch_masks)
            #If you have other loss functions, you can calculate them here and add them to the total loss
            all_loss+=self.assist_loss_fn(pred_logits.sigmoid(), batch_masks)

            all_loss.backward()
            self.optimizer.step()

            total_loss += all_loss.item() * batch_data.size(0)
            total_samples += batch_data.size(0)

            self.iter_num += 1
            cost_string = str(datetime.timedelta(seconds=int(time.time() - self.start_time)))
            
            
            self.logger.info(base_log.format(epoch + 1, self.meta["max_epoch"], self.iter_num % self.iter_per_epoch,
                                                     self.iter_per_epoch,
                                                     all_loss.item(), loss_softiou.item(), loss_mse.item(),
                                                     cost_string, eta_string))
            

        avg_loss = total_loss / total_samples
        if self.scheduler is not None:
            self.scheduler.step()

        self.loss_recorder.update_scalar(avg_loss)
        
        # if self.rank == 0:
        #     logger.info(f"[Train][Epoch {self.epoch}] avg_loss={avg_loss:.6f}")

    def _validation(self,data_loader,mode):
        self.metric.reset()
        self.model.eval()

        with torch.no_grad():
            for iteration, data in tqdm(enumerate(data_loader)):
                batch_data, batch_labels = data
                batch_data = batch_data.to(self.device)
  
                pred_logits = self.model(batch_data)
                outputs = pred_logits.sigmoid()
                outputs = outputs.cpu().detach().numpy()

                self.metric.update(batch_labels, outputs)
            
            index_dict=self.metric.get_metric_all()
            if mode=="val":
                if index_dict["miou"]>self.best_miou:
                    self.best_miou=index_dict["miou"]
                    self._save_checkpoint(self.meta["best_iter"])
        return index_dict
                

    def _save_checkpoint(self,epoch):
        torch.save({'network_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict()},
                   os.path.join(self.save_path, self.meta["model_name"] + '_epoch_' + str(epoch) + '_model.pth'))
        
    def _load_checkpoint(self,epoch):
        checkpoint = torch.load(os.path.join(self.save_path, self.meta["model_name"] + '_epoch_' + str(epoch) + '_model.pth'))
        self.model.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        

    def _calculate_average_result(self,mode):
        if mode=="fold":
            epoch_mean_dict_val=self.val_recorder_epoch.get_mean_dict()
            self.val_recorder_fold.update_dict(epoch_mean_dict_val)
            epoch_mean_dict_test=self.test_recorder_epoch.get_mean_dict()
            self.test_recorder_fold.update_dict(epoch_mean_dict_test)
            return epoch_mean_dict_val,epoch_mean_dict_test
        elif mode=="final":
            fold_mean_dict_val=self.val_recorder_fold.get_mean_dict()
            self.val_recorder_fold.update_dict(fold_mean_dict_val)
            fold_mean_dict_test=self.test_recorder_fold.get_mean_dict()
            self.test_recorder_fold.update_dict(fold_mean_dict_test)    
            return fold_mean_dict_val,fold_mean_dict_test


    def _record_log(self,mode,epoch,index_dict):
        self.logger.info(f"mode: {mode}, epoch: {epoch:d}/{self.meta['max_epoch']:d},  "
                 f"mIoU: {index_dict['miou']:.4f}, F1: {index_dict['fscore']:.4f}, "
                 f"prec: {index_dict['prec']:.4f}, recall: {index_dict['recall']:.4f}, "
                 f"best_mIoU: {self.best_miou:.4f}")
        
    def _save_results_epoch(self,id,mode):
        if mode=="epoch":
            self.val_recorder_epoch.save_dict_to_excel(os.path.join(self.save_path,f"val_recorder_epoch_{id}.xlsx"))
            self.test_recorder_epoch.save_dict_to_excel(os.path.join(self.save_path,f"test_recorder_epoch_{id}.xlsx"))
        elif mode=="final":
            self.val_recorder_fold.save_dict_to_excel(os.path.join(self.save_path,f"val_recorder_fold_{id}.xlsx"))
            self.test_recorder_fold.save_dict_to_excel(os.path.join(self.save_path,f"test_recorder_fold_{id}.xlsx"))


    def run(self):

        self.recoder = self._build_recoder()
        self.start_time = time.time()
        if self.meta["start_iter"]!=0:
            self._load_checkpoint(self.meta["start_iter"])

        for i in range(self.meta["fold_num"]):
            #create the recoder for each fold
            self._reset_recorder()
            
            #build the dataloader for each fold
            train_dataloader, val_dataloader, test_dataloader = self._build_train_dataloader(i)
            
            for e in range(self.meta["max_epoch"]):
                self._train_one_epoch(train_dataloader,e)
                #validation
                index_dict=self._validation(val_dataloader,mode="val")
                self.val_recorder_epoch.update_dict(index_dict)
                self._record_log("val",e,index_dict)
                #test
                index_dict=self._validation(test_dataloader,mode="test")
                self.test_recorder_epoch.update_dict(index_dict)
                self._record_log("test",e,index_dict)  

                self._save_results_epoch(e,mode="epoch")

            #把当前记录的精度保存
            val_dict,test_dict=self._calculate_average_result(mode="fold")
            self._record_log("fold_val",e,val_dict)
            self._record_log("fold_test",e,test_dict)
        
        val_dict,test_dict=self._calculate_average_result(mode="final")
        self._record_log("fold_val",e,val_dict)
        self._record_log("fold_test",e,test_dict)


        self._save_results_epoch(i,mode="final")



        
