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
import torch.nn as nn
from optimizer.LRR_lr_scheduler import LR_Scheduler
import glob

@TRAINER.register_module(name="ISTDTrainer_compare")
class ISTDTrainer_compare(BaseTrainer):
    def __init__(self, model,dataset, loss_function, optimizer, lr_scheduler, meta):
        # Bug1 修复: 在 super().__init__() 之前提取设备参数，
        # 确保 _build_device() 被调用时 use_ddp / device_ids / len_gpu 已就绪
        self.use_ddp = meta["use_ddp"]
        self.device_ids = [int(i) for i in meta["gpu_ids"]]
        self.len_gpu = len(self.device_ids)

        super(ISTDTrainer_compare,self).__init__(model=model,dataset=dataset, loss_function=loss_function, optimizer=optimizer, lr_scheduler=lr_scheduler, meta=meta)

        
        # if self.cfg_model["type"]=="MSHNet_NSFPN" or self.cfg_model["type"]=="FGSeeNet":
        #     self.basic_loss_fn=build_loss_function(**self.cfg_loss_function)[0]

        # elif self.cfg_model["type"]=="LRRNet":
        #     self.basic_loss_fn,self.assistant_loss_fn_1,self.assistant_loss_fn_2=build_loss_function(**self.cfg_loss_function)

        # elif self.cfg_model["type"]=="PVT" or self.cfg_model["type"]=="PVT_freq" or self.cfg_model["type"]=="ConvfreqModel":
        #     self.basic_loss_fn,self.assistant_loss_fn_1=build_loss_function(**self.cfg_loss_function)

        self.loss_fns = build_loss_function(**self.cfg_loss_function["loss_name"])
        self.loss_weights = self.cfg_loss_function["loss_weight"]

        self.model=build_model(self.cfg_model)

        # Bug2 修复: 在构建 optimizer 之前完成所有模型修改（cuda / SyncBN），
        # 确保 optimizer 持有的参数引用与最终模型一致
        if self.use_ddp and self.len_gpu > 1:
            self.model = self.model.cuda(self.meta["local_rank"])
            self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
        else:
            self.model.to(self.device)

        self.cfg_optimizer['params'].update(params=self.model.parameters())
        self.optimizer = build_optimizer(self.cfg_optimizer)
        if self.cfg_lr_scheduler is not None:
            self.cfg_lr_scheduler['params'].update(optimizer=self.optimizer)
            self.scheduler = build_lr_scheduler(self.cfg_lr_scheduler)
        else:
            self.scheduler = None

        # 最后包装 DP/DDP/单卡，保证 optimizer 已持有正确的参数引用
        if not self.use_ddp and self.len_gpu > 1:
            self.model = torch.nn.DataParallel(self.model, device_ids=self.device_ids)
        elif self.use_ddp and self.len_gpu > 1:
            self.model = torch.nn.parallel.DistributedDataParallel(self.model, device_ids=[self.meta["local_rank"]], output_device=self.meta["local_rank"],find_unused_parameters=True)


    def _build_device(self):
        if not self.use_ddp and self.len_gpu > 1:
            if torch.cuda.is_available():
                self.device = torch.device("cuda:%d" % self.device_ids[0])
        elif self.use_ddp and self.len_gpu > 1:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            if torch.cuda.is_available():
                self.world_size = torch.cuda.device_count() # 総GPU数
                self.local_rank=int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(self.local_rank)
                torch.distributed.init_process_group(
                    backend="nccl", init_method="env://", rank=self.local_rank, world_size=self.world_size)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def _build_recoder(self):
        self.loss_recorder = self._build_scalar_recoder()
        self.train_recorder_epoch = self._build_dict_recorder()
        self.val_recorder_epoch = self._build_dict_recorder()
        
        self.val_recorder_fold = self._build_dict_recorder()
        self.test_recorder_fold = self._build_dict_recorder()
        self.metric=SegmentationMetricTPFNFP(nclass=1)

    def _reset_recorder(self):
        self.loss_recorder.reset()
        self.train_recorder_epoch.reset()
        self.val_recorder_epoch.reset()
        self.best_epoch=0
        self.best_miou = 0.
        self.iter_num=0
        self.last_saved_best_epoch = 0

    def _build_train_dataloader(self,fold):
        self.cfg_dataset["params"].update(fold_num=fold)
        self.cfg_dataset["params"].update(mode="train")
        self.cfg_dataset["params"].update(istraining=True)
        train_dataset=build_dataset(self.cfg_dataset)
        train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=self.cfg_dataset["batch_size"], shuffle=self.cfg_dataset["shuffle"], num_workers=self.cfg_dataset["num_workers"], pin_memory=True,drop_last=True)
        self.cfg_dataset["params"].update(mode="val")
        self.cfg_dataset["params"].update(fold_num=fold)
        self.cfg_dataset["params"].update(istraining=False)
        val_dataset=build_dataset(self.cfg_dataset)
        val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=self.cfg_dataset["batch_size"], shuffle=self.cfg_dataset["shuffle"], num_workers=self.cfg_dataset["num_workers"], pin_memory=True,drop_last=True)
        self.cfg_dataset["params"].update(fold_num=fold)
        self.cfg_dataset["params"].update(mode="test")
        self.cfg_dataset["params"].update(istraining=False)
        test_dataset=build_dataset(self.cfg_dataset)
        test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=self.cfg_dataset["batch_size"], shuffle=self.cfg_dataset["shuffle"], num_workers=self.cfg_dataset["num_workers"], pin_memory=True)
        return train_dataloader, val_dataloader, test_dataloader

    def _build_test_dataloader(self, fold=0):
        self.cfg_dataset["params"].update(fold_num=fold)
        self.cfg_dataset["params"].update(mode="test")
        self.cfg_dataset["params"].update(istraining=False)
        test_dataset=build_dataset(self.cfg_dataset)
        test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=self.cfg_dataset["batch_size"], shuffle=False, num_workers=self.cfg_dataset["num_workers"], pin_memory=True)
        return test_dataloader


    def _train_one_epoch(self, train_loader,epoch):
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        base_log = "Epoch-Iter: [{:d}/{:d}]  || Loss: {:.4f} || " \
                   "Cost Time: {}"
        
        for idx, batch in enumerate(tqdm(train_loader, desc=f"Train Epoch {epoch + 1}/{self.meta['max_epoch']}")):
            if isinstance(self.scheduler, LR_Scheduler):
                self.scheduler(idx, epoch, self.best_miou)
        
            self.optimizer.zero_grad()

            batch_data, batch_masks = batch
            batch_data = batch_data.contiguous().to(self.device)
            batch_masks = batch_masks.contiguous().to(self.device).float()

            if self.cfg_model["type"]=="MSHNet_NSFPN":
                _,pred = self.model(batch_data)
            elif self.cfg_model["type"]=="LRRNet":
                image,pred = self.model(batch_data)
            elif self.cfg_model["type"]=="UIUNET":
                d0, d1, d2, d3, d4, d5, d6 = self.model(batch_data)
            elif self.cfg_model["type"]=="ISNet":
                model_core = self.model.module if hasattr(self.model, "module") else self.model
                edge_in = model_core.grad.forward(batch_data)  # 梯度输入图像
                # edge supervision should come from label mask, not image gradient.
                edge_gt = model_core.gradmask.forward(batch_masks)
                edge_gt = (edge_gt > 0).float()
                pred, edge_out = self.model(batch_data, edge_in)
            elif self.cfg_model["type"]=="SCTransNet"  or self.cfg_model["type"]=="DNANet":
                pred = self.model(batch_data)
            elif self.cfg_model["type"]=="MSHNet" or self.cfg_model["type"]=="HDNet" or self.cfg_model["type"]=="PConv":
                mask_ml,pred = self.model(batch_data, epoch)
            else:
                pred = self.model(batch_data)


            if self.cfg_model["type"]=="LRRNet":
                loss_softiou = self.loss_fns[0](pred, batch_masks)
                loss_softioul1 = self.loss_fns[1](pred, batch_masks)
                loss_mse = self.loss_fns[2](image, batch_data)
                gamma = torch.Tensor([0.1]).to(self.device)
                all_loss = loss_softiou  + torch.mul(gamma, loss_mse) + loss_softioul1
            elif self.cfg_model["type"]=="MSHNet_NSFPN":
                all_loss = self.loss_fns[0](pred,batch_masks,epoch)
            elif self.cfg_model["type"]=="UIUNET":
                _,all_loss = self.loss_fns[0](d0, d1, d2, d3, d4, d5, d6, batch_masks)
                del d0, d1, d2, d3, d4, d5, d6
            elif self.cfg_model["type"]=="ISNet":
                all_loss = self.loss_fns[0](pred, batch_masks)
                edge_out = torch.nan_to_num(edge_out, nan=0.0, posinf=1.0, neginf=0.0)
                edge_out = torch.clamp(edge_out, 0.0, 1.0)
                edge_gt = torch.clamp(edge_gt, 0.0, 1.0)
                all_loss += self.loss_fns[0](edge_out, edge_gt) + self.loss_fns[1](edge_out, edge_gt)
            elif self.cfg_model["type"]=="SCTransNet" or self.cfg_model["type"]=="DNANet":
                if isinstance(pred, (tuple, list)) and len(pred) > 0:
                    all_loss = sum(self.loss_fns[0](out, batch_masks) for out in pred)
                    all_loss /= len(pred)
            elif self.cfg_model["type"]=="MSHNet" or self.cfg_model["type"]=="HDNet" or self.cfg_model["type"]=="PConv":
                all_loss = self.loss_fns[0](pred,batch_masks,epoch)
                for j in range(len(mask_ml)):
                    if j>0:
                        batch_masks = nn.MaxPool2d(2, 2)(batch_masks)
                    all_loss = all_loss + self.loss_fns[0](mask_ml[j], batch_masks, epoch, epoch)
                all_loss = all_loss / (len(mask_ml)+1)
                # all_loss = loss_edge + all_loss
            else:
                ziped = zip(self.loss_fns, self.loss_weights)
                losses = [w * loss_fn(pred, batch_masks) for loss_fn, w in ziped]
                all_loss = sum(losses)

            if not torch.isfinite(all_loss):
                raise RuntimeError(f"Non-finite loss detected at iter={self.iter_num}: loss={all_loss.item()}")
                
                
            # if self.cfg_model["type"]=="MSHNet_NSFPN":
            #     _,pred = self.model(batch_data)
            # elif self.cfg_model["type"]=="LRRNet":
            #     image,pred = self.model(batch_data)
            #     loss_softiou = self.basic_loss_fn(pred, batch_masks)
            #     loss_softioul1 = self.assistant_loss_fn_1(pred, batch_masks)
            #     loss_mse = self.assistant_loss_fn_2(image, batch_data)
            #     gamma = torch.Tensor([0.1]).to(self.device)
            #     all_loss = loss_softiou  + torch.mul(gamma, loss_mse) + loss_softioul1
            # elif self.cfg_model["type"]=="FGSeeNet":
            #     pred = self.model(batch_data)
            #     all_loss = self.basic_loss_fn(pred,batch_masks)
            # elif self.cfg_model["type"]=="PVT" or self.cfg_model["type"]=="PVT_freq"or self.cfg_model["type"]=="ConvfreqModel":
            #     pred = self.model(batch_data)
            #     all_loss = self.basic_loss_fn(pred,batch_masks) + self.assistant_loss_fn_1(pred, batch_masks)
                
            # else:
            #     raise ValueError("Model type not supported: {}".format(self.cfg_model["type"]))
            
            #If you have other loss functions, you can calculate them here and add them to the total loss
            # all_loss+=self.assist_loss_fn(pred.sigmoid(), batch_masks)

            all_loss.backward()
            self.optimizer.step()

            total_loss += all_loss.item() * batch_data.size(0)
            total_samples += batch_data.size(0)

            self.iter_num += 1
            cost_string = str(datetime.timedelta(seconds=int(time.time() - self.start_time)))
            
            
        avg_loss = total_loss / total_samples
        self.logger.info(base_log.format(epoch + 1, self.meta["max_epoch"],avg_loss,cost_string))

        if self.scheduler is not None and not isinstance(self.scheduler, LR_Scheduler):
            self.scheduler.step()

        self.loss_recorder.update_scalar(avg_loss)
        
        # if self.rank == 0:
        #     logger.info(f"[Train][Epoch {self.epoch}] avg_loss={avg_loss:.6f}")

    def _validation(self,data_loader,mode,epoch,best_epoch=None):

        if mode=="test":
            self._load_checkpoint(epoch=best_epoch)

        self.metric.reset()
        self.model.eval()
        threshold = 0.5
        with torch.no_grad():
            for iteration, data in tqdm(enumerate(data_loader), desc=f"{mode} Epoch {epoch + 1}/{self.meta['max_epoch']}"):
                batch_data, batch_labels = data
                batch_data = batch_data.contiguous().to(self.device)

                if self.cfg_model["type"]=="MSHNet_NSFPN" or self.cfg_model["type"]=="LRRNet":
                    _,pred = self.model(batch_data)
                    outputs = pred.sigmoid()
                elif self.cfg_model["type"]=="UIUNET":
                    d0, _, _, _, _, _, _ = self.model(batch_data)
                    pred = d0[:, 0, :, :]
                    def normPRED(d):
                        ma = torch.max(d)
                        mi = torch.min(d)
                        dn = (d-mi)/(ma-mi)
                        return dn
                    threshold=0.22
                    outputs = normPRED(pred)
                elif self.cfg_model["type"]=="ISNet":
                    edge_in = self.model.grad.forward(batch_data)#梯度输入图像
                    outputs, _ = self.model(batch_data, edge_in)
                    threshold=0.0
                elif self.cfg_model["type"]=="SCTransNet" or self.cfg_model["type"]=="DNANet":
                    pred=self.model(batch_data)
                    outputs=pred[-1].sigmoid()
                elif self.cfg_model["type"]=="MSHNet" or self.cfg_model["type"]=="HDNet" or self.cfg_model["type"]=="PConv":
                    _,pred = self.model(batch_data,epoch)
                    outputs = pred.sigmoid()
                elif self.cfg_model["type"]=="BGM" or self.cfg_model["type"]=="L2SKNet_UNet":
                    outputs = self.model(batch_data)
                else:
                    pred = self.model(batch_data)
                    outputs = pred.sigmoid()

                outputs = outputs.cpu().detach().numpy()
                outputs = (outputs > threshold).astype('int64')
                batch_labels = batch_labels.numpy().astype('int64')
                self.metric.update(batch_labels, outputs)
            
            index_dict=self.metric.get_metric_all()
            if mode=="val":
                if index_dict["miou"]>self.best_miou:
                    if self.last_saved_best_epoch is not None:
                        old_model_path = os.path.join(self.save_path,
                                                        f"{self.meta['model_name']}_fold_{self.current_fold + 1}_epoch_{self.last_saved_best_epoch}_model.pth")
                        if os.path.exists(old_model_path):
                            os.remove(old_model_path)
                            self.logger.info(f"Deleted old best model: {old_model_path}")
                    self.best_miou=index_dict["miou"]
                    self.best_epoch=epoch
                    self._save_checkpoint(self.best_epoch)
                    # 记录当前保存的epoch
                    self.last_saved_best_epoch = epoch

                elif epoch==0:
                    self.best_miou=index_dict["miou"]
                    self.best_epoch=epoch
                    self._save_checkpoint(self.best_epoch)
        
            if mode=="train":
                pass
        return index_dict
    def _save_test_file_names(self, fold_num, test_dataloader):
        """保存测试数据集的文件名到txt文件。
        
        Args:
            fold_num (int): fold编号
            test_dataloader (DataLoader): 测试数据加载器
        """
        # 从dataloader获取dataset
        test_dataset = test_dataloader.dataset
        
        # 获取文件名列表
        file_names = test_dataset.file_names
        
        # 生成保存路径
        save_filename = f"{self.meta['model_name']}_test_file_names_fold_{fold_num + 1}.txt"
        save_path = os.path.join(self.save_path, save_filename)
        
        # 保存到txt文件
        with open(save_path, 'w', encoding='utf-8') as f:
            for file_name in file_names:
                f.write(file_name + '\n')
        
        self.logger.info(f"Saved {len(file_names)} test file names to {save_path}")
    

    def _unwrap_model(self):
        """获取去除 DP/DDP 包装后的原始模型。"""
        return self.model.module if hasattr(self.model, 'module') else self.model

    def _reinitialize_model(self):
        """重新初始化模型参数，用于每个fold的开始。"""
        unwrapped_model = self._unwrap_model()
        for module in unwrapped_model.modules():
            if hasattr(module, 'reset_parameters'):
                module.reset_parameters()
            elif hasattr(module, 'weight') and hasattr(module, 'bias'):
                # 对于没有reset_parameters方法的模块，手动初始化
                if isinstance(module, (nn.Conv2d, nn.Linear)):
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
                elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    nn.init.constant_(module.weight, 1)
                    nn.init.constant_(module.bias, 0)
        self.logger.info(f"Model parameters reinitialized for fold {self.current_fold + 1}")


    def _save_checkpoint(self, epoch):
        """保存检查点，始终以 unwrapped 模型保存，杜绝 module. 前缀。"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self._unwrap_model().state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_miou': self.best_miou,
        }
        # if self.scheduler is not None:
        #     checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        filepath = os.path.join(self.save_path,
                                f"{self.meta['model_name']}_fold_{self.current_fold + 1}_epoch_{epoch}_model.pth")
        torch.save(checkpoint, filepath)

    def _load_checkpoint(self, epoch=None, checkpoint_path=None,
                         load_optimizer=True, load_scheduler=True, strict=True, fold=None):
        """加载检查点，自动处理 module. 前缀兼容问题。

        模型构建流程为先根据设备条件决定单卡/DP/DDP 包装，再加载权重，
        因此加载时统一加载到 unwrapped model，与前缀无关。
        """
        if checkpoint_path is None:
            if epoch is None:
                raise ValueError("Must provide either epoch or checkpoint_path")
            if fold is None:
                fold = self.current_fold + 1
            checkpoint_path = os.path.join(
                self.save_path,
                f"{self.meta['model_name']}_fold_{fold}_epoch_{epoch}_model.pth")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = checkpoint.get('model_state_dict', checkpoint.get('network_state_dict'))

        # 兼容旧格式：存在 module. 前缀则去掉
        if any(k.startswith('module.') for k in state_dict.keys()):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

        self._unwrap_model().load_state_dict(state_dict, strict=strict)

        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # if load_scheduler and self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
        #     self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if 'best_miou' in checkpoint:
            self.best_miou = checkpoint['best_miou']

        return checkpoint
        

    def _calculate_average_result(self,mode):
        if mode=="fold":
            epoch_mean_dict_val=self.val_recorder_epoch.get_dict_mean()
            self.val_recorder_fold.update_dict(epoch_mean_dict_val)
            return epoch_mean_dict_val
        
        elif mode=="final":
            fold_mean_dict_val=self.val_recorder_fold.get_dict_mean()
            self.val_recorder_fold.update_dict(fold_mean_dict_val)
            fold_mean_dict_test=self.test_recorder_fold.get_dict_mean()
            self.test_recorder_fold.update_dict(fold_mean_dict_test)    
            return fold_mean_dict_val,fold_mean_dict_test


    def _record_log(self,mode,epoch,index_dict):
        self.logger.info(f"mode: {mode}, epoch: {epoch:d}/{self.meta['max_epoch']:d},  "
                 f"mIoU: {index_dict['miou']:.4f}, F1: {index_dict['fscore']:.4f}, "
                 f"prec: {index_dict['prec']:.4f}, recall: {index_dict['recall']:.4f}, "
                 f"best_mIoU: {self.best_miou:.4f}")
        
    def _save_results_epoch(self,id,mode):
        if mode=="epoch_train":
            self.train_recorder_epoch.save_dict_to_excel(os.path.join(self.save_path,f"{self.meta['model_name']}_train_recorder_fold_{id}.xlsx"))
        if mode=="epoch_val":
            self.val_recorder_epoch.save_dict_to_excel(os.path.join(self.save_path,f"{self.meta['model_name']}_val_recorder_fold_{id}.xlsx"))
        if mode=="epoch_test":
            self.test_recorder_fold.save_dict_to_excel(os.path.join(self.save_path,f"{self.meta['model_name']}_test_recorder_fold_{id}.xlsx"))
            self.loss_recorder.save_scalar_npy(f"{self.meta['model_name']}_loss_fold_{id}", self.save_path)
        elif mode=="final":
            self.val_recorder_fold.save_dict_to_excel(os.path.join(self.save_path,f"{self.meta['model_name']}_val_final.xlsx"))
            self.test_recorder_fold.save_dict_to_excel(os.path.join(self.save_path,f"{self.meta['model_name']}_test_final.xlsx"))
        elif mode=="fold_test":
            self.test_recorder_fold.save_dict_to_excel(os.path.join(self.save_path,f"{self.meta['model_name']}_fold_test_final.xlsx"))
        elif mode=="only_test":
            self.test_recorder_epoch.save_dict_to_excel(os.path.join(self.save_path,f"{self.meta['model_name']}_only_test_recorder_epoch_{id}.xlsx"))

    def run(self):
        self.recoder = self._build_recoder()
        self.start_time = time.time()
        if self.meta["start_iter"]!=0:
            self._load_checkpoint(self.meta["start_iter"])
        #add tqdm
        pbar = tqdm(range(self.meta["fold_num"]), desc="Cross Validation")
        for i in pbar:
            pbar.set_description(f"Fold {i + 1}/{self.meta['fold_num']}")
            self.current_fold = i  
            # 重新初始化模型参数
            self._reinitialize_model()         
            # 重新构建优化器和学习率调度器，使用重新初始化后的模型参数
            self.cfg_optimizer['params'].update(params=self.model.parameters())
            self.optimizer = build_optimizer(self.cfg_optimizer)
            if self.cfg_lr_scheduler is not None:
                self.cfg_lr_scheduler['params'].update(optimizer=self.optimizer)
                self.scheduler = build_lr_scheduler(self.cfg_lr_scheduler)
            else:
                self.scheduler = None
            #create the recoder for each fold
            self._reset_recorder()
            
            #build the dataloader for each fold
            train_dataloader, val_dataloader, test_dataloader = self._build_train_dataloader(i)
            self._save_test_file_names(fold_num=i, test_dataloader=test_dataloader)
            for e in range(self.meta["max_epoch"]):
                self._train_one_epoch(train_dataloader,e)
                # index_dict=self._validation(train_dataloader,mode="train",epoch=e)
                # self._record_log("train",e,index_dict)
                # self.train_recorder_epoch.update_dict(index_dict)
                #validation
                index_dict=self._validation(val_dataloader,mode="val",epoch=e)
                self.val_recorder_epoch.update_dict(index_dict)
                self._record_log("val",e,index_dict)
                
            #把当前记录的精度保存
            # self._save_results_epoch(i + 1,mode="epoch_train")
            
            val_dict=self._calculate_average_result(mode="fold") #更新了val_recorder_fold，记录当前fold所有epoch的平均结果
            self._record_log("fold_val",e,val_dict)
            self._save_results_epoch(i + 1,mode="epoch_val")

            index_dict=self._validation(test_dataloader,mode="test",epoch=e,best_epoch=self.best_epoch)
            self.test_recorder_fold.update_dict(index_dict) #记录每个fold里最好的结果
            self._record_log("test",e,index_dict)  
            self._save_results_epoch(i,mode="epoch_test")
                
        val_dict,test_dict=self._calculate_average_result(mode="final")
        self._record_log("fold_val",e,val_dict)
        self._record_log("fold_test",e,test_dict)

        self._save_results_epoch(i,mode="final")

    # def test(self):
    #     #build the dataloader for each fold
    #     self.test_recorder_epoch = self._build_dict_recorder()
    #     self.metric=SegmentationMetricTPFNFP(nclass=1)
    #     self._load_checkpoint(epoch=self.meta["best_iter"])
    #     test_dataloader = self._build_test_dataloader()
    #     index_dict=self._validation(test_dataloader,mode="test")
    #     self._record_log("only_test",self.meta["best_iter"],index_dict)
    #     self.test_recorder_epoch.update_dict(index_dict)
    #     self._save_results_epoch(self.meta["best_iter"],mode="only_test")


    def _find_fold_checkpoint(self, fold):
        """按训练保存的文件名自动确定某个 fold 的最优模型权重路径。

        训练时每个 fold 仅保留验证指标最优的一个检查点，其最优 epoch 编号
        已写入文件名。fold 测试模式下不读取配置里的 best_iter，而是直接按
        通配符匹配该 fold 唯一残留的检查点来确定最优 epoch。

        Args:
            fold (int): 0-based fold 序号。

        Returns:
            str: 检查点文件的绝对路径。
        """
        pattern = os.path.join(
            self.save_path,
            f"{self.meta['model_name']}_fold_{fold + 1}_epoch_*_model.pth")
        matches = glob.glob(pattern)
        if not matches:
            raise FileNotFoundError(
                f"No checkpoint found for fold {fold + 1} with pattern: {pattern}")

        # 解析文件名中的 epoch，取 epoch 最大者作为该 fold 的最优权重
        def _epoch_of(path):
            name = os.path.basename(path)
            return int(name.rsplit("_epoch_", 1)[1].split("_model.pth")[0])

        if len(matches) > 1:
            self.logger.warning(
                f"Multiple checkpoints found for fold {fold + 1}: {matches}; "
                f"using the one with the largest epoch.")
        return max(matches, key=_epoch_of)

    def _test_single(self):
        """fold_test=False: 测试单个最优 epoch 的模型。"""
        self.current_fold = 0
        self.best_miou = 0.
        self.test_recorder_epoch = self._build_dict_recorder()
        self.metric = SegmentationMetricTPFNFP(nclass=1)
        self._load_checkpoint(epoch=self.meta["best_iter"], fold=self.current_fold + 1)
        test_dataloader = self._build_test_dataloader(fold=self.current_fold)
        index_dict = self._validation(test_dataloader, mode="pure_test",
                                      epoch=self.meta["best_iter"])
        self._record_log("only_test", self.meta["best_iter"], index_dict)
        self.test_recorder_epoch.update_dict(index_dict)
        self._save_results_epoch(self.meta["best_iter"], mode="only_test")

    def _test_all_folds(self):
        """fold_test=True: 逐 fold 自动确定最优权重并测试，按训练方式写入结果。"""
        self.best_miou = 0.
        self.metric = SegmentationMetricTPFNFP(nclass=1)
        self.test_recorder_fold = self._build_dict_recorder()
        fold_num = self.meta["fold_num"]

        pbar = tqdm(range(fold_num), desc="Fold Test")
        for i in pbar:
            pbar.set_description(f"Fold Test {i + 1}/{fold_num}")
            self.current_fold = i

            # 按训练保存的文件名自动确定该 fold 最优 epoch 的权重并加载
            ckpt_path = self._find_fold_checkpoint(i)
            self._load_checkpoint(checkpoint_path=ckpt_path)
            self.logger.info(f"[Fold {i + 1}] loaded checkpoint: {ckpt_path}")

            # 指定 fold 重建测试集（划分由固定随机种子决定，与训练时一致）
            test_dataloader = self._build_test_dataloader(fold=i)
            index_dict = self._validation(test_dataloader, mode="pure_test", epoch=i)
            self._record_log(f"fold_{i + 1}_test", i, index_dict)
            self.test_recorder_fold.update_dict(index_dict)

        # 追加所有 fold 的均值作为最后一行，写入方式与训练 final 保持一致
        mean_dict = self.test_recorder_fold.get_dict_mean()
        self.test_recorder_fold.update_dict(mean_dict)
        self._record_log("fold_test_mean", fold_num - 1, mean_dict)
        self._save_results_epoch(fold_num, mode="fold_test")

    def test(self):
        if self.meta.get("fold_test", True):
            self._test_all_folds()
        else:
            self._test_single()