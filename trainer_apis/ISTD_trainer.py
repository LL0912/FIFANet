from utils import TRAINER
from .base_trainer import BaseTrainer
from loss import build_loss_function
from optimizer import build_optimizer, build_lr_scheduler
from models import build_model
from datasets import build_dataset
import torch
from utils import SegmentationMetricTPFNFP
import inspect
import os
import time,datetime
from tqdm import tqdm



@TRAINER.register_module(name="ISTDTrainer")
class ISTDTrainer(BaseTrainer):
    def __init__(self, model,dataset, loss_function, optimizer, lr_scheduler, meta):
        # Bug1 修复: 在 super().__init__() 之前提取设备参数，
        # 确保 _build_device() 被调用时 use_ddp / device_ids / len_gpu 已就绪
        self.use_ddp = meta["use_ddp"]
        self.device_ids = [int(i) for i in meta["gpu_ids"]]
        self.len_gpu = len(self.device_ids)

        super(ISTDTrainer,self).__init__(model=model,dataset=dataset, loss_function=loss_function, optimizer=optimizer, lr_scheduler=lr_scheduler, meta=meta)

        
        self.loss_fns = build_loss_function(**self.cfg_loss_function["loss_name"])
        self.loss_weight = self.cfg_loss_function["loss_weight"]
        if len(self.loss_fns) == 0:
            raise ValueError("At least one loss function must be configured.")
        self.basic_loss_fn = self.loss_fns[0]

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
            # self.cfg_lr_scheduler['params'].update(optimizer=self.optimizer)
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

    def _build_test_dataloader(self):

        self.cfg_dataset["params"].update(fold_num=5)
        self.cfg_dataset["params"].update(mode="test")
        test_dataset=build_dataset(self.cfg_dataset)
        test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=self.cfg_dataset["batch_size"], shuffle=self.cfg_dataset["shuffle"], num_workers=self.cfg_dataset["num_workers"], pin_memory=True)
        return test_dataloader

    def _loss_accepts_epoch(self, loss_fn):
        forward_fn = loss_fn.forward if hasattr(loss_fn, "forward") else loss_fn
        signature = inspect.signature(forward_fn)
        positional_params = [
            param for param in signature.parameters.values()
            if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
        ]
        required_params = [
            param for param in positional_params
            if param.default is inspect.Parameter.empty
        ]
        return any(param.name == "epoch" for param in positional_params) or len(required_params) >= 3

    def _is_reconstruction_loss(self, loss_fn):
        return loss_fn.__class__.__name__ in {"MSELoss", "L1Loss", "SmoothL1Loss"}

    def _call_loss_fn(self, loss_fn, pred, target, epoch, image=None, batch_data=None):
        if image is not None and batch_data is not None and self._is_reconstruction_loss(loss_fn):
            return loss_fn(image, batch_data) * 0.1
        if self._loss_accepts_epoch(loss_fn):
            return loss_fn(pred, target, epoch)
        return loss_fn(pred, target)

    def _calculate_losses(self, pred, target, epoch, image=None, batch_data=None):
        all_loss = None
        for loss_fn, w in zip(self.loss_fns, self.loss_weight):
            loss = w * self._call_loss_fn(
                loss_fn=loss_fn,
                pred=pred,
                target=target,
                epoch=epoch,
                image=image,
                batch_data=batch_data,
            )
            all_loss = loss if all_loss is None else all_loss + loss
        return all_loss


    def _train_one_epoch(self, train_loader,epoch):
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        base_log = "Epoch-Iter: [{:d}/{:d}]  || Loss: {:.4f} || " \
                   "Cost Time: {}"
        
        for idx, batch in enumerate(tqdm(train_loader, desc=f"Train Epoch {epoch + 1}/{self.meta['max_epoch']}")):
            
            # self.scheduler(self.optimizer, idx, epoch, self.best_miou)
        
            self.optimizer.zero_grad()

            batch_data, batch_masks = batch
            batch_data = batch_data.contiguous().to(self.device)
            batch_masks = batch_masks.contiguous().to(self.device)
            
            if self.cfg_model["type"]=="MSHNet_NSFPN":
                _,pred = self.model(batch_data)
                all_loss = self._calculate_losses(pred, batch_masks, epoch)
            elif self.cfg_model["type"]=="LRRNet":
                image,pred = self.model(batch_data)
                all_loss = self._calculate_losses(
                    pred=pred,
                    target=batch_masks,
                    epoch=epoch,
                    image=image,
                    batch_data=batch_data,
                )
            elif self.cfg_model["type"]=="FGSeeNet" or self.cfg_model["type"]=="PVT":
                pred = self.model(batch_data)
                all_loss = self._calculate_losses(pred, batch_masks, epoch)
            else:
                raise ValueError("Model type not supported: {}".format(self.cfg_model["type"]))
            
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

        if self.scheduler is not None:
            self.scheduler.step()

        self.loss_recorder.update_scalar(avg_loss)
        
        # if self.rank == 0:
        #     logger.info(f"[Train][Epoch {self.epoch}] avg_loss={avg_loss:.6f}")

    def _validation(self,data_loader,mode,epoch,best_epoch=None):

        if mode=="test":
            self._load_checkpoint(epoch=best_epoch)

        self.metric.reset()
        self.model.eval()

        with torch.no_grad():
            for iteration, data in tqdm(enumerate(data_loader), desc=f"{mode} Epoch {epoch + 1}/{self.meta['max_epoch']}"):
                batch_data, batch_labels = data
                batch_data = batch_data.contiguous().to(self.device)

                if self.cfg_model["type"]=="MSHNet_NSFPN":
                    _,pred = self.model(batch_data)
                elif self.cfg_model["type"]=="LRRNet":
                    _,pred = self.model(batch_data)
                elif self.cfg_model["type"]=="FGSeeNet" or self.cfg_model["type"]=="PVT":
                    pred = self.model(batch_data)
                else:
                    raise ValueError("Model type not supported: {}".format(self.cfg_model["type"]))

                outputs = pred.sigmoid()
                
                outputs = outputs.cpu().detach().numpy()
                outputs = (outputs > 0.5).astype('int64')
                batch_labels = batch_labels.numpy().astype('int64')

                self.metric.update(batch_labels, outputs)
            
            index_dict=self.metric.get_metric_all()
            if mode=="val":
                if index_dict["miou"]>self.best_miou:
                    self.best_miou=index_dict["miou"]
                    self.best_epoch=epoch
                    self._save_checkpoint(self.best_epoch)
        return index_dict
                

    def _unwrap_model(self):
        """获取去除 DP/DDP 包装后的原始模型。"""
        return self.model.module if hasattr(self.model, 'module') else self.model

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
                                f"{self.meta['model_name']}_epoch_{epoch}_model.pth")
        torch.save(checkpoint, filepath)

    def _load_checkpoint(self, epoch=None, checkpoint_path=None,
                         load_optimizer=True, load_scheduler=True, strict=True):
        """加载检查点，自动处理 module. 前缀兼容问题。

        模型构建流程为先根据设备条件决定单卡/DP/DDP 包装，再加载权重，
        因此加载时统一加载到 unwrapped model，与前缀无关。
        """
        if checkpoint_path is None:
            if epoch is None:
                raise ValueError("Must provide either epoch or checkpoint_path")
            checkpoint_path = os.path.join(
                self.save_path,
                f"{self.meta['model_name']}_epoch_{epoch}_model.pth")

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
        if mode=="epoch_val":
            self.val_recorder_epoch.save_dict_to_excel(os.path.join(self.save_path,f"val_recorder_epoch_{id}.xlsx"))
        if mode=="epoch_test":
            self.test_recorder_fold.save_dict_to_excel(os.path.join(self.save_path,f"test_recorder_fold_{id}.xlsx"))
            self.loss_recorder.save_scalar_npy(f"loss_fold_{id}", self.save_path)
        elif mode=="final":
            self.val_recorder_fold.save_dict_to_excel(os.path.join(self.save_path,f"val_final.xlsx"))
            self.test_recorder_fold.save_dict_to_excel(os.path.join(self.save_path,f"test_final.xlsx"))
            
        elif mode=="only_test":
            self.test_recorder_epoch.save_dict_to_excel(os.path.join(self.save_path,f"only_test_recorder_epoch_{id}.xlsx"))


    def run(self):
        self.recoder = self._build_recoder()
        self.start_time = time.time()
        if self.meta["start_iter"]!=0:
            self._load_checkpoint(self.meta["start_iter"])
        #add tqdm
        pbar = tqdm(range(self.meta["fold_num"]), desc="Cross Validation")
        for i in pbar:
            pbar.set_description(f"Fold {i + 1}/{self.meta['fold_num']}")
            #create the recoder for each fold
            self._reset_recorder()
            
            #build the dataloader for each fold
            train_dataloader, val_dataloader, test_dataloader = self._build_train_dataloader(i)
            
            for e in range(self.meta["max_epoch"]):
                self._train_one_epoch(train_dataloader,e)
                #validation
                index_dict=self._validation(val_dataloader,mode="val",epoch=e)
                self.val_recorder_epoch.update_dict(index_dict)
                self._record_log("val",e,index_dict)
                
                self._save_results_epoch(e,mode="epoch_val")

            #把当前记录的精度保存
            val_dict=self._calculate_average_result(mode="fold") #更新了val_recorder_fold，记录当前fold所有epoch的平均结果
            self._record_log("fold_val",e,val_dict)

            index_dict=self._validation(test_dataloader,mode="test",epoch=e,best_epoch=self.best_epoch)
            self.test_recorder_fold.update_dict(index_dict) #记录每个fold里最好的结果
            self._record_log("test",e,index_dict)  
            self._save_results_epoch(i,mode="epoch_test")
                
        val_dict,test_dict=self._calculate_average_result(mode="final")
        self._record_log("fold_val",e,val_dict)
        self._record_log("fold_test",e,test_dict)

        self._save_results_epoch(i,mode="final")

    def test(self):
        #build the dataloader for each fold
        self.test_recorder_epoch = self._build_dict_recorder()
        self._load_checkpoint(epoch=self.meta["best_iter"])
        test_dataloader = self._build_test_dataloader()
        index_dict=self._validation(test_dataloader,mode="test")
        self._record_log("only_test",self.meta["best_iter"],index_dict)
        self._save_results_epoch(self.meta["best_iter"],mode="only_test")
