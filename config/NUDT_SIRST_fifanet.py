norm_cfg = dict(type='SyncBN', requires_grad=True)
train_config=dict(
    trainer=dict(
        type="ISTDTrainer_ours",
        params=dict(
            model=dict(
                type="FIFANet",
                params=dict(
                    input_channels=3
                ),
                            ),
            dataset=dict(
                type="IRSTD_public_dataset",
                params=dict(
                    ds_name="NUDT-SIRST",
                    data_path="/mnt/data/leilei/IRSTD/NUDT-SIRST/images",
                    label_path="/mnt/data/leilei/IRSTD/NUDT-SIRST/masks",            
                    split_path=None,
                    base_size=256,
                    random_seed=233,
                    shuffle=False,
                    istraining=True,
                    ),
                batch_size=16,
                num_workers=4,
                shuffle=True,
            ),
            loss_function=dict(
                loss_name=dict(
                    loss_iou=dict(
                        type="SLSIoULoss", 
                        params=dict(warm_epoch=5)),
                    loss_ce=dict(
                        type="BCEWithLogitsLoss", 
                        params=dict()),
                    loss_dice=dict(
                        type="TverskyLoss", 
                        params=dict(alpha=0.4,beta=0.6,gamma=1.33)
                    )
                ),
                loss_weight=[0.5,1,1],
            ),
            optimizer=dict(
                type="Adam",
                params=dict(lr=0.001
                            )
            ),
            # loss_function=dict(
            #     loss_name=dict(
            #         loss_ce=dict(
            #             type="SLSIoULoss", 
            #             params=dict(warm_epoch=5)),
            #         ),
            #     loss_weight=[1],
            # ),
            # optimizer=dict(
            #     type="Adagrad",
            #     params=dict(lr=0.05,
            #                 )
            # ),
            lr_scheduler=dict(
                type="StepLR",
                params=dict(
                    step_size=10,
                    gamma=0.8,
                    
                )),
            # lr_scheduler=None,
            
            meta=dict(
                log_way="scaler" ,
                gpu_ids=[1],##option:["scaler","wandb"],
                use_ddp=False,
                ignore_index=255,
                save_path="/mnt/data/leilei/IRSTD/expresult_ours2/NUDT-SIRST/",
                model_name="FIFANet",
                fold_test=True,
                fold_num=5,
                start_iter=0,
                best_iter=50,
                max_epoch=50,
                clip_grad=5,
                )
        )
)
)

infer_config=dict(
infer=dict(
     type="ISTDInference_ournet",
        params=dict(
            model=dict(
                type="FIFANet",
                params=dict(
                    input_channels=3),
                            ),
            meta=dict(
                image_path_root="/mnt/data/leilei/IRSTD/NUDT-SIRST/images",
                save_path="/mnt/data/leilei/IRSTD/expresult_ours/NUDT-SIRST/FIFANet",
                model_name="FIFANet",
                fold=5,
                optimal_epoch=[49,48,48,42,49],
                gpu_ids=[0],
                mean=[0.485, 0.456, 0.406],      
                std=[0.229, 0.224, 0.225],
                patch_size=(256, 256)
                )
        )
)
)

