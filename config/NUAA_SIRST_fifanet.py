norm_cfg = dict(type='SyncBN', requires_grad=True)
train_config=dict(
    trainer=dict(
        type="ISTDTrainer_ours",
        params=dict(
            model=dict(
                type="FIFANet",
                params=dict(
                    input_channels=3),
                            ),
            dataset=dict(
                type="IRSTD_public_dataset",
                params=dict(
                    ds_name="NUAA-SIRST",
                    data_path="/mnt/data/leilei/IRSTD/NUAA_SIRST/SIRST/images/images/",
                    label_path="/mnt/data/leilei/IRSTD/NUAA_SIRST/SIRST/masks/masks/",            
                    split_path=None,
                    base_size=256,
                    random_seed=233,
                    shuffle=False,
                    istraining=True,
                    ),
                batch_size=32,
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
            # lr_scheduler=dict(
            #     type="StepLR",
            #     params=dict(
            #         step_size=10,
            #         gamma=0.8,
                    
            #     )),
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

            lr_scheduler=None,
            
            meta=dict(
                log_way="scaler" ,
                gpu_ids=[1],##option:["scaler","wandb"],
                use_ddp=False,
                ignore_index=255,
                save_path="/mnt/data/leilei/IRSTD/expresult_ours/NUAA_SIRST/",
                model_name="FIFANet",
                fold_num=5,
                fold_test=True,
                start_iter=0,
                best_iter=50,
                max_epoch=100,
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
                image_path_root="/mnt/data/leilei/IRSTD/NUAA_SIRST/SIRST/images/images/",
                save_path="/mnt/data/leilei/IRSTD/expresult_ours/NUAA_SIRST/FIFANet",
                model_name="FIFANet",
                fold=5,
                optimal_epoch=[64,49,99,50,49],
                gpu_ids=[0],
                mean=[0.485, 0.456, 0.406],      
                std=[0.229, 0.224, 0.2256],
                patch_size=(256, 256)
                )
        )
)
)