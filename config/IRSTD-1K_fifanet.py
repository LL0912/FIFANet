norm_cfg = dict(type='SyncBN', requires_grad=True)
train_config=dict(
    trainer=dict(
        type="ISTDTrainer_ours",
        params=dict(
            model=dict(
                type="FIFANet",
                params=dict(
                    input_channels=3,
                    atten_type="channel"),
                            ),
            dataset=dict(
                type="IRSTD_public_dataset",
                params=dict(
                    ds_name="IRSTD-1K",
                    data_path="/mnt/data/leilei/IRSTD/IRSTD-1k/IRSTD1k_Img",
                    label_path="/mnt/data/leilei/IRSTD/IRSTD-1k/IRSTD1k_Label",            
                    split_path=dict(train_val="/mnt/data/leilei/IRSTD/IRSTD-1k/trainval.txt",
                                    test="/mnt/data/leilei/IRSTD/IRSTD-1k/test.txt"),
                    base_size=512,
                    random_seed=233,
                    shuffle=False,
                    istraining=True,
                    ),
                batch_size=8,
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
                        params=dict(alpha=0.4,beta=0.6,gamma=1.33)),
                ),
                loss_weight=[0.5,1,1],
            ),
            # optimizer=dict(
            #     type="Adam",
            #     params=dict(lr=0.001
            #                 )
            # ),

            optimizer=dict(
                type="Adagrad",
                params=dict(lr=0.05,
                            )
            ),
           
            # lr_scheduler=dict(
            #     type="StepLR",
            #     params=dict(
            #         step_size=10,
            #         gamma=0.8,
                    
            #     )),

           
                        
            lr_scheduler=None,
            
            
            meta=dict(
                log_way="scaler" ,
                gpu_ids=[1],##option:["scaler","wandb"],
                use_ddp=False,
                ignore_index=255,
                save_path="/mnt/data/leilei/IRSTD/expresult_ours2/IRSTD1K/ablation",
                model_name="fifanet_complexconv_cascade",
                test_fold=True,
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
            image_path_root="/mnt/data/leilei/IRSTD/IRSTD-1k/IRSTD1k_Img",
            save_path="/mnt/data/leilei/IRSTD/expresult_ours2/IRSTD1K/fifanet_complexconv_decompose_cascade",
            model_name="fifanet_complexconv_decompose_cascade",
            fold=5,
            optimal_epoch=[46,41,36,32,33],
            gpu_ids=[2],
            mean=[0.28450727, 0.28450724, 0.28450724], 
            std=[0.22880708, 0.22880709, 0.22880709],      
            patch_size=(512,512)
            )
)
)
)