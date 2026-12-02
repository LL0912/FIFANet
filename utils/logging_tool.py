import logging
import os
import sys
import time

def basic_logging(name,log_path,distributed_rank=0) -> str:
#    
#    if log_path is not None:
#        log_path = os.path.join(log_path, begin_time)
#    else:
#        log_path = os.path.join('./log', begin_time)
    
    begin_time = time.strftime("%Y-%m-%d %H-%M-%S", time.localtime())
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    # don't log results for the non-master process
    if distributed_rank > 0:
        return logger
    ch = logging.StreamHandler(stream=sys.stdout)
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(name)s %(levelname)s: %(message)s")
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    if log_path:
        if not os.path.exists(log_path):
            os.makedirs(log_path)
        #add time to log name
        if not os.path.exists(os.path.join(log_path, f"{name}_{begin_time}_log.txt")):
            begin_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
            fh = logging.FileHandler(os.path.join(log_path, f"{name}_{begin_time}_log.txt"), mode="w")  # 'a+' for add, 'w' for overwrite
            fh.setLevel(logging.INFO)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
        else:#当log存在时，说明之前已经有过训练，继续在之前的log文件中追加日志
            fh = logging.FileHandler(os.path.join(log_path, f"{name}_{begin_time}_log.txt"), mode="a+")  # 'a+' for add, 'w' for overwrite
            fh.setLevel(logging.INFO)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger
    
