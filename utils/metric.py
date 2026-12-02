import numpy as np
from sklearn.metrics import confusion_matrix as sklearn_cm
import threading
import torch
import torch.nn.functional as F


def confusion_matrix_to_accuraccies(confusion_matrix):
    cn_acc_dict = {}
    if not (np.any(confusion_matrix)):
        cn_acc_dict["acc"] = 0
        cn_acc_dict["kappa"] = 0
        cn_acc_dict["precision"] = np.zeros((confusion_matrix.shape[0], 1))
        cn_acc_dict["recall"] = np.zeros((confusion_matrix.shape[0], 1))
        cn_acc_dict["f1"] = np.zeros((confusion_matrix.shape[0], 1))
        cn_acc_dict["iou"] = np.zeros((confusion_matrix.shape[0], 1))
        cn_acc_dict["miou"] = 0
        cn_acc_dict["mf1"] = 0
        cn_acc_dict["cm"] = confusion_matrix

    else:
        confusion_matrix = confusion_matrix.astype(float)
        # sum(0) <- predicted sum(1) ground truth

        total = np.sum(confusion_matrix)
        n_classes, _ = confusion_matrix.shape
        overall_accuracy = np.sum(np.diag(confusion_matrix)) / (total + 1e-12)

        # calculate Cohen Kappa (https://en.wikipedia.org/wiki/Cohen%27s_kappa)
        N = total
        p0 = np.sum(np.diag(confusion_matrix)) / N
        pc = np.sum(np.sum(confusion_matrix, axis=0) * np.sum(confusion_matrix, axis=1)) / N ** 2
        kappa = (p0 - pc) / (1 - pc + 1e-12)

        recall = np.diag(confusion_matrix) / (np.sum(confusion_matrix, axis=1) + 1e-12)
        precision = np.diag(confusion_matrix) / (np.sum(confusion_matrix, axis=0) + 1e-12)
        f1 = (2 * precision * recall) / ((precision + recall) + 1e-12)

        # iou
        true_positive = np.diag(confusion_matrix)
        false_positive = np.sum(confusion_matrix, 0) - true_positive
        false_negative = np.sum(confusion_matrix, 1) - true_positive
        iou = true_positive / (true_positive + false_positive + false_negative + 1e-12)
        miou = np.nanmean(iou)
        mf1=np.nanmean(f1)
        
        cn_acc_dict["acc"] = overall_accuracy
        cn_acc_dict["kappa"] = kappa
        cn_acc_dict["precision"] = precision
        cn_acc_dict["recall"] = recall
        cn_acc_dict["f1"] = f1
        cn_acc_dict["iou"] = iou
        cn_acc_dict["mf1"] = mf1
        cn_acc_dict["miou"] = miou
        cn_acc_dict["cm"] = confusion_matrix
    return cn_acc_dict


def build_confusion_matrix(targets, predictions, num_class,ignore_index):
    # labels = np.unique(targets)
    # labels = labels.tolist()
    # nclasses = len(labels)
    labels = np.arange(0, num_class)
    unique_label = np.unique(targets)
    if len(unique_label) == 1 and unique_label[0] == ignore_index:
        cm = np.zeros((num_class, num_class))
    else:
        cm = sklearn_cm(targets, predictions, labels=labels)
    #    precision = precision_score(targets, predictions, labels=labels, average='macro')
    #    recall = recall_score(targets, predictions, labels=labels, average='macro')
    #    f1 = f1_score(targets, predictions, labels=labels, average='macro')
    #    kappa = cohen_kappa_score(targets, predictions, labels=labels)
    # print('precision, recall, f1, kappa: ', precision, recall, f1, kappa)

    return cm




def get_miou_prec_recall_fscore(total_tp, total_fp, total_fn, total_tn):
    miou = 1.0 * total_tp / (np.spacing(1) + total_tp + total_fp + total_fn)
    prec = 1.0 * total_tp / (np.spacing(1) + total_tp + total_fp)
    recall = 1.0 * total_tp / (np.spacing(1) + total_tp + total_fn)
    fscore = 2.0 * prec * recall / (np.spacing(1) + prec + recall)
    far = 1.0 * total_fp / (np.spacing(1) + total_fp + total_tn)  # false alarm rate: FP / (FP + TN)

    return miou, prec, recall, fscore, far

class SegmentationMetricTPFNFP(object):
    """Computes pixAcc and mIoU metric scroes
    """

    def __init__(self, nclass):
        self.nclass = nclass
        self.lock = threading.Lock()
        self.reset()

    def update(self, labels, preds):
        def evaluate_worker(self, label, pred):
            tp, fp, fn, tn = batch_tp_fp_fn(pred, label, self.nclass)
            with self.lock:
                self.total_tp += tp
                self.total_fp += fp
                self.total_fn += fn
                self.total_tn += tn
            return

        if isinstance(preds, torch.Tensor):
            preds = (preds.detach().numpy() > 0).astype('int64')  # P
            labels = labels.numpy().astype('int64')  # T
            evaluate_worker(self, labels, preds)
        elif isinstance(preds, (list, tuple)):
            threads = [threading.Thread(target=evaluate_worker,
                                        args=(self, label, pred),
                                        )
                       for (label, pred) in zip(labels, preds)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        #elif preds.dtype == numpy.uint8:
        elif isinstance(preds, np.ndarray):
            preds = ((preds / np.max(preds)) > 0.5).astype('int64')  # P
            labels = (labels / np.max(labels)).astype('int64')  # T
            evaluate_worker(self, labels, preds)
        else:
            raise NotImplemented

    def get_all(self):
        return self.total_tp, self.total_fp, self.total_fn, self.total_tn

    def get(self):
        return get_miou_prec_recall_fscore(self.total_tp, self.total_fp, self.total_fn, self.total_tn)


    def get_metric_all(self):
        miou, prec, recall, fscore, far = get_miou_prec_recall_fscore(self.total_tp, self.total_fp, self.total_fn, self.total_tn)
        metric_dict={"miou":miou,"prec":prec,"recall":recall,"fscore":fscore,"far":far}
        return metric_dict
    
    
    def reset(self):
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0
        self.total_tn = 0
        return

def batch_tp_fp_fn(predict, target, nclass):
    """Batch Intersection of Union
    Args:
        predict: input 4D tensor
        target: label 3D tensor
        nclass: number of categories (int)
    """

    # mini = 1
    # maxi = nclass
    # nbins = nclass

    # # predict = (output.detach().numpy() > 0).astype('int64')  # P
    # # target = target.numpy().astype('int64')  # T
    # intersection = predict * (predict == target)  # TP

    # # areas of intersection and union
    # area_inter, _ = np.histogram(intersection, bins=nbins, range=(mini, maxi))
    # area_pred, _ = np.histogram(predict, bins=nbins, range=(mini, maxi))
    # area_lab, _ = np.histogram(target, bins=nbins, range=(mini, maxi))

    # # areas of TN FP FN
    # area_tp = area_inter[0]
    # area_fp = area_pred[0] - area_inter[0]
    # area_fn = area_lab[0] - area_inter[0]

    # # area_union = area_pred + area_lab - area_inter
    # # assert area_tp <= (area_tp + area_fn + area_fp)
    # return area_tp, area_fp, area_fn

    predict = predict.astype(np.int64)
    target = target.astype(np.int64)

    tp = np.sum((predict == 1) & (target == 1))
    fp = np.sum((predict == 1) & (target == 0))
    fn = np.sum((predict == 0) & (target == 1))
    tn = np.sum((predict == 0) & (target == 0))
    return tp, fp, fn, tn

