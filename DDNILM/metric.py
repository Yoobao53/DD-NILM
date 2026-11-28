# -*- coding: utf-8 -*-

import numpy as np

def get_tp(target, prediction, threshold):

    assert (target.shape == prediction.shape)

    target_binary = (target >= threshold).astype(float)
    prediction_binary = (prediction >= threshold).astype(float)

    tp_array = np.logical_and(target_binary, prediction_binary)
    tp = np.sum(tp_array)

    return tp


def get_fp(target, prediction, threshold):

    assert (target.shape == prediction.shape)

    target_binary = (target < threshold).astype(float) 
    prediction_binary = (prediction >= threshold).astype(float)

    fp_array = np.logical_and(target_binary, prediction_binary)
    fp = np.sum(fp_array)

    return fp

def get_fn(target, prediction, threshold):

    assert (target.shape == prediction.shape)

    target_binary = (target >= threshold).astype(float)
    prediction_binary = (prediction < threshold).astype(float)

    fn_array = np.logical_and(target_binary, prediction_binary)
    fn = np.sum(fn_array)

    return fn

def get_Recall(target, prediction, threshold):

    tp = get_tp(target, prediction, threshold)
    fn = get_fn(target, prediction, threshold)
    if tp + fn <= 0.0:
        recall = tp / (tp + fn + 1e-9)
    else:
        recall = tp / (tp + fn)
    return recall

def get_Precision(target, prediction, threshold):

    tp = get_tp(target, prediction, threshold)
    fp = get_fp(target, prediction, threshold)
    if tp + fp <= 0.0:
        precision = tp / (tp + fp + 1e-9)
    else:
        precision = tp / (tp + fp)
    return precision

def get_f1(target, prediction, threshold):

    recall = get_Recall(target, prediction, threshold)
    precision = get_Precision(target, prediction, threshold)
    if precision == 0.0 or recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return f1


def get_abs_error(target, prediction):

    assert (target.shape == prediction.shape)

    return np.mean(np.abs(target - prediction))


def get_rmse_error(target, prediction):

    assert (target.shape == prediction.shape)

    return np.sqrt(np.mean(np.square(target - prediction)))


