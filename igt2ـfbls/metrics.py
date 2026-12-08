"""Accuracy, macro-F1, and multiclass Matthews correlation."""

import numpy as np


def confusion(y_true, y_pred, n_classes):
    matrix = np.zeros((n_classes, n_classes), dtype=float)
    for truth, pred in zip(y_true, y_pred):
        matrix[int(truth), int(pred)] += 1.0
    return matrix


def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def macro_f1(y_true, y_pred, n_classes):
    matrix = confusion(y_true, y_pred, n_classes)
    scores = []
    for label in range(n_classes):
        tp = matrix[label, label]
        fp = matrix[:, label].sum() - tp
        fn = matrix[label, :].sum() - tp
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        scores.append(2.0 * precision * recall / (precision + recall + 1e-12))
    return float(np.mean(scores))


def matthews_corrcoef(y_true, y_pred, n_classes):
    matrix = confusion(y_true, y_pred, n_classes)
    true_count = matrix.sum(axis=1)
    pred_count = matrix.sum(axis=0)
    correct = np.trace(matrix)
    total = matrix.sum()
    numer = correct * total - float(np.dot(pred_count, true_count))
    denom = np.sqrt(
        (total ** 2 - np.sum(pred_count ** 2))
        * (total ** 2 - np.sum(true_count ** 2))
    )
    if denom < 1e-12:
        return 0.0
    return float(numer / denom)


def classification_report(y_true, y_pred, n_classes):
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, n_classes),
        "mcc": matthews_corrcoef(y_true, y_pred, n_classes),
    }
