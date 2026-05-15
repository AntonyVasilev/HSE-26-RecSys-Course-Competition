"""
Вспомогательный пакет с функциями, реализующими расчет метрик

"""
import numpy as np

def _hit_rate(recommended_list, actual_list):
    actual_list = np.array(actual_list)
    recommended_list = np.array(recommended_list)
    flags = np.isin(actual_list, recommended_list)
    return (flags.sum() > 0) * 1


def hit_rate_at_k(recommended_list, actual_list, k=5):
    if recommended_list is np.nan:
        return 0.0
    return _hit_rate(recommended_list[:k], actual_list)


def _recall(recommended_list, actual_list):
    actual_list = np.array(actual_list)
    recommended_list = np.array(recommended_list)
    flags = np.isin(actual_list, recommended_list)
    return flags.sum() / len(actual_list)


def recall_at_k(recommended_list, actual_list, k=5):
    if recommended_list is np.nan:
        return 0.0
    return _recall(recommended_list[:k], actual_list)


def dcg_score(actual_list, recommended_list, k=10):
    """DCG@K"""
    actual_set = set(actual_list)
    score = 0.0
    for i, item in enumerate(recommended_list[:k]):
        if item in actual_set:
            score += 1.0 / np.log2(i + 2)
    return score

def ndcg_score(actual_list, recommended_list, k=10):
    """NDCG@K"""
    ideal_score = dcg_score(actual_list, actual_list, k)
    if ideal_score == 0:
        return 0.0
    return dcg_score(actual_list, recommended_list, k) / ideal_score
