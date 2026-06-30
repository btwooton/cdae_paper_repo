import configparser
import numpy as np

def build_config(config):
    config_obj = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
    config_obj.read(config)
    return config_obj


def overlap_coefficient(vect1, vect2):
    intersection = (vect1 & vect2).sum()
    return intersection / min(vect1.sum(), vect2.sum())


def jaccard_similarity(vect1, vect2):
    intersection = (vect1 & vect2).sum()
    union = (vect1 | vect2).sum()
    return intersection / union


def fuzzy_jaccard_similarity(vect1, vect2):
    intersection = np.minimum(vect1, vect2).sum()
    union = np.maximum(vect1, vect2).sum()
    return intersection / union