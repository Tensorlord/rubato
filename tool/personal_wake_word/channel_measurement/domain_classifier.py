"""Domain classifier AUC: can a linear model tell two renditions of the same clips apart?

The features are per-hop embeddings, each labelled by the rendition it came from. The AUC is
measured on held-out data only, with cross-validation folds that keep every hop of a clip (both
renditions of it) in the same fold: a model that saw a clip's hops of one rendition must not be
scored on the same clip's hops of the other, or it would be recognising clips, not the channel.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.stats import rankdata

from .playlist import MeasurementRefusal, require

# Five folds: every fold trains on 80 % of the clips and the AUC pools the held-out scores of all of them.
DOMAIN_FOLDS = 5
# Weight of the identity in the shrunk within-class covariance of the linear discriminant. Hops are
# strongly correlated, and the clip count is small against the embedding size, so the raw
# covariance is poorly conditioned; this much shrinkage keeps the solve stable without hiding a
# real difference between the renditions.
DOMAIN_SHRINKAGE = 0.1

DOMAIN_NEEDS_CLIPS = "domain_needs_clips"


def grouped_folds(groups, folds=DOMAIN_FOLDS):
    """Split sample indices into folds so that no group is in two folds.

    ``groups`` gives each sample's clip id. Clips are ordered by the hash of their id (the order is
    reproducible and independent of the sample order) and dealt to the folds in turn. At most one
    fold per clip is used, and at least two clips are needed.
    """
    unique = sorted(set(groups))
    require(len(unique) >= 2, DOMAIN_NEEDS_CLIPS, "the domain classifier needs at least two clips")
    count = min(folds, len(unique))
    order = sorted(unique, key=lambda name: hashlib.sha256(str(name).encode("utf-8")).hexdigest())
    fold_of = {name: index % count for index, name in enumerate(order)}
    assigned = np.array([fold_of[name] for name in groups])
    return [np.flatnonzero(assigned == index) for index in range(count)]


def auc_of_scores(scores, labels):
    """Area under the ROC curve; tied scores count half (mid-ranks). 0.5 when every score is equal."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = labels.size - positives
    require(positives > 0 and negatives > 0, DOMAIN_NEEDS_CLIPS, "both renditions need at least one hop")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _discriminant(features, labels):
    """Weights of the shrunk linear discriminant; zero when the class means coincide."""
    first, second = features[labels], features[~labels]
    direction = first.mean(axis=0) - second.mean(axis=0)
    centred = np.concatenate([first - first.mean(axis=0), second - second.mean(axis=0)])
    covariance = centred.T @ centred / max(1, len(centred) - 2)
    scale = np.trace(covariance) / covariance.shape[0]
    shrunk = (1 - DOMAIN_SHRINKAGE) * covariance + DOMAIN_SHRINKAGE * scale * np.eye(covariance.shape[0])
    if scale == 0.0:
        return direction
    return np.linalg.solve(shrunk, direction)


def domain_auc(features, labels, groups, folds=DOMAIN_FOLDS):
    """Held-out AUC of telling label True from label False, folds grouped by clip.

    ``features`` is (samples, dimensions); ``labels`` marks the second rendition; ``groups`` the clip
    of each sample. A fold's model is fitted on the other folds and scores only its own samples.
    """
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    require(features.ndim == 2 and len(features) == len(labels) == len(groups), "domain_input_invalid")
    scores = np.zeros(len(features))
    everything = np.arange(len(features))
    for held_out in grouped_folds(groups, folds):
        train = np.setdiff1d(everything, held_out)
        if len(train) == 0 or labels[train].all() or not labels[train].any():
            raise MeasurementRefusal(DOMAIN_NEEDS_CLIPS, "a training fold lacks one rendition")
        weights = _discriminant(features[train], labels[train])
        scores[held_out] = features[held_out] @ weights
    return auc_of_scores(scores, labels)
