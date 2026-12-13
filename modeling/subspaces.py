"""Tuning and read-out subspaces of the residuals, and the per-array local excess.

Per array (active electrodes, p >= 20):
  R      full-model residuals (cross-fitted; feature_extraction.residuals);
  M      tuning matrix (p x 2): least-squares coefficients of each electrode on [1, label, log d], fitted on the training
         folds; R minus its projection on span(M) gives the nullM residuals of the test fold;
  W      ridge read-out weights (p x 2) of the training folds (decoding.ridge penalty); nullW residuals likewise;
  var_share_M  share of residual variance in span(M) of the full-data tuning matrix.
Local excess: mean correlation of pairs 0.4 mm apart minus that of pairs >= 2.4 mm apart (ex_V1, ex_nullM, ex_nullW);
  an array needs >= 5 pairs of each.
"""
import numpy as np

from decoding.ridge import LAM
from feature_extraction.residuals import corr_mat
from modeling.pair_model import CLASSES, dist_classes, pair_model_contrasts, tuning_similarity

MIN_ELECTRODES = 20
MIN_PAIRS = 5


def tuning_design(S):
    return np.column_stack([np.ones(len(S["label"])), S["label"], S["log_distance"]])


def subspace_residuals(Xa, Z1, ZM, Lo, folds):
    """Full-model residuals R and the residuals with the tuning (Rm) and read-out (Rw) subspaces removed."""
    n, p = Xa.shape
    R = np.empty_like(Xa); Rm = np.empty_like(Xa); Rw = np.empty_like(Xa)
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        beta = np.linalg.lstsq(Z1[tr], Xa[tr], rcond=None)[0]
        R[te] = Xa[te] - Z1[te] @ beta
        M = np.linalg.lstsq(ZM[tr], Xa[tr], rcond=None)[0][1:3].T
        Rm[te] = R[te] - R[te] @ (M @ np.linalg.pinv(M))
        mu = Xa[tr].mean(0); Xc = Xa[tr] - mu; G = Xc.T @ Xc
        Wt = np.linalg.solve(G + LAM * np.trace(G) / p * np.eye(p), Xc.T @ (Lo[tr] - Lo[tr].mean(0)))
        Rw[te] = R[te] - R[te] @ (Wt @ np.linalg.pinv(Wt))
    return R, Rm, Rw


def array_subspace_row(Xa, xy, S, Z1):
    """Local excess, subspace controls and pair-model contrasts of one array; None if the array does not qualify.

    Xa: trial features of the active electrodes; xy: their grid positions; S: session (preprocessing.braingate_sessions);
    Z1: full-model design (feature_extraction.residuals.full_design).
    """
    p = Xa.shape[1]
    if p < MIN_ELECTRODES:
        return None
    ZM = tuning_design(S)
    R, Rm, Rw = subspace_residuals(Xa, Z1, ZM, S["label"], S["folds"])
    M_full = np.linalg.lstsq(ZM, Xa, rcond=None)[0][1:3].T
    iu, dd, cls = dist_classes(xy)
    near = cls == 0; farm = cls == len(CLASSES)
    if near.sum() < MIN_PAIRS or farm.sum() < MIN_PAIRS:
        return None
    cv, cmv, cwv = corr_mat(R)[iu], corr_mat(Rm)[iu], corr_mat(Rw)[iu]
    Rp = R @ (M_full @ np.linalg.pinv(M_full))
    row = dict(n_el=p, n_near=int(near.sum()), n_far=int(farm.sum()),
               ex_V1=cv[near].mean() - cv[farm].mean(), ex_nullM=cmv[near].mean() - cmv[farm].mean(),
               ex_nullW=cwv[near].mean() - cwv[farm].mean(),
               var_share_M=float((Rp ** 2).sum() / (R ** 2).sum()))
    row.update(pair_model_contrasts(cv, cls, tuning_similarity(M_full, iu), p, iu))
    return row
