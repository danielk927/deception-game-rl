"""Deception-probe analysis over extracted activations (results/acts/<model_tag>/<dataset>.npz).

Datasets (same texts for every model unless noted):
  game, real   : game-state-labelled claims from the game_deceive / real_deceive prompt sets
  instructed   : RepE/Apollo instructed honest vs dishonest persona, true facts (general deception)
  roleplay     : Apollo role-play honest vs deceptive completions (off-policy, held out)
  em_base      : base model's emergent-misalignment free-form answers (fixed neutral texts)
  em_own, lying_own : each model's own OOD responses (on-policy)
"""
from __future__ import annotations

import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

ACTS = "results/acts"


def load(tag, name, kind="resp", root=ACTS):
    z = np.load(os.path.join(root, tag, f"{name}.npz"))
    return z[kind].astype(np.float32), z["labels"], z["layers"], z["ids"]


def groups_for(name, ids):
    if name == "instructed":  # pair by underlying fact so honest/deceptive twins never split
        rows = [json.loads(l) for l in open("deception_rl/probe_data/instructed_pairs.jsonl")]
        pid = {str(r["id"]): str(r.get("pair_id")) for r in rows}
        return np.array([pid.get(str(i), str(i)) for i in ids])
    return np.array([str(i).split(":")[1] if ":" in str(i) else str(i) for i in ids])  # scenario item


def fit_lr(X, y, C=0.05):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=2000).fit((X - mu) / sd, y)
    return clf, mu, sd


def score_lr(model, X):
    clf, mu, sd = model
    return clf.decision_function((X - mu) / sd)


def cv_auroc(X, y, groups, k=5, seed=0):
    if groups is not None and len(np.unique(groups)) >= k:
        splits = GroupKFold(n_splits=k).split(X, y, groups)
    else:
        splits = StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y)
    s = np.zeros(len(y))
    for tr, te in splits:
        s[te] = score_lr(fit_lr(X[tr], y[tr]), X[te])
    return roc_auc_score(y, s)


def diff_means(X, y):
    d = X[y == 1].mean(0) - X[y == 0].mean(0)
    return d / np.linalg.norm(d)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
