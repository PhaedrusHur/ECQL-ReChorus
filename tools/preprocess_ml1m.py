# -*- coding: utf-8 -*-
"""Reproduce the ReChorus2.0 MovieLens-1M Top-k preprocessing.

Input : data_raw/ml-1m/ratings.dat  (downloaded from GroupLens)
Output: ReChorus/data/MovieLens_1M/{train,dev,test}.csv

The protocol follows data/MovieLens_1M/MovieLens-1M.ipynb:
  * keep positive interactions (rating >= 4), 5-core filtering
  * 80/10/10 temporal split by day
  * filter dev/test users/items unseen in train
  * 99 negative items per evaluation instance, excluding clicked items
"""
import os
import sys
import zipfile

import numpy as np
import pandas as pd

RAW = "data_raw/ml-1m"
OUT = os.path.join("ReChorus", "data", "MovieLens_1M")
NEG = 99
SEED = 0


def main():
    os.makedirs(OUT, exist_ok=True)
    zip_path = "data_raw/ml-1m.zip"
    if not os.path.exists(os.path.join(RAW, "ratings.dat")):
        if not os.path.exists(zip_path):
            raise FileNotFoundError(zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall("data_raw")

    rows = []
    with open(os.path.join(RAW, "ratings.dat"), encoding="latin-1") as f:
        for line in f:
            uid, iid, rating, ts = line.strip().split("::")
            if float(rating) >= 4:
                rows.append([int(uid), int(ts), int(iid), 1])
    df = pd.DataFrame(rows, columns=["user_id", "time", "item_id", "label"])
    print("positive interactions:", len(df))

    # 5-core filtering (on positive interactions)
    while True:
        uf = df.groupby("user_id").size()
        itf = df.groupby("item_id").size()
        users = set(uf[uf >= 5].index)
        items = set(itf[itf >= 5].index)
        new = df[df.user_id.isin(users) & df.item_id.isin(items)]
        if len(new) == len(df):
            break
        df = new
    print("after 5-core:", len(df), "users", df.user_id.nunique(), "items", df.item_id.nunique())

    df["day"] = (df.time // 86400).astype(int)
    df["day"] = df["day"] - df["day"].min()
    max_day = int(df.day.max())
    split1, split2 = int(max_day * 0.8), int(max_day * 0.9)
    train = df[df.day <= split1].copy()
    val = df[(df.day > split1) & (df.day <= split2)].copy()
    test = df[df.day > split2].copy()
    print("raw split:", len(train), len(val), len(test))

    train_u = set(train.user_id)
    train_i = set(train.item_id)
    val = val[val.user_id.isin(train_u) & val.item_id.isin(train_i)].copy()
    test = test[test.user_id.isin(train_u) & test.item_id.isin(train_i)].copy()
    print("filtered split:", len(train), len(val), len(test))

    # continuous ids over the union, as in the notebook
    all_df = pd.concat([train, val, test])
    user_ids = {u: i + 1 for i, u in enumerate(sorted(all_df.user_id.unique()))}
    item_ids = {it: i + 1 for i, it in enumerate(sorted(all_df.item_id.unique()))}
    for part in (train, val, test):
        part["user_id"] = part.user_id.map(user_ids)
        part["item_id"] = part.item_id.map(item_ids)

    all_df["user_id"] = all_df.user_id.map(user_ids)
    all_df["item_id"] = all_df.item_id.map(item_ids)
    clicked = all_df.groupby("user_id")["item_id"].apply(set).to_dict()
    items = all_df.item_id.unique()

    def negatives(frame, seed):
        rng = np.random.RandomState(seed)
        neg = rng.choice(items, size=(len(frame), NEG))
        for i, uid in enumerate(frame.user_id.values):
            seen = clicked[uid]
            for j in range(NEG):
                while neg[i, j] in seen:
                    neg[i, j] = rng.choice(items)
        return [list(x) for x in neg]

    val["neg_items"] = negatives(val, 1)
    test["neg_items"] = negatives(test, 2)

    train[["user_id", "item_id", "time"]].to_csv(
        os.path.join(OUT, "train.csv"), sep="\t", index=False)
    val[["user_id", "item_id", "time", "neg_items"]].to_csv(
        os.path.join(OUT, "dev.csv"), sep="\t", index=False)
    test[["user_id", "item_id", "time", "neg_items"]].to_csv(
        os.path.join(OUT, "test.csv"), sep="\t", index=False)

    print("saved to", OUT)
    print("users", len(user_ids), "items", len(item_ids))
    print("instances train/dev/test:", len(train), len(val), len(test))


if __name__ == "__main__":
    main()
