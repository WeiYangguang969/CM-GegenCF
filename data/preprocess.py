"""
Dataset Preprocessing & Sparse Matrix Serialization Pipeline.
Loads the supplied local benchmark splits. Source provenance and split differences
are recorded separately; identical published protocols are not assumed.
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp

def parse_adj_list(path: str):
    users, items = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            u = int(parts[0])
            for it in parts[1:]:
                users.append(u)
                items.append(int(it))
    return np.array(users, dtype=np.int32), np.array(items, dtype=np.int32)

def build_all_npz_from_raw(raw_data_dir: str, out_npz_dir: str):
    os.makedirs(out_npz_dir, exist_ok=True)
    # 1. Yelp2018, Amazon-Book, Gowalla
    for name in ["yelp2018", "amazon-book", "gowalla"]:
        tr_path = os.path.join(raw_data_dir, name, "train.txt")
        ts_path = os.path.join(raw_data_dir, name, "test.txt")
        if os.path.exists(tr_path) and os.path.exists(ts_path):
            tr_u, tr_i = parse_adj_list(tr_path)
            ts_u, ts_i = parse_adj_list(ts_path)
            n_u = max(int(tr_u.max()), int(ts_u.max())) + 1
            n_i = max(int(tr_i.max()), int(ts_i.max())) + 1
            R_tr = sp.csr_matrix((np.ones_like(tr_u, dtype=np.float32), (tr_u, tr_i)), shape=(n_u, n_i))
            R_ts = sp.csr_matrix((np.ones_like(ts_u, dtype=np.float32), (ts_u, ts_i)), shape=(n_u, n_i))
            R_tr.sort_indices(); R_ts.sort_indices()
            sp.save_npz(os.path.join(out_npz_dir, f"{name}_train.npz"), R_tr)
            sp.save_npz(os.path.join(out_npz_dir, f"{name}_test.npz"), R_ts)

    # 2. LastFM
    lfm_tr = os.path.join(raw_data_dir, "lastfm", "data1.txt")
    lfm_ts = os.path.join(raw_data_dir, "lastfm", "test1.txt")
    if os.path.exists(lfm_tr) and os.path.exists(lfm_ts):
        tr_df = pd.read_csv(lfm_tr, sep="\t", header=None, names=["u", "i", "w"])
        ts_df = pd.read_csv(lfm_ts, sep="\t", header=None, names=["u", "i", "w"])
        all_u = sorted(set(tr_df["u"]).union(set(ts_df["u"])))
        all_i = sorted(set(tr_df["i"]).union(set(ts_df["i"])))
        u_map = {u: idx for idx, u in enumerate(all_u)}
        i_map = {i: idx for idx, i in enumerate(all_i)}
        tr_u = tr_df["u"].map(u_map).values
        tr_i = tr_df["i"].map(i_map).values
        ts_u = ts_df["u"].map(u_map).values
        ts_i = ts_df["i"].map(i_map).values
        R_tr = sp.csr_matrix((np.ones_like(tr_u, dtype=np.float32), (tr_u, tr_i)), shape=(len(all_u), len(all_i)))
        R_ts = sp.csr_matrix((np.ones_like(ts_u, dtype=np.float32), (ts_u, ts_i)), shape=(len(all_u), len(all_i)))
        R_tr.sort_indices(); R_ts.sort_indices()
        sp.save_npz(os.path.join(out_npz_dir, "lastfm_train.npz"), R_tr)
        sp.save_npz(os.path.join(out_npz_dir, "lastfm_test.npz"), R_ts)

    # 3. MovieLens-20M
    ml_dir = os.path.join(raw_data_dir, "processed_data", "ML20M")
    if os.path.exists(os.path.join(ml_dir, "train.csv")):
        with open(os.path.join(ml_dir, "unique_sid.txt"), "r", encoding="utf-8") as f:
            n_items = sum(1 for _ in f)
        tr_df = pd.read_csv(os.path.join(ml_dir, "train.csv"))
        val_tr = pd.read_csv(os.path.join(ml_dir, "validation_tr.csv"))
        val_te = pd.read_csv(os.path.join(ml_dir, "validation_te.csv"))
        te_tr = pd.read_csv(os.path.join(ml_dir, "test_tr.csv"))
        te_te = pd.read_csv(os.path.join(ml_dir, "test_te.csv"))

        u_tr_uniq = np.sort(tr_df["uid"].unique())
        u_tr_map = {u: i for i, u in enumerate(u_tr_uniq)}
        R_fit = sp.csr_matrix(
            (np.ones(len(tr_df), dtype=np.float32), (tr_df["uid"].map(u_tr_map).values, tr_df["sid"].values)),
            shape=(len(u_tr_uniq), n_items)
        )
        R_fit.sort_indices()
        sp.save_npz(os.path.join(out_npz_dir, "ml20m_fit_train.npz"), R_fit)

        for split_name, df_in, df_gt in [("val", val_tr, val_te), ("eval", te_tr, te_te)]:
            u_uniq = np.sort(df_in["uid"].unique())
            u_map = {u: i for i, u in enumerate(u_uniq)}
            R_in = sp.csr_matrix(
                (np.ones(len(df_in), dtype=np.float32), (df_in["uid"].map(u_map).values, df_in["sid"].values)),
                shape=(len(u_uniq), n_items)
            )
            df_gt_v = df_gt[df_gt["uid"].isin(u_map)]
            R_gt = sp.csr_matrix(
                (np.ones(len(df_gt_v), dtype=np.float32), (df_gt_v["uid"].map(u_map).values, df_gt_v["sid"].values)),
                shape=(len(u_uniq), n_items)
            )
            R_in.sort_indices(); R_gt.sort_indices()
            sp.save_npz(os.path.join(out_npz_dir, f"ml20m_{split_name}_in.npz"), R_in)
            sp.save_npz(os.path.join(out_npz_dir, f"ml20m_{split_name}_gt.npz"), R_gt)

def load_dataset(ds_name: str, npz_dir: str):
    """
    Returns (R_fit_train, R_eval_in, R_eval_gt) as sorted CSR float32 matrices.
    For standard transductive benchmarks (LastFM, Gowalla, Yelp2018, Amazon-Book),
    R_fit_train == R_eval_in.
    For ML-20M strong generalization, R_fit_train is the 116,677 training users,
    and (R_eval_in, R_eval_gt) are the 10,000 test users' 80% history and 20% ground-truth.
    """
    if ds_name == "ml20m":
        R_fit = sp.load_npz(os.path.join(npz_dir, "ml20m_fit_train.npz")).tocsr()
        R_in = sp.load_npz(os.path.join(npz_dir, "ml20m_eval_in.npz")).tocsr()
        R_gt = sp.load_npz(os.path.join(npz_dir, "ml20m_eval_gt.npz")).tocsr()
    else:
        R_fit = sp.load_npz(os.path.join(npz_dir, f"{ds_name}_train.npz")).tocsr()
        R_in = R_fit
        R_gt = sp.load_npz(os.path.join(npz_dir, f"{ds_name}_test.npz")).tocsr()
    R_fit.sort_indices(); R_in.sort_indices(); R_gt.sort_indices()
    return R_fit, R_in, R_gt
