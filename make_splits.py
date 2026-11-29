"""Cluster all training samples by RNA sequence (MMseqs2) and split them 90/5/5 by cluster.

Samples = what the h5 will contain:
  * small entries the builder reads from pdb_files/ (from the v8 h5, those passing the training filters)
  * files written by split_entries_to_pdb.py: whole RNA chains with context, and crops of large rRNA chains

Each sample gets the sequence cluster(s) of its RNA:
  * whole-chain file: its RNA chain (chain A)          * crop: the rRNA chain it was cut from
  * small entry: all its RNA chains (>= --min-len nt); an entry with several RNA chains joins their clusters
Sequences of at least 11 nt are clustered with MMseqs2 (--min-seq-id, -c coverage of both sequences);
shorter ones are only grouped when identical. Groups of joined clusters never cross splits.

Groups carrying a --balance modification (default PSU, 5MC, OMG) go first to validation or test, each group
where it fills the most missing share, until each split holds ~--frac of the distinct residues of every one;
other groups then fill each split to --frac of the samples. The result depends on the group order, so --tries
random orders (--seed) are tried and the most balanced one is kept;
groups larger than --max-group samples always go to train, so that one RNA family cannot fill a test set.

Chain and crop files without PSU/5MC/OMG are dropped before clustering (--keep-unmodified-split-files keeps them):
the small entries are the original data, the split files only add modified residues.

Outputs (in --out-dir, prefix --prefix):
  splits_mods_{train,validation,test}.txt   sample ids as stored in the h5 (e.g. 1EHZ, 7F5S_L5-CROP3)
  splits_mods_samples.csv                   sample, kind, cluster group, split, sequence length, PSU/5MC/OMG

Usage:
    python make_splits.py
"""
import argparse
import os
import subprocess
from collections import Counter, defaultdict
from multiprocessing import Pool

import gemmi
import h5py
import numpy as np
import pandas as pd

ROOT = "/scratch/izar/maazoun"
MMSEQS = f"{ROOT}/tools/mmseqs/bin/mmseqs"
MODS = ["PSU", "5MC", "OMG"]
GRNADE_FILES = {"train": "grnade_das_train_set.txt", "validation": "grnade_das_validation_set_psu.txt",
                "test": "grnade_das_test_set.txt"}
TRAIN_MAX_SIZE, TRAIN_MIN_RES, TRAIN_MAX_BA = 1024 * 8, 10, 1   # config.py
MIN_KMER_LEN = 11                                                 # mmseqs -k 11


def to_nt(seq):
    """RNA sequence -> MMseqs2 nucleotide alphabet (U -> T, anything unusual -> N)."""
    seq = seq.upper().replace("U", "T")
    return "".join(c if c in "ACGT" else "N" for c in seq)


def small_entry_chains(args):
    """RNA chain sequences and modification counts of one small entry (first model)."""
    pdb_id, path, min_len = args
    try:
        st = gemmi.read_structure(path)
        st.setup_entities()
        seqs, mods = [], Counter()
        for ch in st[0]:
            poly = ch.get_polymer()
            if poly.check_polymer_type() not in (gemmi.PolymerType.Rna, gemmi.PolymerType.DnaRnaHybrid):
                continue
            names = [r.name for r in poly]
            mods.update(n for n in names if n in MODS)
            if len(names) >= min_len:
                seqs.append(to_nt(gemmi.one_letter_code(names)))
        return pdb_id, seqs, mods, ""
    except Exception as e:
        return pdb_id, [], Counter(), repr(e)


def run_mmseqs(seqs, work, min_seq_id, cov, threads):
    """Cluster unique sequences; returns {sequence: representative sequence}."""
    os.makedirs(work, exist_ok=True)
    fa = os.path.join(work, "seqs.fa")
    with open(fa, "w") as f:
        for i, s in enumerate(seqs):
            f.write(f">s{i}\n{s}\n")
    subprocess.run([MMSEQS, "easy-cluster", fa, os.path.join(work, "res"), os.path.join(work, "tmp"),
                    "--min-seq-id", str(min_seq_id), "-c", str(cov), "--cov-mode", "0", "--dbtype", "2",
                    "-k", "11", "--split-memory-limit", "4G", "--threads", str(threads), "-v", "1"], check=True)
    tsv = pd.read_csv(os.path.join(work, "res_cluster.tsv"), sep="\t", header=None, names=["rep", "member"])
    idx = {f"s{i}": s for i, s in enumerate(seqs)}
    return {idx[m]: idx[r] for r, m in zip(tsv.rep, tsv.member)}


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=f"{ROOT}/pdb_download/pdb_split/manifest.csv")
    ap.add_argument("--h5", default=f"{ROOT}/risotto/datasets/pdb_bprna_structures_nuc_v8_mods.h5",
                    help="current h5, used for the small entries that pass the training filters")
    ap.add_argument("--out-dir", default=f"{ROOT}/risotto/datasets")
    ap.add_argument("--min-seq-id", type=float, default=0.8)
    ap.add_argument("--cov", type=float, default=0.8, help="minimum alignment coverage of both sequences")
    ap.add_argument("--min-len", type=int, default=10, help="RNA chains shorter than this are ignored for clustering")
    ap.add_argument("--frac", type=float, default=0.05, help="fraction of samples in validation and in test")
    ap.add_argument("--max-group", type=float, default=0.01,
                    help="groups with more than this fraction of all samples always go to train")
    ap.add_argument("--balance", nargs="+", default=MODS, choices=MODS,
                    help="validation and test each get ~frac of the distinct residues of these modifications")
    ap.add_argument("--tries", type=int, default=500, help="random group orders tried; the most balanced is kept")
    ap.add_argument("--balance-tol", type=float, default=1.25,
                    help="a split may exceed its share of the balanced modification by this factor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-unmodified-split-files", action="store_true",
                    help="keep chain/crop files without PSU/5MC/OMG (default: split files only add modifications)")
    ap.add_argument("--prefix", default="splits_mods", help="output file prefix")
    ap.add_argument("--grnade-baseline", action="store_true",
                    help="small entries keep their gRNAde Das split; small entries outside the gRNAde lists are only "
                         "kept with a modification; chains, crops and those entries get their own 90/5/5 split")
    ap.add_argument("--grnade-dir", default=f"{ROOT}/risotto/datasets")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count()))
    a = ap.parse_args()

    # --- samples from the split files
    man = pd.read_csv(a.manifest, keep_default_na=False, low_memory=False)
    for m in MODS:
        man[f"n_{m}"] = pd.to_numeric(man[f"n_{m}"], errors="coerce").fillna(0).astype(int)
    split_ids = set(man.pdb_id[man.status != "not split: builder reads original"])
    chain_seq = {(r.pdb_id, r.chain): r.sequence for r in man.itertuples() if r.status in ("written", "cropped")}

    # distinct modified residues of each cropped chain (crops overlap, so their own counts double-count)
    crop_chain_mods = {f"{r.pdb_id}/{r.chain}": {m: getattr(r, f"n_{m}") for m in MODS}
                       for r in man[man.status == "cropped"].itertuples()}

    samples = []   # dicts: sample, kind, pdb_id, seqs, mods
    for r in man[man.status.isin(["written", "written crop"])].itertuples():
        crop = r.status == "written crop"
        samples.append({"sample": r.file.split(".")[0].upper(), "kind": "crop" if crop else "chain",
                        "pdb_id": r.pdb_id, "seqs": [to_nt(chain_seq[(r.pdb_id, r.chain)])],
                        "crop_chain": f"{r.pdb_id}/{r.chain}" if crop else "",
                        **{f"n_{m}": getattr(r, f"n_{m}") for m in MODS}})
    print(f"split files: {len(samples)}")

    # --- small entries: in the current h5, passing the training filters, not replaced by split files
    with h5py.File(a.h5, "r") as hf:
        keys = np.array(hf["metadata/keys"]).astype("U")
        rsizes = np.array(hf["metadata/rsizes"])
    ok = [k.split("/")[1] for k, (n_atoms, n_res) in zip(keys, rsizes)
          if int(k.split("/")[2]) <= TRAIN_MAX_BA and n_atoms <= TRAIN_MAX_SIZE and n_res >= TRAIN_MIN_RES]
    small_ids = sorted(set(ok) - split_ids)
    jobs = [(i, f"{ROOT}/pdb_download/pdb_files/{i}.pdb.gz", a.min_len) for i in small_ids]
    with Pool(a.workers) as pool:
        out = pool.map(small_entry_chains, jobs, chunksize=16)
    errors = [(i, e) for i, _, _, e in out if e]
    for pdb_id, seqs, mods, _ in out:
        samples.append({"sample": pdb_id, "kind": "entry", "pdb_id": pdb_id, "seqs": seqs, "crop_chain": "",
                        **{f"n_{m}": mods[m] for m in MODS}})
    print(f"small entries passing the training filters: {len(small_ids)} (read errors: {len(errors)})")

    # --- split files (chains of large entries, crops) only add modifications: the small entries are the
    # original data; a chain or crop without PSU/5MC/OMG is dropped (before clustering, so splits rebalance)
    if not a.keep_unmodified_split_files:
        n0 = len(samples)
        samples = [s for s in samples if s["kind"] == "entry" or any(s[f"n_{m}"] > 0 for m in MODS)]
        print(f"dropped {n0 - len(samples)} chain/crop files without modification -> {len(samples)} samples")

    # --- gRNAde Das split of the small entries (by PDB id, as the v7 runs matched them)
    grnade = {}
    if a.grnade_baseline:
        for s, fn in GRNADE_FILES.items():
            for x in open(os.path.join(a.grnade_dir, fn)).read().split():
                grnade.setdefault(x.upper().split("_")[0].split("-")[0], s)
        n0 = len(samples)
        for smp in samples:
            smp["grnade"] = grnade.get(smp["pdb_id"].upper(), "") if smp["kind"] == "entry" else ""
        samples = [s for s in samples if s["kind"] != "entry" or s["grnade"] or any(s[f"n_{m}"] > 0 for m in MODS)]
        print(f"gRNAde baseline: dropped {n0 - len(samples)} small entries outside the gRNAde lists without modification")
        print("  small entries per gRNAde split:", dict(Counter(s["grnade"] for s in samples if s["grnade"])))

    # --- cluster unique sequences
    uniq = sorted({s for smp in samples for s in smp["seqs"]})
    long_seqs = [s for s in uniq if len(s) >= MIN_KMER_LEN]
    rep = run_mmseqs(long_seqs, os.path.join(a.out_dir, f"mmseqs_{a.prefix}"), a.min_seq_id, a.cov, a.workers)
    for s in uniq:
        rep.setdefault(s, s)          # short or unclustered sequences: their own cluster
    print(f"unique sequences: {len(uniq)} -> clusters: {len(set(rep.values()))}")

    # --- join clusters that share a sample, one group per connected set
    uf = UnionFind()
    for smp in samples:
        reps = [rep[s] for s in smp["seqs"]] or [f"nochain:{smp['sample']}"]
        for r in reps:
            uf.find(r)
        for r in reps[1:]:
            uf.union(reps[0], r)
        smp["group_key"] = reps[0]
    groups = {}
    for smp in samples:
        smp["group"] = groups.setdefault(uf.find(smp["group_key"]), len(groups))
    df = pd.DataFrame(samples)
    sizes = df.group.value_counts()
    print(f"groups: {len(sizes)} | largest: {sizes.iloc[:5].tolist()} samples")

    # distinct modified residues per group: whole chains and entries as they are, cropped chains once
    def distinct_mods(d):
        out = {m: int(d[f"n_{m}"][d.kind != "crop"].sum()) for m in MODS}
        for cc in d.crop_chain[d.kind == "crop"].unique():
            for m in MODS:
                out[m] += crop_chain_mods[cc][m]
        return out
    gmods = {g: distinct_mods(d) for g, d in df.groupby("group")}

    # --- gRNAde baseline: entries keep their gRNAde split; the other samples ("mods" track) follow their group:
    # dropped when it holds a gRNAde validation/test entry (no leakage into the gRNAde sets), train when it
    # holds a gRNAde train entry (no leakage into the mods sets), otherwise split below
    df["split"] = ""
    df["track"] = "mods"
    if a.grnade_baseline:
        fixed = df.grnade != ""
        df.loc[fixed, "split"] = df.grnade[fixed]
        df.loc[fixed, "track"] = "grnade"
        fixed_splits = df[fixed].groupby("group").split.agg(set)
        g_eval = {g for g, ss in fixed_splits.items() if ss & {"validation", "test"}}
        g_train = set(fixed_splits.index) - g_eval
        df.loc[~fixed & df.group.isin(g_eval), "split"] = "dropped"
        df.loc[~fixed & df.group.isin(g_train), "split"] = "train"
        print(f"mods track: {int((~fixed & df.group.isin(g_eval)).sum())} samples dropped (group of a gRNAde "
              f"validation/test entry), {int((~fixed & df.group.isin(g_train)).sum())} to train (group of a gRNAde train entry)")
    pool = df.split == ""
    sizes = df[pool].group.value_counts()

    # --- 90/5/5 by group of the remaining samples: validation and test each with ~frac of the samples and of the
    # distinct residues of every --balance modification
    bal = a.balance
    b_target = {m: a.frac * sum(gmods[g][m] for g in sizes.index) for m in bal}
    n_target, cap = a.frac * int(pool.sum()), a.max_group * len(df)
    evals = ("validation", "test")

    def assign(order):
        split_of = {g: "train" for g in order}
        filled = {s: {"n": 0, **{m: 0 for m in bal}} for s in evals}
        # pass 1: groups carrying a balanced modification, into the split where they fill the most missing share,
        # without any modification going over balance_tol x its target
        for g in order:
            n, gm = sizes[g], gmods[g]
            if n > cap or not any(gm[m] for m in bal):
                continue
            best, best_gain = None, 0.0
            for s in evals:
                f = filled[s]
                if f["n"] + n > n_target or any(f[m] + gm[m] > a.balance_tol * b_target[m] for m in bal if gm[m]):
                    continue
                gain = sum(min(gm[m], max(0.0, b_target[m] - f[m])) / b_target[m] for m in bal if b_target[m])
                if gain > best_gain:
                    best, best_gain = s, gain
            if best is not None:
                split_of[g] = best
                filled[best]["n"] += n
                for m in bal:
                    filled[best][m] += gm[m]
        # pass 2: groups without them, until each split holds frac of the samples
        for g in order:
            n = sizes[g]
            if n > cap or any(gmods[g][m] for m in bal):
                continue
            for s in evals:
                if filled[s]["n"] + n <= n_target:
                    split_of[g] = s
                    filled[s]["n"] += n
                    break
        # worst relative miss over splits and balanced modifications (samples included)
        dev = max([abs(filled[s][m] / b_target[m] - 1) for s in evals for m in bal if b_target[m]] +
                  [abs(filled[s]["n"] / n_target - 1) for s in evals])
        return dev, split_of

    # the greedy result depends on the group order: keep the best of several random orders
    rng = np.random.default_rng(a.seed)
    best_dev, split_of = min((assign(rng.permutation(sizes.index.values)) for _ in range(a.tries)), key=lambda x: x[0])
    print(f"best of {a.tries} orders: worst deviation from the targets {best_dev:.1%}")
    df.loc[pool, "split"] = df.group[pool].map(split_of)

    os.makedirs(a.out_dir, exist_ok=True)
    def write_ids(name, mask):
        with open(os.path.join(a.out_dir, f"{a.prefix}_{name}.txt"), "w") as f:
            f.write("\n".join(sorted(df["sample"][mask])) + "\n")
    for s in ("train", "validation", "test"):
        write_ids(s, df.split == s)              # validation/test: both tracks together
        if a.grnade_baseline:
            for t in ("grnade", "mods"):
                if s != "train":
                    write_ids(f"{s}_{t}", (df.split == s) & (df.track == t))
    df["seq_lengths"] = df.seqs.map(lambda x: ";".join(str(len(s)) for s in x))
    df.drop(columns=["seqs", "group_key", "crop_chain"]).to_csv(os.path.join(a.out_dir, f"{a.prefix}_samples.csv"), index=False)

    # --- summary
    summ = df.groupby(["split", "track"]).agg(samples=("sample", "size"), groups=("group", "nunique"),
                                   entries=("kind", lambda k: (k == "entry").sum()),
                                   chain_files=("kind", lambda k: (k == "chain").sum()),
                                   crops=("kind", lambda k: (k == "crop").sum()),
                                   **{f"{m} occurrences": (f"n_{m}", "sum") for m in MODS})
    summ["fraction"] = (summ.samples / len(df)).round(3)
    dist = {k: distinct_mods(d) for k, d in df.groupby(["split", "track"])}
    for m in MODS:
        summ[f"{m} distinct"] = [dist[k][m] for k in summ.index]
    with pd.option_context("display.width", 250):
        print("\n" + summ.to_string())
    extra = " and {validation,test}_{grnade,mods}.txt" if a.grnade_baseline else ""
    print(f"\nwritten: {a.out_dir}/{a.prefix}_{{train,validation,test}}.txt{extra}, {a.prefix}_samples.csv")


if __name__ == "__main__":
    main()
