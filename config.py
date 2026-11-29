# import sys
from datetime import datetime


config_data = {
    'dataset_filepath': "datasets/pdb_bprna_structures_nuc_v9_split.h5",  # PSU, 5MC, OMG; large entries split per chain / cropped
    # make_splits.py --grnade-baseline --prefix splits_v11: small entries keep their gRNAde Das split (as the v7 runs);
    # chains, crops and small entries outside gRNAde only when they carry PSU/5MC/OMG, split 90/5/5 by MMseqs2
    # cluster (80% id), modification balanced. validation/test files = both tracks; *_grnade / *_mods files separately.
    # (v9 run 3250187 used splits_mods_*, v10 splits_v10_*)
    'train_selection_filepath': "datasets/splits_v11_train.txt",
    'validation_selection_filepath': "datasets/splits_v11_validation.txt",
    'test_selection_filepath': "datasets/splits_v11_test.txt",
    # training draws by cluster group (main.py GroupSampler): a draw is modified with probability p_mod,
    # then a group of that pool with probability ∝ size**group_weight_exp (0.5 = sqrt), then the next
    # member in that group's shuffled cycle; epoch_size None = number of groups
    'samples_filepath': "datasets/splits_v11_samples.csv",
    'group_sampling': True,
    'p_mod': 0.5,
    'group_weight_exp': 0.5,
    'epoch_size': None,
    'max_ba': 1,
    'max_size': 1024*8,  # 1024*12 runs out of memory on a 32 GB V100
    'min_num_res': 10,
    'r_noise': 0,
    'virt_cb': False,
    'partial': True,
}
#changed input and output layer size: N0 = 30 element features + 7 RNA classes (G, A, U, C, PSU, 5MC, OMG)
config_model = {
    "em": {'N0': 37, 'N1': 64},
    "sum": sum([
        [{'Ns': 64, 'Nh': 2, 'Nk':3, 'nn': 8}]*5,
        [{'Ns': 64, 'Nh': 2, 'Nk':3, 'nn': 16}]*5,
        [{'Ns': 64, 'Nh': 2, 'Nk':3, 'nn': 32}]*5,
        [{'Ns': 64, 'Nh': 2, 'Nk':3, 'nn': 64}]*5,
    ], []),
    "spl": {'N0': 64, 'N1': 64, 'Nh': 4},
    "dm": {'N0': 64, 'N1': 64, 'N2': 7},
}

# define run name tag
tag = datetime.now().strftime("_%Y-%m-%d_%H-%M")

config_runtime = {
    # v12 = v11 data and sampling, with the PSU coarse-grained base atom changed from C5 to N1
    # (see src/data_encoding.py psu_atoms_cg): v11 scored PSU at MCC 1.00 off the element one-hot alone
    'run_name': 'rna_v45_benchmark_grnade_das_bpRNA_cg_d5_ss64_partial_v12_psuN1'+tag, # P, C4', O2', N9/N1
    'output_dir': 'save',
    'reload': False,
    'device': 'cuda',
    'num_epochs': 200,  # v11: ~993 draws per epoch (GroupSampler) -> ~200k steps, ~35 h
    'log_step': 512,
    'eval_step': 512*8,
    'eval_size': 512,
    'learning_rate': 1e-4,
    'pos_weight_factor': 0.9,
    'pos_weight_exp': 0.5,  # positive weight = factor * ((1-p)/p)**exp; 1 = original (v9 run: ~1000 for 5MC/OMG), 0.5 = sqrt
    'comment': "",
}
