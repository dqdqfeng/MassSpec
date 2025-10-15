import torch
import torch.nn as nn
import torch.nn.functional as F

import rdkit
from rdkit import Chem
import time

import main
from typing import List
import math
import copy
import numpy as np
import utils
import heapq
from hashlib import blake2b
from collections import Counter
import random
import ctypes
import itertools
import statistics

import copy
import config

import torch.distributed as dist
from torch.distributed import rpc
import network
import dag
import main
import pickle

inference_time = 0.0

class Inference:
    def __init__(self, state_dict = None):
        self.model = network.Network(
            x_long_dim = config._x_long_dim,
            x_real_dim = config._x_real_dim,
            e_dim = config._e_dim,
            num_encoder_layers = 12,
            embedding_dim = 256,
            ffn_embedding_dim = 1024,
            num_attention_heads = 16,
            resid_pdrop = 0.0,
            attn_pdrop = 0.0,
            num_obk_actions = config._num_obk_actions,
            num_rbk_actions = config._num_rbk_actions,
            num_exn_actions = config._num_exn_actions,
            num_global_neg_hs_actions = config._max_global_neg_hs + 2,
        )
        if state_dict is not None:
            self.model.load_state_dict(state_dict)
        self.model.eval()

    def doit(self, batch_data):
        torch.set_num_threads(6)
        global inference_time
        if batch_data is not None:
            with torch.no_grad():
                st = time.time()
                logit = self.model(batch_data)
                ed = time.time()
                inference_time += ed - st
                return logit

if __name__ == '__main__':
    #import pstats, cProfile, line_profiler

    rpc.init_rpc(
        'main', rank = 0, world_size = 0,
        rpc_backend_options = rpc.TensorPipeRpcBackendOptions(
            init_method = 'tcp://localhost:37599',
            rpc_timeout = 3600,
        ),
    )
    state_dict = torch.load('log/ckpt/latest', map_location = 'cpu')['model_state_dict']
    rref = rpc.remote('main', Inference, args = (state_dict,))

    ds = pickle.load(open('/mnt/beegfs/bulk/mirror/df394/data/metabolite-nist-20-ms-ms/train_val_test.acc_ppm5.0_merge_ppm20.0_large_peak_ratio0.1_tautomer0.95_dist1.val.pkl', 'rb'))

    for i, d in enumerate(ds):
        mol = Chem.MolFromSmiles(d['Smiles'])
        if mol.GetNumAtoms() < 30:
            continue
        
        st = time.time()
        ret = dag.generate_training_data(rref, d = d, ppm = 20.0,
            num_sim = 10000, max_node_force_halt = 10000,
            mode = 'test', train_max_nodes = 4096, test_max_nodes = 4096, max_excision_group = 1,
            weight_dist = 0.0, weight_one = 0.0, weight_ring = 0.0, weight_exn = 0.0,
            remove_peak_thres = 0.01,
        )
        ed = time.time()
        print(ed - st, ret)

    # d = main.parse_nisp_msp(items[0])
    # profile = line_profiler.LineProfiler(dag.collator)
    # ret = profile.runcall(dag.generate_training_data, gpu_worker_rref = rref, d = d, ppm = 20.0, num_sim = 1000000, mode = 'train', train_max_nodes = 4096, test_max_nodes = 4096, max_excision_group = 1, weight_tree_entropy = 0.001)
    # profile.print_stats()


