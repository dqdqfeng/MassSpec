# distutils: language=c++

cimport cython
cimport libcpp
from libcpp.vector cimport vector
from libcpp.string cimport string as cstring
from libcpp.queue cimport queue
from libcpp.set cimport set as cset
from libcpp.pair cimport pair
from libcpp.unordered_map cimport unordered_map
from libcpp.algorithm cimport sort as stdsort
from libc.stdlib cimport rand, srand
from libc.time cimport time as ctime
from cython cimport view
from libc cimport math as cmath

import os

import threading

#from minisat.main cimport solve_sat
cdef extern from "minisat/main.h":
    libcpp.bool is_subformula_legit(vector[int] node_labels, vector[vector[int]] edges, vector[int] formula, int dist)

def py_is_subformula_legit(node_labels, edges, formula, dist):
    return is_subformula_legit(node_labels, edges, formula, dist)

cimport numpy as np
import numpy as np

np.import_array()


import torch
import torch.nn as nn
import torch.nn.functional as F

import rdkit
from rdkit import Chem

import main
from typing import List
import math
import copy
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

cdef extern from 'header.cpp':
    pass

cdef extern from 'header.h' namespace 'cspace':
    cdef cppclass Tiid:
        int i, k
        double log_leaf_p
        int dist, one_bond, ring_bond, excision

        Tiid()
        Tiid(int, int, double, int, int, int, int)

    cdef cppclass Node:
        int atomic_number, hs, shift_hs, formal_charge, total_valence, is_on_ring, no_excision
        double mass

        Node()
        Node(int, int, int, int, double)

    cdef cppclass Edge:
        int is_on_ring, is_broken

        Edge()

    cdef cppclass ActionRec:
        int kind, u, v

        ActionRec(int, int, int)

    cdef cppclass Graph:
        double tot_mass
        vector[Node] nodes
        vector[vector[pair[int, Edge]]] edges
        vector[ActionRec] action_rec

        Graph()
        void calc_hash()
        int get_tot_hs() const
        void perform_action(Graph&, int)

    cdef cppclass GraphHash:
        size_t operator()(const Graph&) const

    cdef void c_generate_data(
        Graph* graph, long long* meta_long, float* meta_real, cstring precursor_type, int max_excision_group, int is_root,
        long long* x_long, float* x_real, long long* edge_long, long long* spatial_pos, float* res_pos, long long* action_pos,
        long long* degree, long long* obk_edge, long long* obk_comp, long long* rbk_edge, long long* exn_quad, long long* exn_comp,
        long long* node_type_edge, int* ret_six_ints) nogil


@cython.boundscheck(False)
@cython.wraparound(False)
cdef pad_1d(x, padlen):
    if x.shape[0] < padlen:
        new_x = np.zeros((padlen, *x.shape[1:]), dtype = x.dtype)
        new_x[:x.shape[0]] = x
        return new_x
    return x

@cython.boundscheck(False)
@cython.wraparound(False)
cdef stack_pad_1d(xs, padlen):
    out = np.zeros((len(xs), padlen, *xs[0].shape[1:]), dtype = xs[0].dtype)
    for i, x in enumerate(xs):
        out[i, :x.shape[0]] = x
    return out

@cython.boundscheck(False)
@cython.wraparound(False)
def pad_2d(x, padlen):
    if x.shape[0] < padlen or x.shape[1] < padlen:
        new_x = np.zeros((padlen, padlen, *x.shape[2:]), dtype = x.dtype)
        new_x[:x.shape[0], :x.shape[1]] = x
        return new_x
    return x

@cython.boundscheck(False)
@cython.wraparound(False)
def stack_pad_2d(xs, padlen):
    out = np.zeros((len(xs), padlen, padlen, *xs[0].shape[2:]), dtype = xs[0].dtype)
    for i, x in enumerate(xs):
        out[i, :x.shape[0], :x.shape[1]] = x
    return out

@cython.boundscheck(False)
@cython.wraparound(False)
def pad_comp(x, padlen0, padlen2):
    if x.shape[0] < padlen0 or x.shape[2] < padlen2:
        new_x = np.zeros((padlen0, x.shape[1], padlen2), dtype = x.dtype)
        new_x[:x.shape[0], :, :x.shape[2]] = x
        return new_x
    return x

@cython.boundscheck(False)
@cython.wraparound(False)
def stack_pad_comp(xs, padlen0, padlen2):
    out = np.zeros((len(xs), padlen0, xs[0].shape[1], padlen2), dtype = xs[0].dtype)
    for i, x in enumerate(xs):
        out[i, :x.shape[0], :, :x.shape[2]] = x
    return out

@cython.boundscheck(False)
@cython.wraparound(False)
def collator(items):
    items = [
        (
            item['x_long'],
            item['x_real'],
            item['edge_long'],
            item['spatial_pos'],
            item['res_pos'],
            item['action_pos'],
            item['degree'],
            item['obk_edge'],
            item['obk_comp'],
            item['rbk_edge'],
            item['exn_quad'],
            item['exn_comp'],
            item['node_type_edge'],
            item['pred_global_neg_hs'],
            item['pred_halt'],
            item.get('grad'),
        )
        for item in items
    ]
    (
        x_longs,
        x_reals,
        edge_longs,
        spatial_poses,
        res_poses,
        action_poses,
        degrees,
        obk_edges,
        obk_comps,
        rbk_edges,
        exn_quads,
        exn_comps,
        node_type_edges,
        pred_global_neg_hses,
        pred_halts,
        grads,
    ) = zip(*items)

    max_num_node = max(i.shape[0] for i in x_longs)
    max_num_obk = max(i.shape[0] for i in obk_edges)
    max_num_rbk = max(i.shape[0] for i in rbk_edges)
    max_num_exn = max(i.shape[0] for i in exn_quads)

    n_graph = len(items)

    x_long = stack_pad_1d(x_longs, max_num_node)  # [n_graph, n_node, x_long_dim]
    x_real = stack_pad_1d(x_reals, max_num_node)  # [n_graph, n_node, x_real_dim]
    edge_long = stack_pad_2d(edge_longs, max_num_node) # [n_graph, n_node, n_node, e_dim]
    spatial_pos = stack_pad_2d(spatial_poses, max_num_node) # [n_graph, n_node, n_node]
    res_pos = stack_pad_2d(res_poses, max_num_node) # [n_graph, n_node, n_node]
    action_pos = stack_pad_2d(action_poses, max_num_node) # [n_graph, n_node, n_node]
    degree = stack_pad_1d(degrees, max_num_node) # [n_graph, max_num_node]
    obk_edge = stack_pad_1d(obk_edges, max_num_obk) # [n_graph, max_num_obk, 2]
    obk_comp = stack_pad_comp(obk_comps, max_num_obk, max_num_node) # [n_graph, max_num_obk, 2, max_num_node]
    rbk_edge = stack_pad_1d(rbk_edges, max_num_rbk) # [n_graph, max_num_rbk, 2]
    exn_quad = stack_pad_1d(exn_quads, max_num_exn) # [n_graph, max_num_exn, 4]
    exn_comp = stack_pad_comp(exn_comps, max_num_exn, max_num_node) # [n_graph, max_num_exn, 3, max_num_node]
    node_type_edge = stack_pad_2d(node_type_edges, max_num_node) # [n_graph, n_node, n_node, 2]

    if grads[0] is None:
        grad = None
    else:
        grad = np.concatenate(grads)

    action_mask = np.concatenate([
        (obk_edge != 0).any(-1, keepdims = True).repeat(config._num_obk_actions, axis = -1).reshape(n_graph, -1), # [n_graph, max_num_obk * config._num_obk_actions] bool
        (rbk_edge != 0).any(-1, keepdims = True).repeat(config._num_rbk_actions, axis = -1).reshape(n_graph, -1), # [n_graph, max_num_rbk * config._num_rbk_actions] bool
        (exn_quad != 0).any(-1, keepdims = True).repeat(config._num_exn_actions, axis = -1).reshape(n_graph, -1), # [n_graph, max_num_exn * config._num_exn_actions] bool
        np.expand_dims(np.array(pred_global_neg_hses, dtype = bool), -1).repeat(config._max_global_neg_hs + 2, axis = -1), # [n_graph, config._num_global_neg_hs_actions] bool
        np.expand_dims(np.array(pred_halts, dtype = bool), -1), # [n_graph, 1] bool
    ], axis = -1) # [n_graph, max_num_obk * config._num_obk_actions + max_num_rbk * config._num_rbk_actions + max_num_exn * config._num_exn_actions + config._num_global_neg_hs_actions + 1]

    return dict(
        x_long = torch.tensor(x_long, dtype = torch.long),
        x_real = torch.tensor(x_real, dtype = torch.float),
        edge_long = torch.tensor(edge_long, dtype = torch.long),
        spatial_pos = torch.tensor(spatial_pos, dtype = torch.long),
        res_pos = torch.tensor(res_pos, dtype = torch.float),
        action_pos = torch.tensor(action_pos, dtype = torch.long),
        degree = torch.tensor(degree, dtype = torch.long),
        obk_edge = torch.tensor(obk_edge, dtype = torch.long),
        obk_comp = torch.tensor(obk_comp, dtype = torch.bool),
        rbk_edge = torch.tensor(rbk_edge, dtype = torch.long),
        exn_quad = torch.tensor(exn_quad, dtype = torch.long),
        exn_comp = torch.tensor(exn_comp, dtype = torch.bool),
        grad = None if grad is None else torch.tensor(grad, dtype = torch.float),
        action_mask = torch.tensor(action_mask, dtype = torch.bool),
        node_type_edge = torch.tensor(node_type_edge, dtype = torch.long),
    )


cdef class Tree:
    cdef int in_stack, is_dummy, in_topo, num_to_sample
    cdef double log_sim
    cdef vector[double] out_log_p
    cdef vector[int] out_halts
    cdef object ins, out_nodes
    cdef object data
    cdef int num_actions

    cdef double log_cum_dist
    cdef double log_cum_one
    cdef double log_cum_ring
    cdef double log_cum_exn

    cdef double res_log_sim
    cdef vector[Tiid] simulator
    cdef vector[double] peak_log_sim
    cdef vector[int] action_type

    cdef Graph graph

    def __init__(self, double log_sim, int is_dummy = 0):
        self.in_stack = self.in_topo = 0
        self.is_dummy = is_dummy
        self.log_sim = log_sim
        self.ins = set()
        self.out_nodes = None
        self.log_cum_dist = self.log_cum_one = self.log_cum_ring = self.log_cum_exn = float('-inf')

@cython.boundscheck(False)
@cython.wraparound(False)
cdef fast_generate_data(Graph* graph,
                        long long[::1] meta_long,
                        float[::1] meta_real,
                        cstring precursor_type,
                        int max_excision_group, int is_root):
    cdef int n_node = graph.nodes.size()
    cdef int i, n_edge = 0
    for i in range(n_node):
        n_edge += graph.edges[i].size()

    cdef np.ndarray[np.int64_t, ndim = 2, mode = 'c'] x_long = np.empty((n_node, config._x_long_dim), dtype = np.int64)
    cdef np.ndarray[np.float32_t, ndim = 2, mode = 'c'] x_real = np.empty((n_node, config._x_real_dim), dtype = np.float32)
    cdef np.ndarray[np.int64_t, ndim = 3, mode = 'c'] edge_long = np.empty((n_node, n_node, 2), dtype = np.int64)
    cdef np.ndarray[np.int64_t , ndim = 2, mode = 'c'] spatial_pos = np.empty((n_node, n_node), dtype = np.int64)
    cdef np.ndarray[np.float32_t, ndim = 2, mode = 'c'] res_pos = np.empty((n_node, n_node), dtype = np.float32)
    cdef np.ndarray[np.int64_t , ndim = 2, mode = 'c'] action_pos = np.empty((n_node, n_node), dtype = np.int64)
    cdef np.ndarray[np.int64_t , ndim = 1, mode = 'c'] degree = np.empty((n_node,), dtype = np.int64)
    cdef np.ndarray[np.int64_t , ndim = 2, mode = 'c'] obk_edge = np.empty((n_edge, 2), dtype = np.int64)
    cdef np.ndarray[np.int64_t , ndim = 3, mode = 'c'] obk_comp = np.zeros((n_edge, 2, n_node), dtype = np.int64)
    cdef np.ndarray[np.int64_t , ndim = 2, mode = 'c'] rbk_edge = np.empty((n_edge, 2), dtype = np.int64)
    cdef np.ndarray[np.int64_t , ndim = 2, mode = 'c'] exn_quad = np.empty((n_node * 16, 4), dtype = np.int64)
    cdef np.ndarray[np.int64_t , ndim = 3, mode = 'c'] exn_comp = np.zeros((n_node * 16, 3, n_node), dtype = np.int64)
    cdef np.ndarray[np.int64_t , ndim = 3, mode = 'c'] node_type_edge = np.empty((n_node, n_node, 2), dtype = np.int64)

    cdef int ret_six_ints[6]

    with nogil:
        c_generate_data(graph, <long long*>&meta_long[0], &meta_real[0], precursor_type, max_excision_group, is_root,
                        <long long*>&x_long[0, 0], &x_real[0, 0], <long long*>&edge_long[0, 0, 0], <long long*>&spatial_pos[0, 0],
                        &res_pos[0, 0], <long long*>&action_pos[0, 0], <long long*>&degree[0],
                        <long long*>&obk_edge[0, 0], <long long*>&obk_comp[0, 0, 0], <long long*>&rbk_edge[0, 0],
                        <long long*>&exn_quad[0, 0], <long long*>&exn_comp[0, 0, 0],
                        <long long*>&node_type_edge[0, 0, 0], ret_six_ints)

    cdef int num_obk = ret_six_ints[2], num_rbk = ret_six_ints[3], num_exn = ret_six_ints[4]
    obk_edge = obk_edge[:num_obk]
    obk_comp = obk_comp[:num_obk]
    rbk_edge = rbk_edge[:num_rbk]
    exn_quad = exn_quad[:num_exn]
    exn_comp = exn_comp[:num_exn]

    return dict(
        x_long = x_long,
        x_real = x_real,
        edge_long = edge_long,
        spatial_pos = spatial_pos,
        res_pos = res_pos,
        action_pos = action_pos,
        degree = degree,
        obk_edge = obk_edge,
        obk_comp = obk_comp,
        rbk_edge = rbk_edge,
        exn_quad = exn_quad,
        exn_comp = exn_comp,
        node_type_edge = node_type_edge,
        pred_global_neg_hs = ret_six_ints[0],
        pred_halt = ret_six_ints[1],
    ), ret_six_ints[5]


def generate_data_wrapper(nodes, meta_long, meta_real, precursor_type, max_excision_group, is_root):
    cdef cstring pts = precursor_type.encode()
    cdef Tree node

    for node in nodes:
        node.data, node.num_actions = fast_generate_data(&node.graph, meta_long, meta_real, pts, max_excision_group, is_root)


def prepare_node(nodes, _meta_long, _meta_real, precursor_type, max_excision_group, is_root):
    if 'SLURM_CPUS_ON_NODE' in os.environ:
        num_cpu = int(os.environ['SLURM_CPUS_ON_NODE'])
    else:
        num_cpu = len(os.sched_getaffinity(0))
    random.shuffle(nodes)

    nprocs = min(num_cpu, len(nodes))
    thds = []
    num_nodes = len(nodes)

    # try to convert as many as python objects as possible
    cdef np.ndarray[np.int64_t, ndim = 1, mode = 'c'] meta_long = np.ascontiguousarray(_meta_long.numpy())
    cdef np.ndarray[np.float32_t, ndim = 1, mode = 'c'] meta_real = np.ascontiguousarray(_meta_real.numpy())

    for i in range(nprocs):
        thds.append(threading.Thread(target = generate_data_wrapper, args = (nodes[i * num_nodes // nprocs:(i + 1) * num_nodes // nprocs], meta_long, meta_real, precursor_type, max_excision_group, is_root)))
    for thd in thds:
        thd.start()
    for thd in thds:
        thd.join()


def find_peak(spec : np.ndarray, mz : float, ppm : float):
    left = mz * (1 - ppm / 1e6)
    right = mz * (1 + ppm / 1e6)
    cdef int lo = 0, hi = spec.shape[0], mid
    while lo < hi:
        mid = (lo + hi) >> 1
        if spec[mid, 0] <= left:
            lo = mid + 1
        elif spec[mid, 0] >= right:
            hi = mid
        else:
            return mid
    return spec.shape[0]


cdef double log_sum_exp(const vector[double]& arr):
    cdef int i, n = arr.size()
    cdef double max_val = float('-inf')

    for i in range(n):
        if arr[i] > max_val:
            max_val = arr[i]

    if max_val == float('-inf'):
        return float('-inf')

    cdef s = 0
    for i in range(n):
        s += cmath.exp(arr[i] - max_val);
    return cmath.log(s) + max_val


cdef double sum_exp(const vector[double]& arr):
    cdef int i, n = arr.size()
    cdef double max_val = float('-inf')

    for i in range(n):
        if arr[i] > max_val:
            max_val = arr[i]

    if max_val == float('-inf'):
        return 0

    cdef s = 0
    for i in range(n):
        s += cmath.exp(arr[i] - max_val);
    return s * cmath.exp(max_val)


cdef double sum_vec(const vector[double]& arr):
    cdef int i, n = arr.size()
    cdef double res = 0
    for i in range(n):
        res += arr[i]
    return res

cdef double log_plusone_exp(double x):
    if x >= 0:
        return x + cmath.log(1 + cmath.exp(-x))
    else:
        return cmath.log(1 + cmath.exp(x))


cdef int sample_on_log_p(const vector[double]& logits):
    return np.argmax(np.array(logits, dtype = np.float64) + np.random.gumbel(size = (logits.size(),)), axis = 0)


cdef check_edge_legit(const Graph& parent, const Graph& child, precursor_type):
    cdef int tot_hs_origin = parent.get_tot_hs()
    cdef int tot_hs_ion = child.get_tot_hs()
    if precursor_type == '[M+H]+':
        tot_hs_origin += 1
        tot_hs_ion += 1
    elif precursor_type == '[M-H]-':
        tot_hs_origin -= 1
        tot_hs_ion -= 1
    else:
        assert False
    return tot_hs_ion >= 0 and tot_hs_origin - tot_hs_ion >= 0


cdef evaluate(rref, nodes, test_max_nodes):
    cdef Tree node
    cdef double d

    lo = 0
    while lo < len(nodes):
        node = nodes[lo]
        hi = lo + 1
        tot_nodes = node.data['x_long'].shape[0]
        _nodes = [node]
        while hi < len(nodes):
            node = nodes[hi]
            if tot_nodes + node.data['x_long'].shape[0] <= test_max_nodes:
                _nodes.append(node)
                tot_nodes += node.data['x_long'].shape[0]
                hi += 1
            else:
                break

        batch_data = collator([node.data for node in _nodes])
        logits = rref.rpc_sync().doit(batch_data).float() # calling float() is required since inference might use half precision
        action_mask = batch_data['action_mask']
        action_mask[:, -1] = True
        logits = logits[action_mask]
        log_probs = logits.split([node.num_actions + 1 for node in _nodes])

        for node, log_prob in zip(_nodes, log_probs):
            node.out_log_p = log_prob.numpy()
            if not node.data['pred_halt']:
                node.out_log_p.pop_back()
            for d in node.out_log_p:
                assert d > float('-inf')

            node.data['grad'] = np.zeros((node.out_log_p.size(),), dtype = np.float64)

            for i in range(node.graph.action_rec.size()):
                if node.graph.action_rec[i].kind == 0:
                    node.action_type.insert(node.action_type.end(), config._num_obk_actions, 0)
                elif node.graph.action_rec[i].kind == 1:
                    node.action_type.insert(node.action_type.end(), config._num_rbk_actions, 1)
                else:
                    node.action_type.insert(node.action_type.end(), config._num_exn_actions, 2)
        
        lo = hi


def generate_training_data(gpu_worker_rref, d, ppm, int num_sim, max_node_force_halt,
                           mode, train_max_nodes, test_max_nodes, max_excision_group,
                           weight_dist, weight_one, weight_ring, weight_exn,
                           remove_peak_thres):
    srand(ctime(NULL))

    cdef int i, j, k, l, u, v, tot_dist, tot_one, tot_ring, tot_exn
    cdef int num_dag_nodes, num_sample_nodes, num_tot_nodes, max_dist
    cdef double c_d, c_dd, c_double, log_num_sim = cmath.log(num_sim), sim_error, residual_prob, max_q_p, tree_entropy
    cdef Tree node, cnt_node, gnd_node, par_node, nxt_node, root_node, start_node
    cdef vector[int] vec_i
    cdef vector[double] vec_d
    cdef vector[vector[double]] vec_vec_d
    cdef unordered_map[Graph, int, GraphHash] mm
    cdef vector[double] vec_log_residual
    cdef vector[double] vec_p_log_p
    cdef vector[double] vec_dist, vec_one, vec_ring, vec_exn
    cdef vector[double] vec_grad
    cdef Tiid c_iid

    is_train = mode == 'train'
    mol, meta_long, meta_real = main.decode(d, is_train)
    spec = d['peaks']
    precursor_type = d['Precursor_type']
    assert mode in ['train', 'test']

    if is_train:
        t_i = spec[:, 1].max() * remove_peak_thres
        rem_i = spec[spec[:, 1] < t_i, 1].sum()
        spec = spec[spec[:, 1] >= t_i]
        num_peaks = spec.shape[0]
        q = np.zeros((num_peaks + 1,), dtype = np.float64)
        q[:num_peaks] = spec[:, 1] / (spec[:, 1].sum() + rem_i)
        q[num_peaks] = rem_i / (spec[:, 1].sum() + rem_i)
    else:
        num_peaks = spec.shape[0]
        q = np.zeros((num_peaks + 1,), dtype = np.float64)
        q[:num_peaks] = spec[:, 1] / spec[:, 1].sum()

    eval_sizes = []
    with torch.no_grad():
        # root_node -> start_node -> all other nodes
        root_node = Tree(log_sim = log_num_sim)
        Chem.rdmolops.Kekulize(mol, clearAromaticFlags = False)

        for i in range(mol.GetNumAtoms()):
            atom = mol.GetAtomWithIdx(i)
            root_node.graph.nodes.push_back(Node(
                atom.GetAtomicNum() - 1,
                atom.GetNumImplicitHs() + atom.GetNumExplicitHs(),
                atom.GetFormalCharge(),
                atom.GetTotalValence(),
                utils.mass_table[atom.GetSymbol()],
            ))

        root_node.graph.edges.resize(root_node.graph.nodes.size())
        for i in range(mol.GetNumBonds()):
            bond = mol.GetBondWithIdx(i)
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            root_node.graph.edges[u].push_back(pair[int, Edge](v, Edge()))
            root_node.graph.edges[v].push_back(pair[int, Edge](u, Edge()))

        start_node = Tree(log_sim = float('-inf'))
        start_node.graph = root_node.graph

        start_node.graph.calc_hash()
        all_nodes = [root_node, start_node]
        mm[start_node.graph] = 1

        prepare_node([root_node], meta_long, meta_real, precursor_type, max_excision_group, is_root = 1)
        prepare_node([start_node], meta_long, meta_real, precursor_type, max_excision_group, is_root = 0)

        eval_sizes.append(2)
        evaluate(gpu_worker_rref, [root_node, start_node], test_max_nodes)

        for i in range(config._max_global_neg_hs + 1):
            root_node.out_halts.push_back(find_peak(spec = spec, mz = root_node.graph.tot_mass - i * utils.mass_table['H'], ppm = ppm))
        root_node.out_halts.push_back(-1)

        start_node.out_halts.resize(start_node.num_actions, -1)
        start_node.out_halts.push_back(find_peak(spec = spec, mz = start_node.graph.tot_mass, ppm = ppm))

        start_node.ins.add((root_node, config._max_global_neg_hs + 1))
        root_node.out_nodes = [None] * (config._max_global_neg_hs + 1) + [start_node]
        start_node.out_nodes = [None] * (start_node.num_actions + 1)

        spfa = [start_node]
        while True:
            # do spfa first
            lo_spfa = 0
            for node in spfa:
                node.in_stack = 1

            to_eval_nodes = []
            while lo_spfa < len(spfa):
                node = spfa[lo_spfa]
                lo_spfa += 1
                node.in_stack = 0

                vec_d.clear()
                for par_node, i in node.ins:
                    vec_d.push_back(par_node.log_sim + par_node.out_log_p[i])
                node.log_sim = log_sum_exp(vec_d)

                # not expanded
                if node.out_nodes is None:
                    continue

                for i in range(node.out_halts.size()):
                    if node.out_halts[i] == -1 and node.log_sim + node.out_log_p[i] >= 0:
                        nxt_node = node.out_nodes[i]
                        if nxt_node is None:
                            nxt_node = Tree(log_sim = float('-inf'))
                            node.graph.perform_action(nxt_node.graph, i)

                            if not check_edge_legit(node.graph, nxt_node.graph, precursor_type):
                                node.out_halts[i] = num_peaks
                                continue

                            nxt_node.graph.calc_hash()

                            if not mm.count(nxt_node.graph):
                                to_eval_nodes.append(nxt_node)
                                mm[nxt_node.graph] = len(all_nodes)
                                all_nodes.append(nxt_node)
                                if is_train and len(all_nodes) > max_node_force_halt:
                                    gpu_worker_rref.rpc_sync().doit(None)
                                    root_node.data['grad'].fill(0)
                                    ret = {'batch_datas': [collator([root_node.data])]}
                                    return ret
                            else:
                                nxt_node = all_nodes[int(mm[nxt_node.graph])]
                        
                            node.out_nodes[i] = nxt_node
                            nxt_node.ins.add((node, i))

                        if not nxt_node.in_stack:
                            spfa.append(nxt_node)
                            nxt_node.in_stack = 1

            if len(to_eval_nodes) == 0:
                break
            prepare_node(to_eval_nodes, meta_long, meta_real, precursor_type, max_excision_group, is_root = 0)

            eval_sizes.append(len(to_eval_nodes))
            evaluate(gpu_worker_rref, to_eval_nodes, test_max_nodes)
            for node in to_eval_nodes:
                node.out_halts.resize(node.num_actions, -1)
                if node.data['pred_halt']:
                    node.out_halts.push_back(find_peak(spec = spec, mz = node.graph.tot_mass, ppm = ppm))
                    node.out_nodes = [None] * (node.num_actions + 1)
                else:
                    node.out_nodes = [None] * node.num_actions
            spfa = to_eval_nodes

        # print('num_sim', num_sim, 'len(all_nodes)', len(all_nodes), flush = True)
        num_dag_nodes = len(all_nodes)
        # done all dag build, simulate low probability branches next
        # for each (node, i) pair, check if (node.out_halts[i] == -1 and node.out_nodes[i] is None)
        # cannot use the condition {log_sim + out_log_p[i] < 0} because start_node may have log_sim < 0 (but still expanded)
        to_sample = []
        for node in all_nodes:
            vec_i.clear()
            vec_d.clear()
            for i in range(node.out_halts.size()):
                if node.out_halts[i] == -1 and node.out_nodes[i] is None:
                    vec_i.push_back(i)
                    vec_d.push_back(node.log_sim + node.out_log_p[i])
            if vec_d.size() == 0:
                continue

            node.res_log_sim = log_sum_exp(vec_d)
            vec_log_residual.push_back(node.res_log_sim)
            node.num_to_sample = <int>cmath.ceil(cmath.exp(node.res_log_sim))
            indices = np.argmax(
                np.array(vec_d, dtype = np.float64) + np.random.gumbel(size = (node.num_to_sample, vec_d.size())),
                axis = 1,
            )
            for i in indices:
                to_sample.append([[(node, vec_i[i])], None])
        residual_prob = sum_exp(vec_log_residual) / num_sim

        pending = copy.copy(to_sample)
        dummy_edges = []
        dummy_halts = []
        while len(pending) > 0:
            # all traverse to leaf (unexpanded) nodes
            idx = 0
            while idx < len(pending):
                cnt_node, i = pending[idx][0][-1]
                while cnt_node.out_halts[i] == -1 and cnt_node.out_nodes[i] is not None:
                    cnt_node = cnt_node.out_nodes[i]
                    i = sample_on_log_p(cnt_node.out_log_p)
                    pending[idx][0].append((cnt_node, i))
                if cnt_node.out_halts[i] != -1:
                    pending[idx][1] = cnt_node.out_halts[i]
                    pending[idx] = pending[-1]
                    pending.pop()
                else:
                    idx += 1
            if len(pending) == 0:
                break

            # pending needs evaluation
            to_eval_nodes = []
            for trajectory, _ in pending:
                node, i = trajectory[-1]
                # there might be duplicated (node, i)
                if node.out_halts[i] != -1 or node.out_nodes[i] is not None:
                    continue

                nxt_node = Tree(log_sim = float('-inf'), is_dummy = 1)
                node.graph.perform_action(nxt_node.graph, i)

                if not check_edge_legit(node.graph, nxt_node.graph, precursor_type):
                    node.out_halts[i] = num_peaks
                    if not node.is_dummy:
                        dummy_halts.append((node, i))
                    continue

                nxt_node.graph.calc_hash()

                if not mm.count(nxt_node.graph):
                    to_eval_nodes.append(nxt_node)
                    mm[nxt_node.graph] = len(all_nodes)
                    all_nodes.append(nxt_node)
                    if is_train and len(all_nodes) > max_node_force_halt:
                        gpu_worker_rref.rpc_sync().doit(None)
                        root_node.data['grad'].fill(0)
                        ret = {'batch_datas': [collator([root_node.data])]}
                        return ret
                else:
                    nxt_node = all_nodes[int(mm[nxt_node.graph])]

                node.out_nodes[i] = nxt_node
                if not node.is_dummy:
                    dummy_edges.append((node, i))

            if len(to_eval_nodes) == 0:
                continue
            prepare_node(to_eval_nodes, meta_long, meta_real, precursor_type, max_excision_group, is_root = 0)

            eval_sizes.append(len(to_eval_nodes))
            evaluate(gpu_worker_rref, to_eval_nodes, test_max_nodes)
            for node in to_eval_nodes:
                node.out_halts.resize(node.num_actions, -1)
                if node.data['pred_halt']:
                    node.out_halts.push_back(find_peak(spec = spec, mz = node.graph.tot_mass, ppm = ppm))
                    node.out_nodes = [None] * (node.num_actions + 1)
                else:
                    node.out_nodes = [None] * node.num_actions

        if mode == 'train':
            gpu_worker_rref.rpc_sync().doit(None)

        num_tot_nodes = len(all_nodes)
        num_sample_nodes = num_tot_nodes - num_dag_nodes
        dummy_nodes = [node for node in all_nodes if node.is_dummy]
        dag_nodes = [node for node in all_nodes if not node.is_dummy]

        for trajectory, k in to_sample:
            gnd_node, i = trajectory[0]
            cnt_node, j = trajectory[-1]
            assert cnt_node.out_nodes is not None and cnt_node.out_halts[j] == k

            c_double = gnd_node.log_sim - log_num_sim
            tot_one = tot_ring = tot_exn = 0
            for node, l in trajectory:
                c_double += node.out_log_p[l]
                if l < node.action_type.size():
                    if node.action_type[l] == 0:
                        tot_one += 1
                    elif node.action_type[l] == 1:
                        tot_ring += 1
                    else:
                        tot_exn += 1
            gnd_node.simulator.push_back(Tiid(i, k, c_double, len(trajectory), tot_one, tot_ring, tot_exn))

        # carefully recover the DAG to the old version before sampling
        for node, i in dummy_edges:
            node.out_nodes[i] = None
        for node, i in dummy_halts:
            node.out_halts[i] = -1

        # we have everything now, do a topological sort on all nodes
        for node in dag_nodes:
            for i in range(node.out_halts.size()):
                nxt_node = node.out_nodes[i]
                if nxt_node is not None:
                    nxt_node.in_topo += 1
        topo = []
        que = [root_node]
        while len(que) > 0:
            node = que.pop()
            topo.append(node)
            for i in range(node.out_halts.size()):
                nxt_node = node.out_nodes[i]
                if nxt_node is not None:
                    nxt_node.in_topo -= 1
                    if nxt_node.in_topo == 0:
                        que.append(nxt_node)
        assert len(topo) == len(dag_nodes)

        # calculate log_cum stuff
        for node in reversed(topo):
            vec_dist.clear()
            vec_one.clear()
            vec_ring.clear()
            vec_exn.clear()
            if node.simulator.size() > 0:
                # calculate accumulative dist
                for c_iid in node.simulator:
                    # vec_dist.push_back(cmath.exp(node.res_log_sim - log_num_sim) / node.simulator.size() * c_iid.dist)
                    vec_dist.push_back(node.res_log_sim - log_num_sim - cmath.log(node.simulator.size()) + cmath.log(c_iid.dist))
                    vec_one.push_back(node.res_log_sim - log_num_sim - cmath.log(node.simulator.size()) + cmath.log(c_iid.one_bond))
                    vec_ring.push_back(node.res_log_sim - log_num_sim - cmath.log(node.simulator.size()) + cmath.log(c_iid.ring_bond))
                    vec_exn.push_back(node.res_log_sim - log_num_sim - cmath.log(node.simulator.size()) + cmath.log(c_iid.excision))
            for i in range(node.out_halts.size()):
                nxt_node = node.out_nodes[i]
                if node.out_halts[i] == -1:
                    if nxt_node is not None:
                        vec_dist.push_back(node.log_sim + node.out_log_p[i] - nxt_node.log_sim + nxt_node.log_cum_dist)
                        vec_one.push_back(node.log_sim + node.out_log_p[i] - nxt_node.log_sim + nxt_node.log_cum_one)
                        vec_ring.push_back(node.log_sim + node.out_log_p[i] - nxt_node.log_sim + nxt_node.log_cum_ring)
                        vec_exn.push_back(node.log_sim + node.out_log_p[i] - nxt_node.log_sim + nxt_node.log_cum_exn)

                if node.out_halts[i] != -1 or nxt_node is not None:
                    vec_dist.push_back(node.log_sim + node.out_log_p[i] - log_num_sim)
                    if i < node.action_type.size():
                        if node.action_type[i] == 0:
                            vec_one.push_back(node.log_sim + node.out_log_p[i] - log_num_sim)
                        elif node.action_type[i] == 1:
                            vec_ring.push_back(node.log_sim + node.out_log_p[i] - log_num_sim)
                        else:
                            vec_exn.push_back(node.log_sim + node.out_log_p[i] - log_num_sim)
            node.log_cum_dist = log_sum_exp(vec_dist)
            node.log_cum_one = log_sum_exp(vec_one)
            node.log_cum_ring = log_sum_exp(vec_ring)
            node.log_cum_exn = log_sum_exp(vec_exn)

        # calculate the final log_sim per peak finally
        vec_vec_d.resize(num_peaks + 1)
        for node in reversed(topo):
            assert node.log_sim > float('-inf')
            for i in range(num_peaks + 1):
                vec_vec_d[i].clear()
            
            for i in range(node.out_halts.size()):
                if node.out_halts[i] == -1:
                    nxt_node = node.out_nodes[i]
                    if nxt_node is not None:
                        # else this is a < 1 sim small edge
                        c_double = node.log_sim + node.out_log_p[i] - nxt_node.log_sim
                        for j in range(num_peaks + 1):
                            vec_vec_d[j].push_back(c_double + nxt_node.peak_log_sim[j])
                else:
                    c_double = node.log_sim + node.out_log_p[i]
                    vec_vec_d[node.out_halts[i]].push_back(c_double)

                    c_double -= log_num_sim
                    vec_p_log_p.push_back(c_double * cmath.exp(c_double))

            if node.simulator.size() > 0:
                c_double = node.res_log_sim - cmath.log(node.simulator.size())
                for c_iid in node.simulator:
                    vec_vec_d[c_iid.k].push_back(c_double)
                    vec_p_log_p.push_back(cmath.exp(node.res_log_sim - log_num_sim) / node.simulator.size() * c_iid.log_leaf_p)

            for i in range(num_peaks + 1):
                node.peak_log_sim.push_back(log_sum_exp(vec_vec_d[i]))

        log_p = np.array(root_node.peak_log_sim, dtype = np.float64)
        c_double = log_sum_exp(root_node.peak_log_sim)
        sim_error = cmath.fabs(cmath.exp(c_double) - num_sim)
        log_p -= c_double

        p = np.exp(log_p)

        kl = (q * (np.log(q.clip(min = np.exp(-100.0))) - log_p.clip(min = -100.0))).sum()
        cosine = np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q))
        l1 = np.abs(p - q).sum()
        l2 = np.square(p - q).sum()
        hit = (p[:-1] > 0).sum() / num_peaks
        solved = int((p[:-1] > 0).all())

        tree_entropy = 0
        for c_double in vec_p_log_p:
            tree_entropy += c_double
        tree_entropy = -tree_entropy

        ret = {
            'kl': kl,
            'cosine': cosine,
            'l1': l1,
            'l2': l2,
            'sim_error': sim_error,
            'num_dag_nodes': num_dag_nodes,
            'num_sample_nodes': num_sample_nodes,
            'num_tot_nodes': num_tot_nodes,
            'hit': hit,
            'solved': solved,
            'residual_prob': residual_prob,
            'p_waste': p[-1],
            'tree_entropy': tree_entropy,
            'avg_dist': cmath.exp(root_node.log_cum_dist),
            'avg_one_bond': cmath.exp(root_node.log_cum_one),
            'avg_ring_bond': cmath.exp(root_node.log_cum_ring),
            'avg_excision': cmath.exp(root_node.log_cum_exn),
        }
        if mode == 'test':
            return ret

        # for each action i which belongs to the peak j, the loss for the logit x_i should be
        # p_i * (1 - Q_j / P_j), where P and Q are peak probability and p is individual probability
        for k in range(num_peaks + 1):
            if p[k] == 0:
                vec_grad.push_back(float('nan'))
            else:
                g = p[k] - q[k]
                #vec_grad.push_back(np.sign(g) * (np.abs(g) ** 0.5))
                vec_grad.push_back(1 - q[k] / p[k])

        for node in dag_nodes:
            for i in range(node.out_halts.size()):
                k = node.out_halts[i]
                nxt_node = node.out_nodes[i]
                if k != -1:
                    node.data['grad'][i] += cmath.exp(node.log_sim + node.out_log_p[i] - log_num_sim) * vec_grad[k]
                elif nxt_node is not None:
                    # node.sim * out_p / nxt_node.sim * peak_log_sim / num_sim
                    c_double = node.log_sim + node.out_log_p[i] - log_num_sim - nxt_node.log_sim
                    for j in range(num_peaks + 1):
                        if nxt_node.peak_log_sim[j] > float('-inf'): # for ensuring p[j] > 0
                            node.data['grad'][i] += cmath.exp(c_double + nxt_node.peak_log_sim[j]) * vec_grad[j]

                    node.data['grad'][i] += weight_dist * cmath.exp(node.log_sim + node.out_log_p[i] - nxt_node.log_sim + nxt_node.log_cum_dist)
                    node.data['grad'][i] += weight_one * cmath.exp(node.log_sim + node.out_log_p[i] - nxt_node.log_sim + nxt_node.log_cum_one)
                    node.data['grad'][i] += weight_ring * cmath.exp(node.log_sim + node.out_log_p[i] - nxt_node.log_sim + nxt_node.log_cum_ring)
                    node.data['grad'][i] += weight_exn * cmath.exp(node.log_sim + node.out_log_p[i] - nxt_node.log_sim + nxt_node.log_cum_exn)

                if k != -1 or nxt_node is not None:
                    node.data['grad'][i] += weight_dist * cmath.exp(node.log_sim + node.out_log_p[i] - log_num_sim)
                    if i < node.action_type.size():
                        if node.action_type[i] == 0:
                            node.data['grad'][i] += weight_one * cmath.exp(node.log_sim + node.out_log_p[i] - log_num_sim)
                        elif node.action_type[i] == 1:
                            node.data['grad'][i] += weight_ring * cmath.exp(node.log_sim + node.out_log_p[i] - log_num_sim)
                        else:
                            node.data['grad'][i] += weight_exn * cmath.exp(node.log_sim + node.out_log_p[i] - log_num_sim)

        for trajectory, k in to_sample:
            gnd_node = trajectory[0][0]
            cnt_node = trajectory[-1][0]
            
            c_double = cmath.exp(gnd_node.res_log_sim - log_num_sim) / gnd_node.num_to_sample * vec_grad[k]
            for node, i in trajectory:
                node.data['grad'][i] += c_double

            c_double = cmath.exp(gnd_node.res_log_sim - log_num_sim) / gnd_node.num_to_sample
            tot_dist = tot_one = tot_ring = tot_exn = 0
            for node, i in reversed(trajectory):
                tot_dist += 1
                if i < node.action_type.size():
                    if node.action_type[i] == 0:
                        tot_one += 1
                    elif node.action_type[i] == 1:
                        tot_ring += 1
                    else:
                        tot_exn += 1
                node.data['grad'][i] += weight_dist * c_double * tot_dist
                node.data['grad'][i] += weight_one * c_double * tot_one
                node.data['grad'][i] += weight_ring * c_double * tot_ring
                node.data['grad'][i] += weight_exn * c_double * tot_exn

        # for training stability inspect
        max_q_p = 0.0
        for i in range(num_peaks):
            if p[i] > 0:
                max_q_p = max(max_q_p, q[i] / p[i])

        # chunk the whole DAG nodes into batches to keep the batch_size small enough to fit into memory
        batch_datas = []
        lo = 0
        while lo < len(all_nodes):
            node = all_nodes[lo]
            hi = lo + 1
            tot_nodes = node.data['x_long'].shape[0]
            datas = [node.data]
            while hi < len(all_nodes):
                node = all_nodes[hi]
                if tot_nodes + node.data['x_long'].shape[0] <= train_max_nodes:
                    datas.append(node.data)
                    tot_nodes += node.data['x_long'].shape[0]
                    hi += 1
                else:
                    break
            batch_datas.append(collator(datas))
            lo = hi

        ret['batch_datas'] = batch_datas
        ret['max_q_p'] = max_q_p
        ret['eval_sizes'] = eval_sizes

        return ret

