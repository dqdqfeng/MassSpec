import os
import socket
import numpy as np
import config
import torch

import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

mass_table = {
    'e': 0.000548579909065,
    'H': 1.00782503223,
    'B': 11.00930536,
    'C': 12.0,
    'N': 14.00307400443,
    'O': 15.99491461957,
    'F': 18.99840316273,
    'Si': 27.97692653465,
    'P': 30.97376199842,
    'S': 31.9720711744,
    'Cl': 34.968852682,
    'Fe': 55.93493633,
    'Co': 58.93319429,
    'As': 74.92159457,
    'Se': 79.9165218,
    'Br': 78.9183376,
    'Sn': 119.90220163,
    'I': 126.9044719,
    'Au': 196.96656879,
}

def move_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.cpu()
    elif isinstance(obj, tuple):
        return tuple(move_to_cpu(x) for x in obj)
    elif isinstance(obj, list):
        return list(move_to_cpu(x) for x in obj)
    elif isinstance(obj, dict):
        return dict((k, move_to_cpu(v)) for k, v in obj.items())
    else:
        return obj

def move_to_cuda(obj, non_blocking = False):
    if isinstance(obj, torch.Tensor):
        return obj.cuda(non_blocking = non_blocking)
    elif isinstance(obj, tuple):
        return tuple(move_to_cuda(x, non_blocking) for x in obj)
    elif isinstance(obj, list):
        return list(move_to_cuda(x, non_blocking) for x in obj)
    elif isinstance(obj, dict):
        return dict((k, move_to_cuda(v, non_blocking)) for k, v in obj.items())
    else:
        return obj

def move_to_pin_memory(obj):
    if isinstance(obj, torch.Tensor):
        return obj.pin_memory()
    elif isinstance(obj, tuple):
        return tuple(move_to_pin_memory(x) for x in obj)
    elif isinstance(obj, list):
        return list(move_to_pin_memory(x) for x in obj)
    elif isinstance(obj, dict):
        return dict((k, move_to_pin_memory(v)) for k, v in obj.items())
    else:
        return obj

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def get_free_port():
    s = socket.socket()
    s.bind(('', 0))
    port = s.getsockname()[1]
    s.close()
    return port

def adjust_lr(optimizer, lr):
    for g in optimizer.param_groups:
        g['lr'] = lr

def parse_nisp_msp(item):
    lines = item.split('\n')
    dt = {}
    for i, line in enumerate(lines):
        if line.startswith('Num peaks: '):
            num_peaks = int(line.split()[-1])
            assert i + num_peaks + 1 == len(lines)
            data = []
            for j in range(i + 1, len(lines)):
                parts = lines[j].split(maxsplit = 2)
                data.append((float(parts[0]), float(parts[1])))
            dt['peaks'] = np.asarray(data)
            break
        else:
            parts = line.split(maxsplit = 1)
            dt[parts[0][:-1]] = parts[1]
    return dt

def formula_to_mass(s : str) -> float:
    lo = 0
    mass = 0.0
    while lo < len(s):
        hi = lo + 1
        while hi < len(s) and s[hi].islower():
            hi += 1
        element = s[lo:hi]
        lo = hi
        if lo < len(s) and s[lo].isdigit():
            hi = lo + 1
            while hi < len(s) and s[hi].isdigit():
                hi += 1
            num = int(s[lo:hi])
        else:
            num = 1
        mass += mass_table[element] * num
        lo = hi
    return mass

def formula_to_element_count(s : str) -> dict:
    lo = 0
    d = {}
    while lo < len(s):
        hi = lo + 1
        while hi < len(s) and s[hi].islower():
            hi += 1
        element = s[lo:hi]
        lo = hi
        if lo < len(s) and s[lo].isdigit():
            hi = lo + 1
            while hi < len(s) and s[hi].isdigit():
                hi += 1
            num = int(s[lo:hi])
        else:
            num = 1
        if num not in d:
            d[element] = num
        else:
            d[element] += num
        lo = hi
    return d

