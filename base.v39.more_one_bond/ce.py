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

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import math
import numpy as np



if __name__ == '__main__':
    items = open('/mnt/beegfs/bulk/mirror/df394/data/metabolite-nist-20-ms-ms/hr_msms_nist.smiles.no_metal.no_special_mol.ms2_only.m+h_m-h_only.ppm10.large_peak_ratio0.1.MSP.train', 'r').read().strip().split('\n\n')

    plt.rcParams.update({'font.size': 2, 'lines.linewidth': 0.2})
    fig, ax = plt.subplots(1, 1, figsize = plt.figaspect(1 / 1.0))

    best = None
    best_val = -float('inf')
    nem = []
    for item in items:
        d = main.parse_nisp_msp(item)
        try:
            precursor_mass = float(d['PrecursorMZ'])
            ce_str = d['Collision_energy']
            if 'NCE' in ce_str and 'eV' in ce_str:
                parts = ce_str.split()
                nem.append((int(parts[0][4:-1]), int(parts[1][:-2]), precursor_mass))
            nce, ev, mass = nem[-1]
            if nce == 100 and ev / mass > best_val:
                best_val = ev / mass
                print(d)
        except:
            pass
    ps = []
    d = {}
    for nce, ev, mass in nem:
        ps.append((nce, ev / mass))
        if nce not in d:
            d[nce] = []
        d[nce].append(ev / mass)
    xs, ys = zip(*ps)
    for x in d:
        ys = d[x]
        ys.sort()
        five = round(0.5 * len(ys))
        six = round(0.6 * len(ys))
        seven = round(0.7 * len(ys))
        eight = round(0.8 * len(ys))
        nine = round(0.9 * len(ys))
        ax.scatter([x] * five, ys[:five], color = 'b', s = 0.3)
        ax.scatter([x] * (six - five), ys[five:six], color = 'm', s = 0.3)
        ax.scatter([x] * (seven - six), ys[six:seven], color = 'c', s = 0.3)
        ax.scatter([x] * (eight - seven), ys[seven:eight], color = 'y', s = 0.3)
        ax.scatter([x] * (nine - eight), ys[eight:nine], color = 'g', s = 0.3)
        ax.scatter([x] * (len(ys) - nine), ys[nine:], color = 'r', s = 0.3)

    ax.grid(which = 'minor', alpha = 0.2)
    ax.grid(which = 'major', alpha = 0.5)
    ax.set_xlabel('nce')
    ax.set_ylabel('ev / mass')

    plt.tight_layout()
    plt.savefig('plot.pdf')


