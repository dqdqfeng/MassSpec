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
    fig, axes = plt.subplots(3, 3, figsize = plt.figaspect(1 / 1.0))

    axes = axes.flatten()

    it = ['Thermo Finnigan Velos Orbitrap', 'Thermo Finnigan Elite Orbitrap', 'Orbitrap Fusion Lumos']
    zs = ['Q-TOF', 'HCD', 'IT-FT/ion trap with FTMS']
    for i, tp in enumerate(it):
        for j, z in enumerate(zs):
            nem = []
            for item in items:
                d = main.parse_nisp_msp(item)
                try:
                    precursor_mass = float(d['PrecursorMZ'])
                    ce_str = d['Collision_energy']
                    if 'NCE' in ce_str and 'eV' in ce_str and d['Instrument'] == tp and d['Instrument_type'] == z:
                        parts = ce_str.split()
                        nem.append((int(parts[0][4:-1]), int(parts[1][:-2]), precursor_mass))
                except:
                    pass
            if len(nem) == 0:
                continue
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
                axes[i * 3 + j].scatter([x] * five, ys[:five], color = 'b', s = 0.3)
                axes[i * 3 + j].scatter([x] * (six - five), ys[five:six], color = 'm', s = 0.3)
                axes[i * 3 + j].scatter([x] * (seven - six), ys[six:seven], color = 'c', s = 0.3)
                axes[i * 3 + j].scatter([x] * (eight - seven), ys[seven:eight], color = 'y', s = 0.3)
                axes[i * 3 + j].scatter([x] * (nine - eight), ys[eight:nine], color = 'g', s = 0.3)
                axes[i * 3 + j].scatter([x] * (len(ys) - nine), ys[nine:], color = 'r', s = 0.3)

            axes[i * 3 + j].grid(which = 'minor', alpha = 0.2)
            axes[i * 3 + j].grid(which = 'major', alpha = 0.5)
            axes[i * 3 + j].set_xlabel('nce')
            axes[i * 3 + j].set_ylabel('ev / mass')
            axes[i * 3 + j].set_title(f"{tp}.{z}")

    plt.tight_layout()
    plt.savefig('plot.pdf')


