import os
import multiprocessing
import rdkit
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdMolDescriptors
import numpy as np
from openbabel import openbabel
from multiprocessing import Pool
from functools import partial
from rdkit.Chem.MolStandardize import rdMolStandardize

import argparse
import random
import pickle
import dag
import copy


precursor_types = ('[M+H]+', '[M-H]-')


def convert(in_format, out_format, text):
    obConversion = openbabel.OBConversion()
    obConversion.SetInAndOutFormats(in_format, out_format)
    mol = openbabel.OBMol()
    obConversion.ReadString(mol, text)
    return obConversion.WriteString(mol)


def canoninize_smiles(smiles):
    return convert('inchi', 'smi', convert('smi', 'inchi', smiles).split()[0]).split()[0]


class MultipleDict:
    def __init__(self):
        self.d = []

    def get(self, key):
        for k, v in self.d:
            if k == key:
                return v
        return None

    def override(self, key, value):
        for i in range(len(self.d)):
            if self.d[i][0] == key:
                self.d[i] = (key, value)
                return
        raise KeyError

    def __getitem__(self, key):
        for k, v in self.d:
            if k == key:
                return v
        raise KeyError

    def __setitem__(self, key, value):
        self.d.append((key, value))

    def __contains__(self, key):
        return any(k == key for k, _ in self.d)

    def __str__(self):
        parts = []
        for k, v in self.d:
            if k == 'peaks':
                parts.append('\n'.join(f"{m} {i}" for m, i in v))
            elif k == 'Num peaks':
                parts.append(f"{k}: {len(self['peaks'])}")
            else:
                parts.append(f"{k}: {v}")
        return '\n'.join(parts)


def parse_nisp_msp(item):
    lines = item.split('\n')
    dt = MultipleDict()
    for i, line in enumerate(lines):
        if line.startswith('Num peaks: '):
            num_peaks = int(line.split()[-1])
            assert i + num_peaks + 1 == len(lines)
            data = []
            for j in range(i + 1, len(lines)):
                parts = lines[j].split(maxsplit = 2)
                data.append((float(parts[0]), float(parts[1])))
            dt['Num peaks'] = num_peaks
            dt['peaks'] = np.asarray(data, dtype = float)
            break
        else:
            parts = line.split(maxsplit = 1)
            dt[parts[0][:-1]] = parts[1]
    return dt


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


non_metals = set(['H', 'B', 'C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'Ge', 'As', 'Se', 'Br', 'Sb', 'Te', 'I', 'Po', 'At', 'Ts'])


def decode_and_filter(text):
    d = parse_nisp_msp(text)
    keys = formula_to_element_count(d['Formula']).keys()
    if any(key not in non_metals for key in keys):
        return None
    if d['Spectrum_type'] != 'MS2':
        return None
    if d['Precursor_type'] not in precursor_types:
        return None
    return d


def find_smiles(d, mol_path):
    path_id = os.path.join(mol_path, f"ID{d['ID']}.MOL")
    path_casno = os.path.join(mol_path, f"S{d['CASNO']}.MOL")
    has_id = os.path.exists(path_id)
    has_casno = os.path.exists(path_casno)
    if not has_id and not has_casno:
        return None
    assert has_id ^ has_casno

    mol_text = open(path_id if has_id else path_casno, 'r').read().rstrip()
    lines = mol_text.split('\n')

    # easy fix for typo
    if lines[-1] == '$$$$' and lines[-2] != 'M  END':
        lines.insert(-1, 'M  END')
    smiles = convert('mol', 'smiles', '\n'.join(lines)).split()[0]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    assert formula_to_element_count(rdMolDescriptors.CalcMolFormula(mol)) == formula_to_element_count(d['Formula'])

    # enumerator = rdMolStandardize.TautomerEnumerator()
    # enumerator.Canonicalize(mol)
    inchikey = Chem.MolToInchiKey(mol)
    if 'InChIKey' not in d or d['InChIKey'][:14] != inchikey[:14]:
        return None
    d.d.insert(0, ('Smiles', Chem.MolToSmiles(mol)))
    return d


def generate_smiles(msp_path, mol_path, num_procs):
    texts = open(msp_path, 'r').read().strip().split('\n\n')
    print(f"reading done, {len(texts)} instances remaining...")

    # it is possible that workload is not evenly distributed, so shuffling is required
    random.shuffle(texts)

    with Pool(num_procs) as p:
        ds = p.map(decode_and_filter, texts)
    ds = [d for d in ds if d is not None]
    print(f"decoding done..., {len(ds)} instances remaining")

    with Pool(num_procs) as p:
        ds = p.map(partial(find_smiles, mol_path = mol_path), ds)
    ds = [d for d in ds if d is not None]
    print(f"smiles generation done..., {len(ds)} instances remaining")
    return ds


def purify_spectrum(d, acc_ppm, merge_ppm, large_peak_ratio, dist, is_training):
    all_peaks = d['peaks']
    intensity = max(peak[1] for peak in all_peaks)

    max_valence = {}
    def get_max_valence(element):
        value = max_valence.get(element)
        if value is not None:
            return value
        table = rdkit.Chem.GetPeriodicTable()
        value = max(Chem.PeriodicTable.GetValenceList(table, element))
        max_valence[element] = value
        return value

    acc_eps = acc_ppm / 1e6
    merge_eps = merge_ppm / 1e6
    all_peaks = all_peaks.tolist()
    all_peaks.sort(key = lambda x: x[0])

    def calc_ratio(m1, m2):
        return (m2 - m1) / (m2 + m1)

    def merge_peaks(peak1, peak2):
        m1, i1 = peak1
        m2, i2 = peak2
        return (m1 * i1 + m2 * i2) / (i1 + i2), i1 + i2

    while len(all_peaks) > 1:
        ratio, idx = min((calc_ratio(all_peaks[idx][0], all_peaks[idx + 1][0]), idx) for idx in range(len(all_peaks) - 1))
        if ratio < merge_eps:
            # merge peaks[idx] and peaks[idx + 1]
            all_peaks[idx] = merge_peaks(all_peaks[idx], all_peaks[idx + 1])
            del all_peaks[idx + 1]
        else:
            break

    assert d['Precursor_type'] in precursor_types
    formula_dt = formula_to_element_count(d['Formula'])
    tot_hs = formula_dt['H'] if 'H' in formula_dt else 0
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

    # generate graphs for later usage
    # lipcpp.bool is_subformula_legit(vector[int] node_labels, vector[vector[int]] edges, vector[int] formula, int dist)
    m_symbol = {}
    symbols = []
    mol = Chem.MolFromSmiles(d['Smiles'])
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        assert symbol != 'H'
        if symbol not in m_symbol:
            m_symbol[symbol] = len(m_symbol)
            symbols.append(symbol)
    node_labels = [m_symbol[mol.GetAtomWithIdx(i).GetSymbol()] for i in range(mol.GetNumAtoms())]
    edges = [[] for _ in range(mol.GetNumAtoms())]
    for i in range(mol.GetNumBonds()):
        bond = mol.GetBondWithIdx(i)
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges[u].append(v)
        edges[v].append(u)

    formula = [0] * len(m_symbol)
    non_h_atoms = []

    def find_all_non_h_mass(idx, mass, num_atoms, tot_valence):
        if idx == len(symbols):
            if num_atoms > 0:
                non_h_atoms.append((mass, tot_valence - 2 * (num_atoms - 1), copy.deepcopy(formula)))
        else:
            symbol = symbols[idx]
            for i in range(formula_dt[symbol] + 1):
                formula[idx] = i
                find_all_non_h_mass(idx + 1, mass + i * mass_table[symbol], num_atoms + i, tot_valence + i * get_max_valence(symbol))

    find_all_non_h_mass(0, 0.0, 0, 0)

    pending_peaks = all_peaks
    all_peaks = []
    for raw_m, max_hs, formula in non_h_atoms:
        if len(pending_peaks) == 0:
            break
        if max_hs < 0:
            # XXX e.g., F3Cl2 has max_hs -3
            continue
        # adjust raw_m with the mass of electron
        if d['Precursor_type'] == '[M+H]+':
            m = raw_m - mass_table['e']
            R = min(tot_hs + 1, max_hs + 1)
        else:
            m = raw_m + mass_table['e']
            R = min(tot_hs - 1, max_hs - 1)
        if R < 0:
            # XXX e.g., Cl2 and [M-H]-. Is it possible for Cl2 to get [M+H]+? Maybe
            continue

        lower_m = m * (1 - acc_eps)

        # pending peaks must have mass > lower_m
        idx = 0
        while idx < len(pending_peaks) and pending_peaks[idx][0] <= lower_m:
            idx += 1
        is_first = True
        while idx < len(pending_peaks):
            need_hs = round((pending_peaks[idx][0] - m) / mass_table['H'])
            assert need_hs >= 0
            if need_hs > R:
                break
            real_mass = m + need_hs * mass_table['H']
            if abs((pending_peaks[idx][0] - real_mass) / real_mass) < acc_eps:
                if is_training and is_first and dist != 100:
                    is_first = False
                    # lipcpp.bool is_subformula_legit(vector[int] node_labels, vector[vector[int]] edges, vector[int] formula, int dist)
                    if not dag.py_is_subformula_legit(node_labels, edges, formula, dist):
                        break
                all_peaks.append(pending_peaks[idx])
                del pending_peaks[idx]
            else:
                idx += 1
    all_peaks.sort(key = lambda x: x[0])
    if len(all_peaks) == 0:
        return None
    for m, i in pending_peaks:
        if i / intensity > large_peak_ratio:
            return None
    d['Num peaks'] = len(all_peaks)
    d['peaks'] = np.asarray(all_peaks, dtype = float)
    return d


def subformula_denoise(ds, num_procs, acc_ppm, merge_ppm, large_peak_ratio, dist, is_training):
    random.shuffle(ds)
    with Pool(num_procs) as p:
        ds = p.map(partial(purify_spectrum, acc_ppm = acc_ppm, merge_ppm = merge_ppm, large_peak_ratio = large_peak_ratio, dist = dist, is_training = is_training), ds)
    ds = [d for d in ds if d is not None]
    print(f"denoising done..., {len(ds)} instances remaining")
    return ds


def _augment_tautomer(d, tautomer_filter_ratio):
    enumerator = rdMolStandardize.TautomerEnumerator()
    mol = Chem.MolFromSmiles(d['Smiles'])
    inchikey = d['InChIKey']
    tauts = enumerator.Enumerate(mol)
    tauts = [(Chem.MolToSmiles(m), enumerator.ScoreTautomer(m)) for m in tauts if Chem.MolToInchiKey(m)[:14] == inchikey[:14]]

    max_score = max(score for _, score in tauts)
    if len(tauts) > 1:
        # it is possible that len(tauts) == 1 and score is negative
        tauts = [(smi, score) for smi, score in tauts if score >= max_score * tautomer_filter_ratio]
    smiles = min(smi for smi, score in tauts if score == max_score)
    d['Smiles'] = smiles
    d['tauts'] = [smi for smi, _ in tauts]
    return d


def augment_tautomer(ds, num_procs, tautomer_filter_ratio):
    with Pool(num_procs) as p:
        ds = p.map(partial(_augment_tautomer, tautomer_filter_ratio = tautomer_filter_ratio), ds)
    sz = [len(d['tauts']) for d in ds]
    print(f"tautomer generation done...")
    print('max', max(sz), 'mean', sum(sz) / len(sz), 'medium', sorted(sz)[len(sz) // 2])
    return ds


def remove_redundant(ds):
    items = []
    for d in ds:
        item = dict(
            ID = d['ID'],
            Smiles = d['Smiles'],
            Formula = d['Formula'],
            Precursor_type = d['Precursor_type'],
            Instrument = d['Instrument'],
            Instrument_type = d['Instrument_type'],
            Sample_inlet = d['Sample_inlet'],
            Collision_gas = d['Collision_gas'],
            Collision_energy = d['Collision_energy'],
            InChIKey = d['InChIKey'],
            peaks = d['peaks'],
        )
        if 'In-source_voltage' in d:
            item['In-source_voltage'] = d['In-source_voltage']
        items.append(item)
    return items


def split_dataset(ds):
    # smi_to_inchikey = {}
    # inchikey_to_smi = {}
    # for d in ds:
    #     inchikey = d['InChIKey']
    #     smi = d['Smiles']
    #     assert smi_to_inchikey.setdefault(smi, inchikey) == inchikey
    #     assert inchikey_to_smi.setdefault(inchikey, smi) == smi
    # print("done checking one-to-one mapping between smiles and inchikey")

    all_keys = sorted(list(set(d['InChIKey'] for d in ds)))
    random.seed(58)
    random.shuffle(all_keys)
    train_keys = set(all_keys[:len(all_keys) * 8 // 10])
    val_keys = set(all_keys[:len(all_keys) * 8 // 10:len(all_keys) * 9 // 10])
    test_keys = set(all_keys[len(all_keys) * 9 // 10:])
    train_ds = []
    val_ds = []
    test_ds = []

    for d in ds:
        if d['InChIKey'] in train_keys:
            train_ds.append(d)
        elif d['InChIKey'] in val_keys:
            val_ds.append(d)
        else:
            test_ds.append(d)
    return train_ds, val_ds, test_ds


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    openbabel.obErrorLog.SetOutputLevel(0)
    random.seed(58)

    parser = argparse.ArgumentParser()
    parser.add_argument('--msp-path', type = str, default = '/mnt/beegfs/bulk/mirror/df394/data/metabolite-nist-20-ms-ms/raw_data/hr_msms_nist.MSP')
    #parser.add_argument('--msp-path', type = str, default = 'hr_msms_nist.MSP')
    parser.add_argument('--mol-path', type = str, default = '/mnt/beegfs/bulk/mirror/df394/data/metabolite-nist-20-ms-ms/raw_data/hr_msms_nist.MOL')
    parser.add_argument('--output-dir', type = str, default = '/mnt/beegfs/bulk/mirror/df394/data/metabolite-nist-20-ms-ms/')
    parser.add_argument('--num-procs', type = int, default = 64)
    parser.add_argument('--acc-ppm', type = float, default = 5.0)
    parser.add_argument('--merge-ppm', type = float, default = 20.0)
    parser.add_argument('--dist', type = int, default = 1)
    parser.add_argument('--large-peak-ratio', type = float, default = 0.1)
    parser.add_argument('--tautomer-filter-ratio', type = float, default = 0.95)
    args = parser.parse_args()

    ds = generate_smiles(args.msp_path, args.mol_path, args.num_procs)
    ds = remove_redundant(ds)
    train_ds, val_ds, test_ds = split_dataset(ds)
    train_ds = subformula_denoise(train_ds, args.num_procs, args.acc_ppm, args.merge_ppm, args.large_peak_ratio, args.dist, True)
    val_ds = subformula_denoise(val_ds, args.num_procs, args.acc_ppm, args.merge_ppm, args.large_peak_ratio, args.dist, False)
    test_ds = subformula_denoise(test_ds, args.num_procs, args.acc_ppm, args.merge_ppm, args.large_peak_ratio, args.dist, False)
    train_ds = augment_tautomer(train_ds, args.num_procs, args.tautomer_filter_ratio)
    val_ds = augment_tautomer(val_ds, args.num_procs, args.tautomer_filter_ratio)
    test_ds = augment_tautomer(test_ds, args.num_procs, args.tautomer_filter_ratio)

    file_name = f"train_val_test.acc_ppm{args.acc_ppm}_merge_ppm{args.merge_ppm}_large_peak_ratio{args.large_peak_ratio}_tautomer{args.tautomer_filter_ratio}_dist{args.dist}"
    pickle.dump(train_ds, open(os.path.join(args.output_dir, f"{file_name}.train.pkl"), 'wb'))
    pickle.dump(val_ds, open(os.path.join(args.output_dir, f"{file_name}.val.pkl"), 'wb'))
    pickle.dump(test_ds, open(os.path.join(args.output_dir, f"{file_name}.test.pkl"), 'wb'))


    #ds = fragment_prune(ds, args.acc_ppm, args.large_peak_ratio)

    # from rdkit.Chem.MolStandardize import rdMolStandardize
    # enumerator = rdMolStandardize.TautomerEnumerator()
    # m = Chem.MolFromSmiles('C1=CC=C(C=C1)S(=O)(=O)NN')
    # #m = Chem.MolFromSmiles('O=c1c2ccccc2[nH]c2ccccc12')
    # tauts = enumerator.Enumerate(m)
    # for x in tauts:
    #     print(Chem.MolToSmiles(x))
    #     print(Chem.MolToInchi(x))
    #     print(enumerator.ScoreTautomer(x))
    #     print([atom.GetIsAromatic() for atom in x.GetAtoms()])
    # smis = [Chem.MolToSmiles(x) for x in tauts]
    # from IPython import embed; embed()

    # enumerator = rdMolStandardize.TautomerEnumerator()
    # smiles = open('smiles.txt', 'r').read().strip().split('\n')
    # #random.shuffle(smiles)
    # mm = 1
    # for smi in smiles:
    #     enumerator = rdMolStandardize.TautomerEnumerator()
    #     m = Chem.MolFromSmiles(smi)
    #     inchikey = Chem.MolToInchiKey(m)
    #     tauts = enumerator.Enumerate(m)
    #     tauts = [x for x in tauts if Chem.MolToInchiKey(x)[:14] == inchikey[:14]]
    #     score = enumerator.ScoreTautomer(m) 
    #     max_score = max(enumerator.ScoreTautomer(x) for x in tauts)
    #     if len(tauts) > 1:
    #         print(f"score: {score}, max_score: {max_score} ({score / max_score * 100:.3f}%)), size: {len(tauts)}", flush = True)
    #         if score / max_score < mm:
    #             mm = score / max_score
    #             print(mm)
    #             print(Chem.MolToSmiles(m))
    #             for x in tauts:
    #                 if enumerator.ScoreTautomer(x) == max_score:
    #                     print(Chem.MolToSmiles(x))
    #                     break
