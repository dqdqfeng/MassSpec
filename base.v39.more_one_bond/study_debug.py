import matplotlib.pyplot as plt

def get(s, k):
    st = s.find(k)
    st += len(k)
    ed = s.find('\n', st)
    return s[st:ed]

path = '/mnt/beegfs/bulk/mirror/df394/data/metabolite-nist-20-ms-ms/hr_msms_nist.smiles.no_metal.no_special_mol.ms2_only.m+h_m-h_only.MSP'
items = open(path, 'r').read().strip().split('\n\n')
mm = {}
for item in items:
    mm[get(item, 'ID: ')] = get(item, 'NISTNO: ')

lines = open('log.txt', 'r').read().strip().split('\n')

data = []
for line in lines:
    d = {}
    parts = line.strip().split()
    for i, part in enumerate(parts):
        if part.endswith(':'):
            v = parts[i + 1]
            if v.endswith(','):
                v = v[:-1]
            d[part[:-1]] = v
    d['NISTNO'] = mm[d['ID']]
    data.append(d)

data.sort(key = lambda d: d['cosine'])
'''
cos = [d['cosine'] for d in data]
plt.hist(cos)
plt.savefig('cos.pdf')
'''

from IPython import embed; embed()
