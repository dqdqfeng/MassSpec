lines = open('slurm_log/slurm.err', 'r').read().strip().split('\n')
a = []
for line in lines:
    if '[debug] grad_norm' in line:
        x = line.split()[1]
        x = x.split(',')[0]
        u, v, w = x.split(':')
        x = int(u) * 60 * 60 + int(v) * 60 + int(w)
        a.append(x)
b = [a[i] - a[i - 1] for i in range(1, len(a))]
print(a)
print(b)
