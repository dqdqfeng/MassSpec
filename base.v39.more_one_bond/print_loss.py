import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import math
import numpy as np

window = 1000
# (is_log_yscale, is_1_minus)
args = {
    'kl': (True, False),
    #'cosine': (True, True),
    'tot_prob_on_peak': (True, True),
    'tot_prob': (True, True),
    'tot_node': (True, False),
    #'l1': (True, False),
    'hit': (True, True),
    'hit_per_none': (True, False),
    #'solved': (True, True),
    'residual_prob': (True, False),
    'num_dag_nodes': (True, False),
    'num_sample_nodes': (True, False),
    'num_tot_nodes': (True, False),
    'p_waste': (True, False),
    'max_q_p': (True, False),
}

def to_float(s):
    if s[-1] == ',':
        return float(s[:-1])
    else:
        return float(s)

def plot(ax, a, label, key, window):
    if len(a) < window:
        return
    size = len(a) // window * window
    arg = args.get(key)
    y = np.asarray([a[i][1] for i in range(size)], float).reshape(size // window, window).mean(-1)
    if arg is not None and arg[1]:
        y = 1 - y
    x = [a[i][0] for i in range(window - 1, size, window)]
    ax.plot(x, y, linewidth = 0.3, label = label)
    if arg is not None and arg[0]:
        ax.set_yscale('log')
    ax.set_title(key if arg is None or not arg[1] else f"1 - {key}")

plt.rcParams.update({'font.size': 2, 'lines.linewidth': 1})

fig, axes = plt.subplots(4, 4, figsize = plt.figaspect(1 / 1.2))
axes = axes.flatten()

path = 'log/log.txt'

lines = open(path, 'r').read().strip().split('\n')
print('reading done...', flush = True)


keys = ['kl', 'cosine', 'l1', 'l2', 'num_sim', 'sim_error', 'num_dag_nodes', 'num_sample_nodes', 'num_tot_nodes', 'hit', 'solved', 'residual_prob', 'p_waste', 'tree_entropy', 'max_q_p']

train_data = [[] for _ in range(axes.shape[0])]
test_data = [[] for _ in range(axes.shape[0])]
next_probs = []
idx = 0
for line in lines:
    if '[train]' in line:
        idx += 1
        parts = line.strip().split()
        i = 0
        while i < len(parts):
            try:
                o = keys.index(parts[i][:-1])
                train_data[o].append((idx, to_float(parts[i + 1])))
                i += 2
            except:
                i += 1
    elif '[test]'in line:
        parts = line.strip().split()
        i = 0
        while i < len(parts):
            try:
                o = keys.index(parts[i][:-1])
                test_data[o].append((idx, to_float(parts[i + 1])))
                i += 2
            except:
                i += 1
print('preprocessing done...', flush = True)

for i, key in enumerate(keys):
    plot(axes[i], train_data[i], 'train', key, window)
    plot(axes[i], test_data[i], 'test', key, 1)
print('plotting done...', flush = True)

for i in range(axes.shape[0]):
    axes[i].grid(which = 'minor', alpha = 0.2)
    axes[i].grid(which = 'major', alpha = 0.5)
    axes[i].legend()

plt.tight_layout()
plt.savefig('plot.pdf')

