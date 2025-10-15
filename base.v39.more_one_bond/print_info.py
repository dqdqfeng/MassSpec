import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import math
import numpy as np

plt.rcParams.update({'font.size': 2, 'lines.linewidth': 1})

fig, ax = plt.subplots(1, 1, figsize = plt.figaspect(1 / 1.2))

path = 'log/log.txt'

lines = open(path, 'r').read().strip().split('\n')
ys = []
for line in lines:
    if '[info]' in line:
        ys.append(float(line.split()[-1][1:-2]))

window = 100
s = sum(ys[:window])
zs = [s / window]
for i in range(window, len(ys)):
    s = s + ys[i] - ys[i - window]
    zs.append(s / window)

ax.plot(range(1, len(zs) + 1), zs)
ax.grid(which = 'minor', alpha = 0.2)
ax.grid(which = 'major', alpha = 0.5)

plt.tight_layout()
plt.savefig('plot.pdf')

