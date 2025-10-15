import json

lines = open('slurm_log/slurm.err').read().strip().split('\n')

s = 'avg_excision: '
data = []
for line in lines:
    st = line.find(s)
    if st != -1:
        st += len(s)
        ed = line.find(',', st)
        data.append(float(line[st:ed]))


from IPython import embed; embed()
