import json, numpy as np, glob
Ns=[96,128,192]+([256] if glob.glob('conv_N256.json') else [])
D={N:json.load(open(f'conv_N{N}.json')) for N in Ns}
def c(v): return v[0]+1j*v[1]
print('key       | phase(0) per N | ratio TE30 dB/deg per N | ratio TM30 dB/deg per N')
for k in D[Ns[0]]:
    ph=[np.degrees(np.angle(c(D[N][k]['g0']))) for N in Ns]
    rte=[c(D[N][k]['te30'])/c(D[N][k]['g0']) for N in Ns]; rtm=[c(D[N][k]['tm30'])/c(D[N][k]['g0']) for N in Ns]
    f=lambda r:' '.join(f"{20*np.log10(abs(x)):+.2f}/{np.degrees(np.angle(x)):+6.1f}" for x in r)
    print(f"{k:9s} | {' '.join(f'{p:7.1f}' for p in ph)} | {f(rte)} | {f(rtm)}")
