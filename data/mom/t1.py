import numpy as np, time
from pmom import Cell, solve, ring_disc_mask
a=10e-3
# 1 full metal (all pixels) -> Gamma = -1 at the pattern plane
N=32; c=Cell(np.ones((N,N),bool),a)
for th,pol in ((0,'TE'),(30,'TE'),(30,'TM')):
    r=solve(c,10e9,th,pol); print('full metal',th,pol,np.round(r['gamma'],5),r['iters'])
# 2 free-standing inductive strip grating: strips along y, width w, E along y (TE, phi=0)
for N in (64,128,256):
    w=0.1*a; mask=np.zeros((N,N),bool); c_=(np.arange(N)+0.5)*a/N; mask[np.abs(c_-a/2)<w/2,:]=True
    c=Cell(mask,a)
    for f in (3e9,):
        lam=299792458/f
        r=solve(c,f,0,'TE',grounded=False)
        X=(a/lam)*np.log(1/np.sin(np.pi*w/(2*a)))
        G_m=-1/(1+2j*X)
        print('ind strip N',N,'MoM',np.round(r['gamma'],4),'Marcuvitz',np.round(G_m,4),'|G|^2+|T|^2', abs(r['gamma'])**2+abs(1+r['gamma'])**2, r['iters'])
