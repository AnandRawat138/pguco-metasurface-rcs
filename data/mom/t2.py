import numpy as np
from pmom import Cell, solve
a=10e-3; N=256; c_=(np.arange(N)+0.5)*a/N
f=3e9; lam=299792458/f
# oblique inductive (TE, kx across strips)
w=0.1*a; m=np.zeros((N,N),bool); m[np.abs(c_-a/2)<w/2,:]=True; c=Cell(m,a)
for th in (0,30,45):
    r=solve(c,f,th,'TE',grounded=False); x=(a*np.cos(np.radians(th))/lam)*np.log(1/np.sin(np.pi*w/(2*a)))
    print('ind TE',th,np.round(r['gamma'],4),'Marc',np.round(-1/(1+2j*x),4))
# capacitive: strips along y of width a-g, E along x (TM at phi=0, normal)
g=0.1*a; m=np.zeros((N,N),bool); m[np.abs(c_-a/2)<(a-g)/2,:]=True; c=Cell(m,a)
r=solve(c,f,0,'TM',grounded=False); b=(4*a/lam)*np.log(1/np.sin(np.pi*g/(2*a)))
print('cap',np.round(r['gamma'],4),'Marc',np.round(-1j*b/(2+1j*b),4),r['iters'])
