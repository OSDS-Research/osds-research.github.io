"""Run with Python 3 and NumPy. Output axes are rows, samples are columns.
The shared loss is 40*(y-floor(x))**2 + .015*(x-1.5)**2.
Small differences in numerical libraries may shift later iterates.
"""
import numpy as np
K, SLOPE, AMP, FREQ = 80., .20, .7, np.pi/1.5
START, TARGET, STEPS, ETA = -1.5, 1.5, 160, .05

def floor(x):
    return AMP * np.sin(FREQ * x)

def loss(x, y, slope=SLOPE, normal=True):
    df = AMP * FREQ * np.cos(FREQ*x)
    denom = 1 + df**2 if normal else 1.
    return K / 2 * (y - floor(x))**2 / denom + slope / 2 * (x - TARGET)**2

def gradient(w, slope, normal):
    x, y = w
    df = AMP * FREQ * np.cos(FREQ*x)
    denom = 1 + df**2 if normal else 1.
    wall = K * (y-floor(x)) / denom
    correction = wall * (y-floor(x)) * df * (-FREQ**2*floor(x)) / denom if normal else 0.
    return np.array([slope * (x - TARGET) - wall * df - correction, wall])

def simulate(method, slope=SLOPE, normal=True, steps=STEPS, eta=ETA, initial=None):
    w = (np.array([[START, START], [floor(START) + .014, floor(START) - .014]])
         if initial is None else initial.copy())
    states = [w.copy()]
    for _ in range(steps):
        grad = gradient(w, slope, normal)
        if method == "Muon":
            u, s, vt = np.linalg.svd(grad, full_matrices=False)
            active = s > 2 * np.finfo(float).eps * s[0]
            direction = u[:, active] @ vt[active]
        else:
            direction = grad
        w = w - eta * direction / np.linalg.norm(direction)
        states.append(w.copy())
    states = np.array(states)
    np.testing.assert_allclose(np.linalg.norm(np.diff(states, axis=0), axis=(1, 2)), eta, atol=1e-14)
    return states

def direction(g, method, invroot):
    p, s, rt = np.linalg.svd(g)
    keep = s > 2*np.finfo(float).eps*s[0]
    p, s, rt = p[:,keep], s[keep], rt[keep]
    if method == "Muon":
        return p @ rt
    # Work in the left singular basis of G. The root of G B^-1 G^T
    # has the same support, even when G loses rank.
    q, d, vt = np.linalg.svd((s[:,None]*rt) @ invroot, full_matrices=False)
    if method == "fast":
        return p @ q @ vt @ invroot
    root = (q*d) @ q.T
    return p @ ((2*root*s[None,:])/(s[:,None]**2+s[None,:]**2)) @ rt

def simulate_momentum(method, rms, steps, mu=.9, slope=.06):
    axis = np.array([1., -1.])/np.sqrt(2)
    x = (np.eye(2)+2*np.outer(axis, axis))/np.sqrt(5)
    b = x @ x.T / 2
    vals, axes = np.linalg.eigh(b/np.linalg.norm(b))
    invroot = (axes/np.sqrt(vals)) @ axes.T
    w0 = np.linalg.solve(x.T, simulate("Muon", .06, False)[80].T).T
    kinds = {"YHO":"exact", "fast YHO":"fast", "Muon":"Muon"}
    w=w0.copy()
    m=np.zeros_like(w)
    gradient_weight = .1 if mu == .9 else 1-mu
    p=np.empty((steps+1,2,2))
    p[0]=w@x
    for t in range(1,steps+1):
        g=gradient(p[t-1],slope,False)@x.T
        m=mu*m+gradient_weight*g
        if method in kinds:
            u=direction(m,kinds[method],invroot)
        elif method=="SGD":
            u=m
        elif method=="Sign":
            u=np.sign(m)
        elif method=="Adam beta2=0":
            if np.any(g==0):
                raise ArithmeticError("Zero denominator in the beta2=0 Adam control")
            u=m/np.abs(g)
        else:
            raise ValueError(method)
        w-=2*rms*u/np.linalg.norm(u)
        p[t]=w@x
    step_rms=np.sqrt(np.mean((np.diff(p,axis=0)@np.linalg.inv(x))**2,axis=(1,2)))
    np.testing.assert_allclose(step_rms,rms,rtol=0,atol=2e-15)
    return p, np.max(abs(step_rms-rms))


if __name__=="__main__":
    for method in ("YHO","fast YHO","Muon","SGD","Sign"):
        p,error=simulate_momentum(method,.003125,2560,.9,.03)
        hit=np.flatnonzero(np.linalg.norm(p-np.array([1.5,0])[None,:,None],axis=1).max(axis=1)<=.01)
        print(method, "arrival", hit[0] if hit.size else "not reached", "max RMS error",error)
        np.savetxt(method.replace(" ","_")+".csv",
                   np.column_stack((np.arange(len(p)),p.reshape(len(p),4),loss(*p.transpose(1,0,2),.03,False).sum(1))),
                   delimiter=",",header="step,x1,x2,y1,y2,loss",comments="")
