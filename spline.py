import numpy as np

def sn_system(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = len(x)

    p = np.argsort(x)
    x = x[p]
    y = y[p]

    h = np.diff(x)
    D = np.diff(y) / h

    delta = np.zeros(n-2)
    for k in range(n-2):
        delta[k] = h[k] / (h[k] + h[k+1])

    lo = np.zeros(n)
    di = 2 * np.ones(n)
    up = np.zeros(n)
    b = np.zeros(n)

    up[0] = 1
    b[0] = 3 * D[0]
    lo[n - 1] = 1
    b[n - 1] = 3 * D[n - 2]

    for k in range(1,n-1):
        lo[k] = 1 - delta[k-1]
        up[k] = delta[k-1]
        b[k] = 3 * ((1 - delta[k - 1]) * D[k - 1] + delta[k - 1] * D[k])

    return lo, di, up, b

def gauss(lo, di, up, b):
    n = len(di)
    di = np.array(di, dtype=float)
    b = np.array(b, dtype=float)
    m = np.zeros(n)

    for k in range(1, n):
        m[k] = lo[k] / di[k-1]
        di[k] = di[k] - m[k]*up[k-1]
        b[k] = b[k] - m[k]*b[k-1]

    piv = di

    lam = np.zeros(n)
    lam[n-1] = b[n-1] / di[n-1]
    for k in range(n-2,-1,-1):
        lam[k] = (b[k]-up[k]*lam[k+1])/di[k]

    return lam, m, piv

def sn_evaluate(x, y, lam, z):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(x)
    s = np.zeros(z.shape)

    for k in range(z.size):
        t = z.flat[k]

        if t <= x[0]:
            s.flat[k] = y[0] + lam[0]*(t - x[0])
            continue
        elif t >= x[n-1]:
            s.flat[k] = y[n-1] + lam[n-1]*(t - x[n-1])
            continue

        lo = 0
        up = n - 1
        while up - lo > 1:
            mid = (up + lo) // 2
            if x[mid] <= t:
                lo = mid
            else:
                up = mid

        i = lo
        h = x[i+1] - x[i]
        D = (y[i+1] - y[i]) / h
        c2 = (D - lam[i]) / h
        c3 = (lam[i] - 2*D + lam[i+1]) / h**2
        d = t - x[i]
        s.flat[k] = y[i] + d*(lam[i] + d*(c2 + c3*(t - x[i+1])))

    return s
    