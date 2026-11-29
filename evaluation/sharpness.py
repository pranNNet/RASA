'''
sharpness.py

How much small-scale detail a flow field has (NumPy only). Used to measure damping of roll-ups.
W: raw primitives (rho, u, v, P) [4, n, n], axis 1 = x, axis 2 = y.
'''
import numpy as np


def crop(W, region):
    '''[4, N, N] -> [4, n, n]: region [x0, x1, y0, y1] as fractions of the domain (None = whole domain)'''
    if region is None:
        return W
    N = W.shape[-1]
    x0, x1, y0, y1 = (int(round(f * N)) for f in region)
    return W[:, x0:x1, y0:y1]


def vorticity(W, dx):
    '''[4, n, n] -> [n, n]: dv/dx - du/dy. Central differences, one-sided at the edges (outflow domain).'''
    return np.gradient(W[2], dx, axis=0) - np.gradient(W[1], dx, axis=1)


def ke_spectrum(W):
    '''
    [4, n, n] -> E [n//2]: kinetic energy (velocity only, not density weighted) per wavenumber |k| = 0..n/2-1,
    in cycles per region. The domain is not periodic, so (velocity - its mean) is multiplied by a Hann window
    first; otherwise the jump between opposite edges would show up as fake small scales.
    '''
    n = W.shape[-1]
    assert W.shape[-2] == n, 'region must be square'
    win = np.outer(np.hanning(n), np.hanning(n))
    k = np.fft.fftfreq(n, 1 / n)
    K = np.rint(np.hypot(*np.meshgrid(k, k, indexing='ij'))).astype(int)
    keep = K < n // 2
    E = np.zeros(n // 2)
    for c in (1, 2):
        p = 0.5 * np.abs(np.fft.fft2((W[c] - W[c].mean()) * win)) ** 2 / n ** 4
        E += np.bincount(K[keep], p[keep], minlength=n // 2)
    return E


def sharpness(W, dx, k_high):
    '''[4, n, n] -> dict: peak_vort (max |w|),
    ke_high (kinetic energy at |k| >= k_high), spectrum [n//2]'''
    w = vorticity(W, dx)
    E = ke_spectrum(W)
    return {'peak_vort': np.abs(w).max(),
            'ke_high': E[k_high:].sum(), 'spectrum': E}
