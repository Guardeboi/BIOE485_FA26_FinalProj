"""Image-quality metrics on B-mode (envelope, log-compressed) images."""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

DYN_RANGE = 60.0


def bmode(x, shape, dr=DYN_RANGE):
    """Envelope -> dB relative to the image maximum -> clipped to [-dr, 0] -> [0, 1]."""
    env = np.abs(x).reshape(shape)
    db = 20 * np.log10(env / env.max() + 1e-12)
    return np.clip((db + dr) / dr, 0.0, 1.0)


def psnr(img, ref):
    return peak_signal_noise_ratio(ref, img, data_range=1.0)


def ssim(img, ref):
    return structural_similarity(ref, img, data_range=1.0)


def rel_error(x, x_ref):
    """Scale-invariant relative error of complex images: min_c ||c x - x_ref|| / ||x_ref||."""
    c = np.vdot(x, x_ref) / np.vdot(x, x)
    return float(np.linalg.norm(c * x - x_ref) / np.linalg.norm(x_ref))


def cnr(x, shape, grid, cyst, ring=(1.25, 1.9)):
    """Contrast and CNR of a circular cyst.

    cyst = (x_center, z_center, radius) in metres.  Inside = 0.8 r disc;
    background = annulus between ring[0] r and ring[1] r.
    CNR = |mu_in - mu_out| / sqrt(var_in + var_out) on the linear envelope;
    contrast = 20 log10(mu_in / mu_out) dB.
    """
    env = np.abs(x).reshape(shape)
    Z, X = np.meshgrid(grid.z, grid.x, indexing="ij")
    r = np.hypot(X - cyst[0], Z - cyst[1])
    inside = r <= 0.8 * cyst[2]
    outside = (r >= ring[0] * cyst[2]) & (r <= ring[1] * cyst[2])
    mi, mo = env[inside].mean(), env[outside].mean()
    vi, vo = env[inside].var(), env[outside].var()
    return {"cnr": float(abs(mi - mo) / np.sqrt(vi + vo)),
            "contrast_db": float(20 * np.log10(mi / mo))}


def all_metrics(x, x_ref, grid, cysts=()):
    b, b_ref = bmode(x, grid.shape), bmode(x_ref, grid.shape)
    out = {"psnr": psnr(b, b_ref), "ssim": ssim(b, b_ref), "relerr": rel_error(x, x_ref)}
    for i, c in enumerate(cysts):
        m = cnr(x, grid.shape, grid, c)
        out[f"cnr{i}"] = m["cnr"]
        out[f"contrast{i}_db"] = m["contrast_db"]
    return out
