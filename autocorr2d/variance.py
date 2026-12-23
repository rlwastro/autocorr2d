"""Compute variances for autocorrelation pair count arrays

The variance and covariance functions operate on externally
supplied padded 1-D separable factors:

    d(x, y) = f(x) g(y),
    r(x, y) = a(x) b(y).

All probability arrays contain probability mass per pixel. Physical values are
normalized internally. Only NumPy and the scipy.fft modules are needed.

This was created with help from Microsoft Copilot, but was extensively edited
to simplify the code (particularly the handling of padding) and fix bugs.
This version only computes the variance for the DD/RR array; the code for the
Landy-Szalay variance and covariance has been removed.

R. White, 2026 October 14
"""

import numpy as np
import scipy.fft
from .utilities1d import convft

__all__ = [
    "variances",
]


def variances(
    f_padded,
    g_padded,
    a_padded,
    b_padded,
    support_shape,
    poisson_mean,
    x_lag_min=None,
    x_lag_max=None,
    y_lag_min=None,
    y_lag_max=None,
    rr_min_fraction=1e-10,
    zero_tolerance=0.0,
    return_1d_arrays=False,
    method=None,
    binconvolve="binfunc1",
):
    """Compute DD-only variance maps from padded separable factors.

    Parameters
    ----------
    f_padded : array_like
        Padded x factor of the data mass, ``d(x, y) = f(x) g(y)``.
    g_padded : array_like
        Padded y factor of the data mass.
    a_padded : array_like
        Padded x factor of the selection mass, ``r(x, y) = a(x) b(y)``.
    b_padded : array_like
        Padded y factor of the selection mass.
    support_shape : tuple of int
        Unpadded two-dimensional shape ``(ny, nx)``.
    poisson_mean : float
        Fixed expected Poisson count Lambda.
    x_lag_min, x_lag_max : int or None, optional
        Inclusive requested x-lag bounds. None selects the full bound.
    y_lag_min, y_lag_max : int or None, optional
        Inclusive requested y-lag bounds. None selects the full bound.
    rr_min_fraction : float, optional
        Mask RR values below this fraction of maximum requested RR.
    zero_tolerance : float or None, optional
        Padding-check tolerance. None disables the numerical check.
    return_1d_arrays : boolean, optional
        If true, also returns the 1-D arrays derived from f_padded,
        g_padded, a_padded and b_padded that describe the separable model
        for the distribution.
    method : str or dict, optional
        Specifies a convolving function (from gridding_functions.py) that
        is removed from the Fourier transform of the data mass profiles.
        If not specified, no convolving function is removed.
    binconvolve : str or dict or bool, optional
        Name of function to convolve with the power spectrum.  Default is "binfunc1".
        To get no binning function, set binconvolve=False (or another false value).
        Note some combinations of method/deconvolve/binconvolve are mathematically
        equivalent (although the roundoff errors may be different).

    Returns
    -------
    variance map over the requested lag region
    If return_1d_arrays is True, returns
        (variance, ff, gg, aa, bb)
    where ff, gg, aa and bb and the 1-d profiles determined
    from f_padded, g_padded, a_padded and b_padded describing
    the distribution model for the data (ff, gg) and the 
    window (aa, bb)..

    Notes
    -----
    The Q terms are computed with one-dimensional separable products. The DD
    population and RR terms factor into x and y autocorrelations. Consequently,
    no two-dimensional variance array is shifted or transformed.
    """
    poisson_mean = float(poisson_mean)

    if not np.isfinite(poisson_mean) or poisson_mean <= 0:
        raise ValueError("poisson_mean must be finite and positive")

    lags, lag_y, lag_x = _lag_rectangle(
        support_shape,
        x_lag_min,
        x_lag_max,
        y_lag_min,
        y_lag_max,
    )
    unique_x_lags = lag_x
    unique_y_lags = lag_y

    ff = _fft_autocorrelation_values(
        f_padded,
        unique_x_lags,
        method=method,
        binconvolve=binconvolve,
    )
    # note window function is already binned
    aa = _fft_autocorrelation_values(
        a_padded,
        unique_x_lags,
    )
    gg = _fft_autocorrelation_values(
        g_padded,
        unique_y_lags,
        method=method,
        binconvolve=binconvolve,
    )
    bb = _fft_autocorrelation_values(
        b_padded,
        unique_y_lags,
    )

    dd_population = np.outer(gg, ff)
    rr = np.outer(bb, aa)
    q_dd = _separable_q_diagonal(
        f_padded,
        g_padded,
        lags,
    ).reshape(rr.shape)
    p_shot_noise = 0.5 * dd_population
    zero_y = np.where(lag_y == 0)[0]
    zero_x = np.where(lag_x == 0)[0]

    # do not divide by rr, and multiply by square of
    # poisson_mean*(poisson_mean-1) to get variance in pairs array
    variance_map = (
        q_dd / poisson_mean
        + 2 * p_shot_noise / poisson_mean**2
    ) * (poisson_mean*(poisson_mean-1))**2
    # this is not strictly necessary, but leave it for now
    valid = rr > rr.max() * rr_min_fraction
    variance_map[~valid] = np.nan
    if return_1d_arrays:
        return variance_map, ff, gg, aa, bb
    else:
        return variance_map


def _lag_rectangle(
    support_shape,
    x_lag_min,
    x_lag_max,
    y_lag_min,
    y_lag_max,
):
    """Create an inclusive rectangular lag list and its coordinate axes."""
    ny, nx = [int(x) for x in support_shape]
    x_lag_min = -nx + 1 if x_lag_min is None else int(x_lag_min)
    x_lag_max = nx - 1 if x_lag_max is None else int(x_lag_max)
    y_lag_min = -ny + 1 if y_lag_min is None else int(y_lag_min)
    y_lag_max = ny - 1 if y_lag_max is None else int(y_lag_max)

    if (
        x_lag_min > x_lag_max
        or y_lag_min > y_lag_max
        or x_lag_min < -nx + 1
        or x_lag_max > nx - 1
        or y_lag_min < -ny + 1
        or y_lag_max > ny - 1
    ):
        # print more informative error message
        failures = [label for label, test in
                    zip(
                        ["x_lag_min > x_lag_max",
                         "y_lag_min > y_lag_max",
                         "x_lag_min < -nx + 1",
                         "x_lag_max > nx - 1",
                         "y_lag_min < -ny + 1",
                         "y_lag_max > ny - 1",
                        ],
                        [x_lag_min > x_lag_max,
                         y_lag_min > y_lag_max,
                         x_lag_min < -nx + 1,
                         x_lag_max > nx - 1,
                         y_lag_min < -ny + 1,
                         y_lag_max > ny - 1,
                        ]
                    ) if test]
        raise ValueError(f"invalid lag bounds: {', '.join(failures)}")

    lag_y = np.arange(y_lag_min, y_lag_max + 1)
    lag_x = np.arange(x_lag_min, x_lag_max + 1)

    # combine lags into filled array using np.meshgrid
    # direct loop equivalent:
    # lags1 = np.array(
    #     [(dy, dx) for dy in lag_y for dx in lag_x],
    #     dtype=int,
    # )

    lags = np.empty((len(lag_y)*len(lag_x), 2), dtype=int)
    lags[:,0], lags[:,1] = [ x.ravel() for x in
                             np.meshgrid(lag_y, lag_x, indexing="ij") ]
    return lags, lag_y, lag_x

def ampsq(cdata):
    """Return square amplitude of complex array"""
    return cdata.real**2 + cdata.imag**2

def _fft_autocorrelation_values(
    array_padded,
    lags,
    method=None,
    binconvolve=False,
):
    """Compute selected one-dimensional autocorrelation values by FFT."""
    fdata = scipy.fft.rfft(array_padded, norm="backward")
    if method is not None:
        # deconvolve gridding function
        ftnorm = convft(array_padded.shape[0], method=method, rfft=True)
        fdata /= ftnorm

    # autocorrelation is the inverse Fourier transform of the square amplitude

    facorr = ampsq(fdata)

    # if binconvolve is set, apply binning FFT
    if binconvolve:
        if binconvolve is True:
            # equivalent to binfunc1
            binfunc = "binfunc1"
        else:
            # binconvolve names the function
            binfunc = binconvolve
        facorr *= convft(array_padded.shape[0], method=binfunc, rfft=True)

    acorr = scipy.fft.fftshift(
        scipy.fft.irfft(facorr, norm="backward", n=array_padded.shape[0])
    )
    center = array_padded.size // 2
    return acorr[center + lags]


def _separable_q_diagonal(f, g, lags):
    """Compute all diagonal Q terms with separable one-dimensional sums."""
    values = np.empty(len(lags), dtype=float)

    for index, (dy, dx) in enumerate(lags):
        components = _lag_components(
            f,
            g,
            dy,
            dx,
        )
        values[index] = _separable_q_entry(
            f,
            g,
            components,
        )

    return values


def _lag_components(f, g, dy, dx):
    """Return separable signed components for one influence function.

    Array is padded, so np.roll (circular shift) is appropriate for shift.
    """
    x_parts = [
        np.roll(f, dx),
        np.roll(f, -dx),
    ]
    y_parts = [
        np.roll(g, dy),
        np.roll(g, -dy),
    ]
    return x_parts, y_parts


def _separable_q_entry(
    f,
    g,
    components,
):
    """Compute one shared-point Q entry using one-dimensional products."""
    x, y = components
    value = 0.0

    for first_index in range(len(x)):
        for second_index in range(len(x)):
            x_value = np.sum(
                f
                * x[first_index]
                * x[second_index]
            )
            y_value = np.sum(
                g
                * y[first_index]
                * y[second_index]
            )
            value += (
                x_value
                * y_value
            )

    return value

