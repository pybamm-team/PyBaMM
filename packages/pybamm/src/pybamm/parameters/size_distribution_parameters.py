#
# Helper function for adding particle-size distribution parameter values
# to a parameter set
#
from typing import Literal

import numpy as np

import pybamm
from pybamm.type_definitions import Numeric

Radius = pybamm.Symbol | Numeric
Weighting = Literal["area", "number", "volume"]


def _mean_radius(
    param: pybamm.ParameterValues, name: str, radius: Radius | None
) -> Radius:
    """Use the supplied radius or follow the named parameter when it changes."""
    if name not in param:
        raise KeyError(
            f"get_size_distribution_parameters needs '{name}' in the parameter values."
        )
    if isinstance(radius, pybamm.Symbol):
        return radius
    return radius or pybamm.Parameter(name)


def _to_area_weighted_mean(R_av: Radius, sd: float, input_as: Weighting) -> Radius:
    """Convert a lognormal mean radius from number or volume weighting to area weighting."""
    # Power-weighting a lognormal by R**k keeps sigma_ln (and relative sd) fixed and
    # shifts the mean by exp(k * sigma_ln**2) = (1 + sd**2)**k.
    if input_as == "area":
        return R_av
    if input_as == "number":
        return R_av * (1 + sd**2) ** 2
    return R_av / (1 + sd**2)


def _radius_limits(
    R_av_in: Radius,
    R_av_a: Radius,
    sd: float,
    R_min: Radius | None,
    R_max: Radius | None,
) -> tuple[Radius, Radius]:
    """Scale explicit limits by the input mean and default limits by the area-weighted mean."""
    r_min = np.max([0, 1 - sd * 5]) * R_av_a if R_min is None else R_min * R_av_in
    r_max = (1 + sd * 5) * R_av_a if R_max is None else R_max * R_av_in
    return r_min, r_max


def get_size_distribution_parameters(
    param: pybamm.ParameterValues,
    R_n_av: Radius | None = None,
    R_n_av_prim: Radius | None = None,
    R_n_av_sec: Radius | None = None,
    R_p_av: Radius | None = None,
    R_p_av_prim: Radius | None = None,
    R_p_av_sec: Radius | None = None,
    sd_n: float = 0.3,
    sd_n_prim: float = 0.3,
    sd_n_sec: float = 0.3,
    sd_p: float = 0.3,
    sd_p_prim: float = 0.3,
    sd_p_sec: float = 0.3,
    R_min_n: Radius | None = None,
    R_min_n_prim: Radius | None = None,
    R_min_n_sec: Radius | None = None,
    R_min_p: Radius | None = None,
    R_min_p_prim: Radius | None = None,
    R_min_p_sec: Radius | None = None,
    R_max_n: Radius | None = None,
    R_max_n_prim: Radius | None = None,
    R_max_n_sec: Radius | None = None,
    R_max_p: Radius | None = None,
    R_max_p_prim: Radius | None = None,
    R_max_p_sec: Radius | None = None,
    working_electrode: str = "both",
    composite: str = "neither",
    input_as: Weighting = "area",
) -> pybamm.ParameterValues:
    """
    A convenience method to add standard area-weighted particle-size distribution
    parameter values to a parameter set. A lognormal distribution is assumed for
    each electrode, with mean set equal to the particle radius parameter in the
    set (default) or a custom value. The standard deviations and min/max radii
    are specified relative (i.e. scaled by) the mean radius for convenience.
    Only the dimensional values are output from this method. By default the
    distribution and min/max radii are expressions of the particle radius
    parameter, so they follow later changes to it.

    Parameters
    ----------
    param : :class:`pybamm.ParameterValues`
        The parameter values to add the distribution parameters to.
    R_n_av : float (optional)
        The mean particle radius (dimensional) of the negative electrode, weighted
        according to ``input_as`` (area-weighted by default).
        Default is the parameter "Negative particle radius [m]" in param.
    R_p_av : float (optional)
        The mean particle radius (dimensional) of the positive electrode, weighted
        according to ``input_as`` (area-weighted by default).
        Default is the parameter "Positive particle radius [m]" in param.
    sd_n : float (optional)
        The standard deviation of the negative electrode distribution (weighted
        according to ``input_as``), scaled by the mean radius R_n_av.
        Default is 0.3 * R_n_av.
    sd_p : float (optional)
        The standard deviation of the positive electrode distribution (weighted
        according to ``input_as``), scaled by the mean radius R_p_av.
        Default is 0.3 * R_p_av.
    R_min_n : float (optional)
        Minimum radius in negative electrode, scaled by the input mean radius R_n_av.
        Default is 0 or 5 standard deviations below the converted area-weighted mean
        (if positive).
    R_min_p : float (optional)
        Minimum radius in positive electrode, scaled by the input mean radius R_p_av.
        Default is 0 or 5 standard deviations below the converted area-weighted mean
        (if positive).
    R_max_n : float (optional)
        Maximum radius in negative electrode, scaled by the input mean radius R_n_av.
        Default is 5 standard deviations above the converted area-weighted mean.
    R_max_p : float (optional)
        Maximum radius in positive electrode, scaled by the input mean radius R_p_av.
        Default is 5 standard deviations above the converted area-weighted mean.
    electrode : str (optional)
        Which electrode to add parameters for. If "both" (default), size distribution
        parameters are added for both electrodes. Otherwise can be "negative" or
        "positive" to indicate a half-cell model, in which case size distribution
        parameters are only added for a single electrode.
    input_as : {"area", "number", "volume"}, optional
        Weighting of the mean radius and relative standard deviation for every
        electrode and phase, including those that fall back to the radius in
        ``param``. Defaults to ``"area"``. When ``"number"`` or ``"volume"`` is
        given, the lognormal parameters are converted analytically to the
        equivalent area-weighted particle-size distribution.
    """
    if input_as not in ("area", "number", "volume"):
        raise ValueError(
            f"input_as must be 'area', 'number', or 'volume', got {input_as!r}"
        )

    if working_electrode == "both":
        # Radii from given parameter set
        if composite == "negative" or composite == "both":
            R_n_av_prim_in = _mean_radius(
                param, "Primary: Negative particle radius [m]", R_n_av_prim
            )
            R_n_av_sec_in = _mean_radius(
                param, "Secondary: Negative particle radius [m]", R_n_av_sec
            )
            R_n_av_prim_a = _to_area_weighted_mean(R_n_av_prim_in, sd_n_prim, input_as)
            R_n_av_sec_a = _to_area_weighted_mean(R_n_av_sec_in, sd_n_sec, input_as)
            r_min_n_prim, r_max_n_prim = _radius_limits(
                R_n_av_prim_in, R_n_av_prim_a, sd_n_prim, R_min_n_prim, R_max_n_prim
            )
            r_min_n_sec, r_max_n_sec = _radius_limits(
                R_n_av_sec_in, R_n_av_sec_a, sd_n_sec, R_min_n_sec, R_max_n_sec
            )

            # Area-weighted particle-size distribution
            def f_a_dist_n_prim(R: pybamm.Symbol) -> pybamm.Symbol:
                return lognormal(R, R_n_av_prim_a, sd_n_prim * R_n_av_prim_a)

            def f_a_dist_n_sec(R: pybamm.Symbol) -> pybamm.Symbol:
                return lognormal(R, R_n_av_sec_a, sd_n_sec * R_n_av_sec_a)

            param.update(
                {
                    "Primary: Negative minimum particle radius [m]": r_min_n_prim,
                    "Primary: Negative maximum particle radius [m]": r_max_n_prim,
                    "Primary: Negative area-weighted "
                    + "particle-size distribution [m-1]": f_a_dist_n_prim,
                    "Secondary: Negative minimum particle radius [m]": r_min_n_sec,
                    "Secondary: Negative maximum particle radius [m]": r_max_n_sec,
                    "Secondary: Negative area-weighted "
                    + "particle-size distribution [m-1]": f_a_dist_n_sec,
                }
            )
        else:
            R_n_av_in = _mean_radius(param, "Negative particle radius [m]", R_n_av)
            R_n_av_a = _to_area_weighted_mean(R_n_av_in, sd_n, input_as)
            r_min_n, r_max_n = _radius_limits(
                R_n_av_in, R_n_av_a, sd_n, R_min_n, R_max_n
            )

            # Area-weighted particle-size distribution
            def f_a_dist_n(R: pybamm.Symbol) -> pybamm.Symbol:
                return lognormal(R, R_n_av_a, sd_n * R_n_av_a)

            param.update(
                {
                    "Negative minimum particle radius [m]": r_min_n,
                    "Negative maximum particle radius [m]": r_max_n,
                    "Negative area-weighted "
                    + "particle-size distribution [m-1]": f_a_dist_n,
                }
            )

    if composite == "positive" or composite == "both":
        R_p_av_prim_in = _mean_radius(
            param, "Primary: Positive particle radius [m]", R_p_av_prim
        )
        R_p_av_sec_in = _mean_radius(
            param, "Secondary: Positive particle radius [m]", R_p_av_sec
        )
        R_p_av_prim_a = _to_area_weighted_mean(R_p_av_prim_in, sd_p_prim, input_as)
        R_p_av_sec_a = _to_area_weighted_mean(R_p_av_sec_in, sd_p_sec, input_as)
        r_min_p_prim, r_max_p_prim = _radius_limits(
            R_p_av_prim_in, R_p_av_prim_a, sd_p_prim, R_min_p_prim, R_max_p_prim
        )
        r_min_p_sec, r_max_p_sec = _radius_limits(
            R_p_av_sec_in, R_p_av_sec_a, sd_p_sec, R_min_p_sec, R_max_p_sec
        )

        # Area-weighted particle-size distribution
        def f_a_dist_p_prim(R: pybamm.Symbol) -> pybamm.Symbol:
            return lognormal(R, R_p_av_prim_a, sd_p_prim * R_p_av_prim_a)

        def f_a_dist_p_sec(R: pybamm.Symbol) -> pybamm.Symbol:
            return lognormal(R, R_p_av_sec_a, sd_p_sec * R_p_av_sec_a)

        param.update(
            {
                "Primary: Positive minimum particle radius [m]": r_min_p_prim,
                "Primary: Positive maximum particle radius [m]": r_max_p_prim,
                "Primary: Positive area-weighted "
                + "particle-size distribution [m-1]": f_a_dist_p_prim,
                "Secondary: Positive minimum particle radius [m]": r_min_p_sec,
                "Secondary: Positive maximum particle radius [m]": r_max_p_sec,
                "Secondary: Positive area-weighted "
                + "particle-size distribution [m-1]": f_a_dist_p_sec,
            }
        )
    else:
        # Radii from given parameter set
        R_p_av_in = _mean_radius(param, "Positive particle radius [m]", R_p_av)
        R_p_av_a = _to_area_weighted_mean(R_p_av_in, sd_p, input_as)
        r_min_p, r_max_p = _radius_limits(R_p_av_in, R_p_av_a, sd_p, R_min_p, R_max_p)

        # Area-weighted particle-size distribution
        def f_a_dist_p(R: pybamm.Symbol) -> pybamm.Symbol:
            return lognormal(R, R_p_av_a, sd_p * R_p_av_a)

        param.update(
            {
                "Positive minimum particle radius [m]": r_min_p,
                "Positive maximum particle radius [m]": r_max_p,
                "Positive area-weighted "
                + "particle-size distribution [m-1]": f_a_dist_p,
            }
        )
    return param


def lognormal(
    x: pybamm.Symbol | Numeric,
    x_av: pybamm.Symbol | Numeric,
    sd: pybamm.Symbol | Numeric,
) -> pybamm.Symbol:
    """
    A PyBaMM lognormal distribution for use with particle-size distribution models.
    The independent variable is x, range 0 < x < Inf, with mean x_av and standard
    deviation sd. Note: if, e.g. X is lognormally distributed, then the mean and
    standard deviations used here are of X rather than the normal distribution log(X).
    """

    mu_ln = pybamm.log(x_av**2 / pybamm.sqrt(x_av**2 + sd**2))
    sigma_ln = pybamm.sqrt(pybamm.log(1 + sd**2 / x_av**2))

    out = (
        pybamm.exp(-((pybamm.log(x) - mu_ln) ** 2) / (2 * sigma_ln**2))
        / pybamm.sqrt(2 * np.pi * sigma_ln**2)
        / x
    )
    return out
