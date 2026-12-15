#
# Function to create battery geometries
#
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pybamm
from pybamm.type_definitions import BatteryModelOptionsLike, DomainGeometry


def battery_geometry(
    include_particles: bool = True,
    options: Mapping[str, Any] | None = None,
    form_factor: str = "pouch",
) -> pybamm.Geometry:
    """
    A convenience function to create battery geometries.

    Parameters
    ----------
    include_particles : bool, optional
        Whether to include particle domains. Can be True (default) or False.
    options : dict, optional
        Dictionary of model options. Necessary for "particle-size geometry",
        relevant for lithium-ion chemistries.
    form_factor : str, optional
        The form factor of the cell. Can be "pouch" (default) or "cylindrical".

    Returns
    -------
    :class:`pybamm.Geometry`
        A geometry class for the battery

    """
    model_options: pybamm.BatteryModelOptions | BatteryModelOptionsLike
    if options is None or type(options) == dict:
        model_options = pybamm.BatteryModelOptions(options)
    elif isinstance(options, BatteryModelOptionsLike):
        model_options = options
    else:
        model_options = pybamm.BatteryModelOptions(options)
    geo = pybamm.GeometricParameters(options)
    L_n = geo.n.L
    L_s = geo.s.L
    L_n_L_s = L_n + L_s
    # Override print_name
    L_n_L_s.print_name = "L_n + L_s"

    # Set up electrode/separator/electrode geometry
    geometry: dict[str, DomainGeometry] = {
        "negative electrode": {"x_n": {"min": 0, "max": L_n}},
        "separator": {"x_s": {"min": L_n, "max": L_n_L_s}},
        "positive electrode": {"x_p": {"min": L_n_L_s, "max": geo.L_x}},
    }

    # Add particle domains
    if include_particles is True:
        for domain in ["negative", "positive"]:
            if model_options.electrode_types[domain] == "porous":
                geo_domain = geo.n if domain == "negative" else geo.p
                d = domain[0]
                geometry.update(
                    {
                        f"{domain} particle": {
                            f"r_{d}": {"min": 0, "max": geo_domain.prim.R_typ}
                        },
                    }
                )
                phases = int(getattr(model_options, domain)["particle phases"])
                if phases >= 2:
                    geometry.update(
                        {
                            f"{domain} primary particle": {
                                f"r_{d}_prim": {"min": 0, "max": geo_domain.prim.R_typ}
                            },
                            f"{domain} secondary particle": {
                                f"r_{d}_sec": {"min": 0, "max": geo_domain.sec.R_typ}
                            },
                        }
                    )

    # Add particle size domains
    if (
        model_options.negative["particle size"] == "distribution"
        and model_options.electrode_types["negative"] == "porous"
    ):
        R_min_n = geo.n.prim.R_min
        R_max_n = geo.n.prim.R_max
        geometry.update(
            {
                "negative particle size": {"R_n": {"min": R_min_n, "max": R_max_n}},
            }
        )
        phases = int(model_options.negative["particle phases"])
        if phases >= 2:
            R_min_n_sec = geo.n.sec.R_min
            R_max_n_sec = geo.n.sec.R_max
            geometry.update(
                {
                    "negative primary particle size": {
                        "R_n_prim": {"min": R_min_n, "max": R_max_n}
                    },
                    "negative secondary particle size": {
                        "R_n_sec": {"min": R_min_n_sec, "max": R_max_n_sec}
                    },
                }
            )
    if (
        model_options.positive["particle size"] == "distribution"
        and model_options.electrode_types["positive"] == "porous"
    ):
        R_min_p = geo.p.prim.R_min
        R_max_p = geo.p.prim.R_max
        geometry.update(
            {
                "positive particle size": {"R_p": {"min": R_min_p, "max": R_max_p}},
            }
        )
        phases = int(model_options.positive["particle phases"])
        if phases >= 2:
            R_min_p_sec = geo.p.sec.R_min
            R_max_p_sec = geo.p.sec.R_max
            geometry.update(
                {
                    "positive primary particle size": {
                        "R_p_prim": {"min": R_min_p, "max": R_max_p}
                    },
                    "positive secondary particle size": {
                        "R_p_sec": {"min": R_min_p_sec, "max": R_max_p_sec}
                    },
                }
            )

    # Add current collector domains
    current_collector_dimension = model_options["dimensionality"]
    if form_factor == "pouch":
        if current_collector_dimension == 0:
            geometry["current collector"] = {"z": {"position": 1}}
        elif current_collector_dimension == 1:
            geometry["current collector"] = {
                "z": {"min": 0, "max": geo.L_z},
                "tabs": {
                    "negative": {"z_centre": geo.n.centre_z_tab},
                    "positive": {"z_centre": geo.p.centre_z_tab},
                },
            }
        elif current_collector_dimension == 2:
            geometry["current collector"] = {
                "y": {"min": 0, "max": geo.L_y},
                "z": {"min": 0, "max": geo.L_z},
                "tabs": {
                    "negative": {
                        "y_centre": geo.n.centre_y_tab,
                        "z_centre": geo.n.centre_z_tab,
                        "width": geo.n.L_tab,
                    },
                    "positive": {
                        "y_centre": geo.p.centre_y_tab,
                        "z_centre": geo.p.centre_z_tab,
                        "width": geo.p.L_tab,
                    },
                },
            }
        elif current_collector_dimension == 3:
            geometry["current collector"] = {"z": {"position": 1}}
            geometry["cell"] = {
                "x": {"min": 0, "max": geo.L_x},
                "y": {"min": 0, "max": geo.L_y},
                "z": {"min": 0, "max": geo.L_z},
            }

    elif form_factor == "cylindrical":
        if current_collector_dimension == 0:
            geometry["current collector"] = {"r_macro": {"position": 1}}
        elif current_collector_dimension == 1:
            geometry["current collector"] = {
                "r_macro": {"min": geo.r_inner, "max": 1},
            }
        elif current_collector_dimension == 3:
            geometry["current collector"] = {"z": {"position": 1}}
            geometry["cell"] = {
                "r_macro": {"min": geo.r_inner, "max": geo.r_outer},
                "z": {"min": 0, "max": geo.L_z},
            }
        else:
            raise pybamm.GeometryError(
                f"Invalid current collector dimension '{current_collector_dimension}' (should be 0 or 1 for "
                "a 'cylindrical' battery geometry)"
            )
    else:
        raise pybamm.GeometryError(
            f"Invalid form factor '{form_factor}' (should be 'pouch' or 'cylindrical')"
        )

    return pybamm.Geometry(geometry)
