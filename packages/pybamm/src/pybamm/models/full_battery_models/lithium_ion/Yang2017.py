import warnings

import pybamm

from .dfn import DFN


class Yang2017(DFN):
    """
    DFN with EC-reaction-limited SEI and irreversible lithium plating, following
    Yang et al. (2017).

    .. deprecated::
        ``Yang2017`` will be removed in a future release. The parameters needed to
        reproduce the paper are not publicly available, so use the equivalent
        :class:`pybamm.lithium_ion.DFN` directly (see the warning message for the
        options).
    """

    fixed_options = {
        "working electrode": "both",
        "SEI": ("ec reaction limited", "none"),
        "SEI film resistance": "distributed",
        "SEI porosity change": "true",
        "lithium plating": ("irreversible", "none"),
        "lithium plating porosity change": "true",
    }

    def __init__(self, options=None, name="Yang2017", build=True):
        warnings.warn(
            "pybamm.lithium_ion.Yang2017 is deprecated and will be removed in a "
            "future release. Use the equivalent DFN instead:\n\n"
            "    model = pybamm.lithium_ion.DFN(\n"
            "        {\n"
            '            "SEI": ("ec reaction limited", "none"),\n'
            '            "SEI film resistance": "distributed",\n'
            '            "SEI porosity change": "true",\n'
            '            "lithium plating": ("irreversible", "none"),\n'
            '            "lithium plating porosity change": "true",\n'
            "        }\n"
            "    )\n"
            "    sim = pybamm.Simulation(\n"
            '        model, parameter_values=pybamm.ParameterValues("OKane2022")\n'
            "    )",
            DeprecationWarning,
            stacklevel=pybamm.util.user_stacklevel(),
        )
        super().__init__(options=options, name=name, build=build)
        pybamm.citations.register("Yang2017")

    @property
    def default_parameter_values(self):
        # The base default (Marquis2019) has no lithium plating parameters
        return pybamm.ParameterValues("OKane2022")
