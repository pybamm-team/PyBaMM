import pybamm

from .dfn import DFN


class MSMR(DFN):
    fixed_options = {
        "open-circuit potential": "MSMR",
        "particle": "MSMR",
        "intercalation kinetics": "MSMR",
    }

    def _check_fixed_options(self, options):
        if "number of MSMR reactions" not in options:
            raise pybamm.OptionError(
                "number of MSMR reactions must be specified for MSMR"
            )
        super()._check_fixed_options(options)

    def __init__(self, options=None, name="MSMR", build=True):
        super().__init__(options=options, name=name, build=build)

    @property
    def default_parameter_values(self):
        return pybamm.ParameterValues("MSMR_Example")
