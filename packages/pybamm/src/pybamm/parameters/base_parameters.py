#
# Base parameters class
#
import pybamm


class BaseParameters:
    """
    Overload the `__setattr__` method to record what the variable was called.

    Parameter groups that belong to a domain (an electrode, or the separator) set
    ``_domain`` in their ``__init__``; the rest leave it ``None``.
    """

    _domain: str | None = None

    def __getattribute__(self, name):
        """
        Raise more informative error to users when they try to access a
        non-existent attribute, which may have recently changed name
        """
        try:
            return super().__getattribute__(name)
        except AttributeError as e:
            for domain in ["n", "s", "p"]:
                if f"_{domain}_" in name or name.endswith(f"_{domain}"):
                    name_without_domain = name.replace(f"_{domain}_", "_").replace(
                        f"_{domain}", ""
                    )
                    if hasattr(self, domain):
                        self_domain = getattr(self, domain)
                        if hasattr(self_domain, name_without_domain):
                            raise AttributeError(
                                f"param.{name} does not exist. It has been renamed to "
                                f"param.{domain}.{name_without_domain}"
                            ) from e
                        elif hasattr(self_domain, "prim") and hasattr(
                            self_domain.prim, name_without_domain
                        ):
                            raise AttributeError(
                                f"param.{name} does not exist. It has been renamed to "
                                f"param.{domain}.prim.{name_without_domain}"
                            ) from e
                        else:
                            raise
                    else:
                        raise
            raise

    def __setattr__(self, name, value):
        domain = self._domain
        if domain is not None:
            d = domain[0]
            print_name = f"{name}_{d}"
        else:
            print_name = name
        if isinstance(value, pybamm.Symbol):
            value.print_name = print_name
        super().__setattr__(name, value)

    def __setstate__(self, state: dict) -> None:
        # Pickles from before options became a plain attribute store it as _options
        state = dict(state)
        if "_options" in state:
            state.setdefault("options", state.pop("_options"))
        self.__dict__.update(state)

    @staticmethod
    def _as_options(extra_options):
        """
        Normalise ``extra_options``, which may be ``None``, a ``dict``, or already
        model options, into a :class:`pybamm.BatteryModelOptions`.
        """
        if extra_options is None or type(extra_options) == dict:
            return pybamm.BatteryModelOptions(extra_options)
        return extra_options

    @property
    def domain(self) -> str:
        """The domain of this parameter group; ``AttributeError`` if it has none."""
        if self._domain is None:
            raise AttributeError(f"{type(self).__name__} has no domain")
        return self._domain

    @property
    def domain_Domain(self) -> tuple[str, str]:
        """The domain and its capitalised form, e.g. ``("negative", "Negative")``."""
        return self.domain, self.domain.capitalize()

    def _phase_names(self, phase, main_options):
        """
        Return the ``(phase_name, phase_prefactor)`` pair used when naming a
        particle's variables.
        """
        if (
            phase == "primary"
            and getattr(main_options, self.domain)["particle phases"] == "1"
        ):
            # Only one phase, no need to distinguish between
            # "primary" and "secondary"
            return "", ""
        else:
            # add a space so that we can use "" or (e.g.) "primary " interchangeably
            # when naming variables
            return phase + " ", phase.capitalize() + ": "


class NullParameters:
    def __getattribute__(self, name):
        "Returns 0 for some parameters that aren't found by __getattribute__"
        if name in ["epsilon_s", "Q_init", "n_Li_init", "Q_Li_init", "R_typ"]:
            return pybamm.Scalar(0)
        else:
            return super().__getattribute__(name)
