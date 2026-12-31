#
# Base parameters class
#
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar, overload

import pybamm
from pybamm.type_definitions import BatteryModelOptionsLike, OptionValues

T = TypeVar("T")
MainT = TypeVar("MainT", bound="BaseParameters")


class BaseParameters:
    """
    Base class for a group of parameter symbols.

    Assigning a symbol to an attribute sets the symbol's print name to the attribute's
    name, with the first letter of the group's domain as a subscript if it has one.
    """

    # Electrode and separator groups set a domain; the other groups have none
    _domain: str | None = None
    _Domain: str | None = None
    # Groups built for a set of model options keep them
    _options: OptionValues | None = None

    # It only rewords the error for a missing attribute; hidden from the checker,
    # which would otherwise accept any attribute name on a parameter group
    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> object:
            """
            Raise more informative error to users when they try to access a
            non-existent attribute, which may have recently changed name
            """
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
                            )
                        elif hasattr(self_domain, "prim") and hasattr(
                            self_domain.prim, name_without_domain
                        ):
                            raise AttributeError(
                                f"param.{name} does not exist. It has been renamed to "
                                f"param.{domain}.prim.{name_without_domain}"
                            )
                    break
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

    def __setattr__(self, name: str, value: object) -> None:
        domain = self._domain
        if domain is None:
            domain = getattr(self, "domain", None)
        if domain is not None:
            print_name = f"{name}_{domain[0]}"
        else:
            print_name = name
        if isinstance(value, pybamm.Symbol):
            value.print_name = print_name
        super().__setattr__(name, value)

    def __setstate__(self, state: dict[str, Any]) -> None:
        if "options" in state and "_options" not in state:
            state = dict(state)
            state["_options"] = state.pop("options")
        self.__dict__.update(state)

    def _set_parameters(self) -> None:
        """
        Hook run at the end of ``__init__``, once every parameter is set. It does
        nothing; a subclass may override it to add parameters.
        """

    @property
    def options(self) -> OptionValues:
        """The model options the group was built for."""
        options = self._options
        if options is None:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute 'options'"
            )
        return options

    @options.setter
    def options(self, extra_options: Mapping[str, Any] | None) -> None:
        self._set_options(extra_options)

    def _set_options(self, extra_options: Mapping[str, Any] | None) -> None:
        """Store ``extra_options``, turning ``None`` or a plain dict into options."""
        self._options = self._prepare_options(extra_options)

    def _prepare_options(self, extra_options: Mapping[str, Any] | None) -> OptionValues:
        if extra_options is None or (
            isinstance(extra_options, dict) and type(extra_options) is dict
        ):
            return pybamm.BatteryModelOptions(extra_options)
        return extra_options

    @property
    def domain(self) -> str:
        """The group's domain, such as ``"negative"``."""
        if self._domain is None:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute 'domain'"
            )
        return self._domain

    @domain.setter
    def domain(self, domain: str | None) -> None:
        self._set_domain(domain)

    def _set_domain(self, domain: str | None) -> None:
        self._domain = domain
        self._Domain = domain.capitalize() if domain is not None else None

    @property
    def domain_Domain(self) -> tuple[str, str]:
        """The domain and its capitalised form, such as ``("negative", "Negative")``."""
        domain = self.domain
        return domain, domain.capitalize()


class PhaseParameters(BaseParameters, Generic[MainT]):
    """
    Base class for the parameters of one particle phase.

    Parameters
    ----------
    phase : str
        The phase name, such as ``"primary"``.
    main_param : BaseParameters
        The group the phase belongs to, whose options name the phase.
    """

    phase: str
    main_param: MainT
    phase_name: str
    phase_prefactor: str

    def __init__(self, phase: str, main_param: MainT) -> None:
        self.phase = phase
        self.main_param = main_param
        self.phase_name = ""
        self.phase_prefactor = ""

    def set_phase_name(self) -> None:
        """
        Set ``phase_name`` and ``phase_prefactor`` from ``phase``: both empty for
        the only phase of an electrode, otherwise, for example, ``"primary "`` and
        ``"Primary: "``.
        """
        if (
            self.phase == "primary"
            and getattr(self.main_param.options, self.domain)["particle phases"] == "1"
        ):
            # Only one phase, no need to distinguish between
            # "primary" and "secondary"
            self.phase_name = ""
            self.phase_prefactor = ""
        else:
            # add a space so that we can use "" or (e.g.) "primary " interchangeably
            # when naming variables
            self.phase_name = self.phase + " "
            self.phase_prefactor = self.phase.capitalize() + ": "


class ModelOptionsParameters(BaseParameters):
    """Base class for a group built for a set of battery model options."""

    _model_options: BatteryModelOptionsLike | None = None

    @property
    def options(self) -> BatteryModelOptionsLike:
        """The model options the group was built for."""
        options = self._model_options
        if options is None:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute 'options'"
            )
        return options

    @options.setter
    def options(self, extra_options: Mapping[str, Any] | None) -> None:
        self._set_options(extra_options)

    def _set_options(self, extra_options: Mapping[str, Any] | None) -> None:
        options = self._prepare_options(extra_options)
        if isinstance(options, BatteryModelOptionsLike):
            self._model_options = options
            self._options = options
        else:
            raise AttributeError(
                f"'{type(self).__name__}' options must provide the battery model "
                "options views"
            )

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        options = self._options
        if isinstance(options, BatteryModelOptionsLike):
            self._model_options = options


class ConditionalParameter(Generic[T]):
    """
    A parameter that only some model options define, such as a particle property,
    which a planar electrode does not have. Reading or deleting it when it is not set
    raises :class:`AttributeError`.

    The value is kept in the instance ``__dict__`` under the parameter's own name,
    so it pickles as a plain attribute.
    """

    name: str

    def __init__(self) -> None:
        self.name = ""

    def __set_name__(self, owner: type[object], name: str) -> None:
        self.name = name

    @overload
    def __get__(self, instance: None, owner: type | None = None) -> Self: ...

    @overload
    def __get__(self, instance: object, owner: type | None = None) -> T: ...

    def __get__(self, instance: object | None, owner: type | None = None) -> Self | T:
        if instance is None:
            return self
        try:
            # The instance dict holds values of any type; __set__ only stores a T
            return instance.__dict__[self.name]
        except KeyError:
            raise AttributeError(
                f"'{type(instance).__name__}' object has no attribute '{self.name}'"
            ) from None

    def __set__(self, instance: object, value: T) -> None:
        instance.__dict__[self.name] = value

    def __delete__(self, instance: object) -> None:
        try:
            del instance.__dict__[self.name]
        except KeyError:
            raise AttributeError(
                f"'{type(instance).__name__}' object has no attribute '{self.name}'"
            ) from None


class NullParameters:
    """
    Stands in for a particle phase that a domain does not have. Its volume fraction,
    capacity, lithium content and particle radius are zero.
    """

    epsilon_s: pybamm.Scalar
    Q_init: pybamm.Scalar
    n_Li_init: pybamm.Scalar
    Q_Li_init: pybamm.Scalar
    R_typ: pybamm.Scalar

    def __new__(cls) -> Self:
        # Legacy instances have no pickle state, so neither __init__ nor __setstate__ runs.
        phase = super().__new__(cls)
        phase.epsilon_s = pybamm.Scalar(0)
        phase.Q_init = pybamm.Scalar(0)
        phase.n_Li_init = pybamm.Scalar(0)
        phase.Q_Li_init = pybamm.Scalar(0)
        phase.R_typ = pybamm.Scalar(0)
        return phase

    def _set_parameters(self) -> None:
        """Do nothing, as the phase has no parameters."""
