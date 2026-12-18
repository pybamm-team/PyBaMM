#
# Settings class for PyBaMM
#
from __future__ import annotations

from typing import Literal, TypeAlias

# A smoothing parameter: "exact" for no smoothing, else a positive number
Smoothing: TypeAlias = Literal["exact"] | float
MinMaxMode: TypeAlias = Literal["exact", "soft", "smooth"]


class Settings:
    _debug_mode = False
    _simplify = True
    _min_max_mode: MinMaxMode = "exact"
    _min_max_smoothing: float = 10
    _heaviside_smoothing: Smoothing = "exact"
    _abs_smoothing: Smoothing = "exact"
    max_words_in_line = 4
    max_y_value = 1e5
    tolerances = {
        "D_e__c_e": 10,  # dimensional
        "kappa_e__c_e": 10,  # dimensional
        "chi__c_e": 1e-2,  # dimensionless
        "D__c_s": 1e-10,  # dimensionless
        "U__c_s": 1e-10,  # dimensionless
        "sigma__c_s": 1e-10,  # dimensionless
        "j0__c_e": 0,  # dimensionless
        "j0__c_s": 0,  # dimensionless
        "j0__c_Li": 0,  # dimensionless
        "ciet__c": 1e-8,  # dimensionless
        "macinnes__c_e": 1e-15,  # dimensionless
        # Regularisation functions
        "reg_arcsinh2": 1e-16,
        "reg_power": 1e-3,
    }

    @property
    def debug_mode(self) -> bool:
        return self._debug_mode

    @debug_mode.setter
    def debug_mode(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(f"{value} must be of type bool")
        self._debug_mode = value

    @property
    def simplify(self) -> bool:
        return self._simplify

    @simplify.setter
    def simplify(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError(f"{value} must be of type bool")
        self._simplify = value

    def set_smoothing_parameters(self, k: Smoothing) -> None:
        """Helper function to set all smoothing parameters"""
        if k == "exact":
            self.min_max_mode = "exact"
        else:
            self.min_max_smoothing = k
            self.min_max_mode = "soft"
        self.heaviside_smoothing = k
        self.abs_smoothing = k

    @staticmethod
    def check_k(k: Smoothing) -> None:
        if k != "exact" and k <= 0:
            raise ValueError(
                "Smoothing parameter must be 'exact' or a strictly positive number"
            )

    @property
    def min_max_mode(self) -> MinMaxMode:
        return self._min_max_mode

    @min_max_mode.setter
    def min_max_mode(self, mode: MinMaxMode) -> None:
        if mode not in ["exact", "soft", "smooth"]:
            raise ValueError("Smoothing mode must be 'exact', 'soft', or 'smooth'")
        self._min_max_mode = mode

    @property
    def min_max_smoothing(self) -> float:
        return self._min_max_smoothing

    @min_max_smoothing.setter
    def min_max_smoothing(self, k: float) -> None:
        if self._min_max_mode == "soft" and k <= 0:
            raise ValueError("Smoothing parameter must be a strictly positive number")
        if self._min_max_mode == "smooth" and k < 1:
            raise ValueError("Smoothing parameter must be greater than 1")
        self._min_max_smoothing = k

    @property
    def heaviside_smoothing(self) -> Smoothing:
        return self._heaviside_smoothing

    @heaviside_smoothing.setter
    def heaviside_smoothing(self, k: Smoothing) -> None:
        self.check_k(k)
        self._heaviside_smoothing = k

    @property
    def abs_smoothing(self) -> Smoothing:
        return self._abs_smoothing

    @abs_smoothing.setter
    def abs_smoothing(self, k: Smoothing) -> None:
        self.check_k(k)
        self._abs_smoothing = k


settings = Settings()
