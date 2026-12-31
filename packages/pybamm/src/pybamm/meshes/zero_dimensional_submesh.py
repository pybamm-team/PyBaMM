#
# Zero dimensional submesh
#
from __future__ import annotations

from typing import Any, Self

import numpy as np
import numpy.typing as npt

import pybamm
from pybamm.geometry.geometry import spatial_limits
from pybamm.type_definitions import DomainGeometry, SubMeshPointCounts

from .meshes import SubMesh


class SubMesh0D(SubMesh):
    """
    0D submesh class.
    Contains the position of the node.

    Parameters
    ----------
    position : dict
        A dictionary that contains the position of the 0D submesh (a single point)
        in space
    npts : dict, optional
        Number of points to be used. Included for compatibility with other meshes,
        but ignored by this mesh class
    """

    # Older pickles have no stored dimension.
    _dimension: int | None = 0

    def __init__(
        self,
        position: DomainGeometry,
        npts: SubMeshPointCounts = None,
    ) -> None:
        # Remove tabs
        position.pop("tabs", None)

        # check that only one variable passed in
        if len(position) != 1:
            raise pybamm.GeometryError("position should only contain a single variable")

        # extract the position
        variable, entry = next(iter(position.items()))
        spatial_position = spatial_limits(variable, entry)["position"]
        self.nodes: npt.NDArray[np.float64] = np.array([spatial_position])
        self.edges: npt.NDArray[np.float64] = np.array([spatial_position])
        self.coord_sys: str | None = None
        self.npts: int = 1

    @classmethod
    def _from_json(cls, snippet: dict[str, Any]) -> Self:
        instance = cls.__new__(cls)

        instance.nodes = np.array(snippet["spatial_position"])
        instance.edges = np.array(snippet["spatial_position"])
        instance.coord_sys = None
        instance.npts = 1

        return instance

    def add_ghost_meshes(self) -> None:
        # No ghost meshes to be added to this class
        pass

    def to_json(self) -> dict[str, Any]:
        json_dict = {
            "spatial_position": self.nodes.tolist(),
        }
        return json_dict
