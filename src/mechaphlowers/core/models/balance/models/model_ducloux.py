# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0


from __future__ import annotations

import logging
from copy import copy
from typing import Type

import numpy as np
import pandas as pd
from numpy import typing as npt

from mechaphlowers.config import options
from mechaphlowers.core.models.balance.interfaces import (
    IBalanceModel,
    IModelForSolver,
)
from mechaphlowers.core.models.balance.models.utils_model_ducloux import (
    Masks,
    VectorProjection,
)
from mechaphlowers.core.models.balance.solvers.balance_solver import (
    BalanceSolver,
)
from mechaphlowers.core.models.balance.solvers.find_parameter_solver import (
    FindParamModel,
    FindParamSolverForLoop,
    IFindParamSolver,
)
from mechaphlowers.core.models.balance.span_loads import SpanLoads
from mechaphlowers.core.models.cable.deformation import (
    DeformationRte,
    IDeformation,
    deformation_model_builder,
)
from mechaphlowers.core.models.cable.deformation_laws import (
    DeformationState,
    IStressStrainLaw,
)
from mechaphlowers.core.models.cable.span import CatenarySpan, ISpan
from mechaphlowers.core.models.external_loads import CableLoads
from mechaphlowers.entities.arrays import CableArray, SectionArray
from mechaphlowers.entities.core import VhlResult
from mechaphlowers.numeric.cubic_interface import ICubicSolver
from mechaphlowers.utils import arr

logger = logging.getLogger(__name__)


def _build_cubic_solver() -> ICubicSolver:
    """Instantiate the cubic solver selected in ``options.solver.cubic_solver``."""
    name = options.solver.cubic_solver
    if name == "eigval_batch":
        from mechaphlowers.numeric.eigval_batch_lapack import EigvalBatchSolver

        return EigvalBatchSolver()
    if name == "cardano":
        from mechaphlowers.numeric.cubic import CardanoSolver

        return CardanoSolver()
    if name == "analytical_real":
        from mechaphlowers.numeric.analytical_cubic import AnalyticalRealSolver

        return AnalyticalRealSolver()
    raise ValueError(
        f"Unknown cubic_solver {name!r}. "
        "Expected 'eigval_batch', 'cardano', or 'analytical_real'."
    )


_cubic_solver: ICubicSolver = _build_cubic_solver()


class BalanceModel(IBalanceModel):
    """Model for solving the balance of the chains.
    Used by the BalanceSolver class in order to solve adjustement and change state cases.

    """

    def __init__(
        self,
        sagging_temperature: np.ndarray,
        parameter: np.ndarray,
        section_array: SectionArray,
        cable_array: CableArray,
        span_model: ISpan,
        deformation_model: IDeformation,
        cable_loads: CableLoads,
        span_loads: SpanLoads,
        find_param_solver_type: Type[
            IFindParamSolver
        ] = FindParamSolverForLoop,
    ) -> None:
        # temperature and parameter size n-1 here
        self.current_temperature = sagging_temperature
        self.parameter_init = parameter
        self.section_array = section_array
        self.find_param_solver_type = find_param_solver_type

        self.reset(
            cable_array,
            span_model,
            deformation_model,
            cable_loads,
            span_loads,
            full=True,
        )
        self.nodes: Nodes

    def reset(
        self,
        cable_array: CableArray,
        span_model: ISpan,
        deformation_model: IDeformation,
        cable_loads: CableLoads,
        span_loads: SpanLoads,
        full: bool = False,
    ) -> None:
        """set or reset the model.

        For full=True, all attributes are re-initialized, including cable data and nodes.
        Else, only models references are updated. It is useful for loads update for examples.

        Args:
            cable_array (CableArray): cable data
            span_model (ISpan): span model
            deformation_model (IDeformation): deformation model
            cable_loads (CableLoads): cable loads
            full (bool, optional): whether to re-initialize all attributes or only models references. Defaults to False.
        """

        # declaration of attributes
        self.a: np.ndarray
        self.b: np.ndarray
        self.Th: np.ndarray
        self.Tv_d: np.ndarray
        self.Tv_g: np.ndarray

        self._adjustment: bool = True

        # if full is True:
        self.parameter = self.parameter_init
        self.initialize_cable(cable_array)

        self.nodes = nodes_builder(self.section_array, span_loads)

        self.initialize_models_references(
            span_model, deformation_model, cable_loads, span_loads, full=full
        )

        # TODO: during adjustment computation, perhaps set cable_temperature = 0
        # temperature here is tuning temperature / only in the real span part
        # there is another temperature : change state

        self.initialize_loadmodel()
        self.initialize_solvers()
        self.initialize_state()
        # Invalidate memoized merge indices: they depend on the load layout
        # (nodes were rebuilt above) and must be recomputed on next use.
        self._invalidate_merge_cache()

    def _invalidate_merge_cache(self) -> None:
        """Drop the memoized merge indices used by merge_loads_to_span_model.

        They depend on the load layout (``nodes.has_load_on_span``) and become
        stale whenever that layout changes (reset, or memento restore). They
        must be recomputed lazily on the next merge call.
        """
        for attr in (
            "_merge_normal_idx",
            "_merge_left_idx",
            "_merge_right_idx",
            "_merge_not_load_mask",
            "_merge_n_total",
            "_merge_span_index",
            "_merge_span_type",
        ):
            if hasattr(self, attr):
                delattr(self, attr)

    def initialize_state(self):
        """Initialize the state of the model. Mainly used as a preprocess before a computation."""
        self.update()
        self.nodes.compute_dx_dy_dz()
        self.nodes.vector_projection.set_tensions(
            self.Th, self.Tv_d, self.Tv_g
        )
        self.nodes.compute_moment()

    def initialize_models_references(
        self,
        span_model: ISpan,
        deformation_model: IDeformation,
        cable_loads: CableLoads,
        span_loads: SpanLoads,
        full: bool = False,
    ):
        """Initialize or reset models references. Special behavior for nodes_span_model if full is False to avoid breaking references.

        Args:
            span_model (ISpan): span model
            deformation_model (IDeformation): deformation model
            cable_loads (CableLoads): cable loads
            full (bool, optional): whether to re-initialize all attributes or only models references. Defaults to False.
        """
        self.span_model = span_model
        if full is True:
            self.nodes_span_model = copy(self.span_model)
        else:
            self.nodes_span_model.mirror(self.span_model)
        self.deformation_model = deformation_model
        self.cable_loads = cable_loads
        self.span_loads = span_loads

    def initialize_loadmodel(self) -> None:
        """Initialize LoadModel object used in change_state case with loads."""
        self.load_model = LoadModel(
            self.cable_array,
            self.nodes.load_weight[self.nodes.has_load_on_span],
            self.nodes.load_position[self.nodes.has_load_on_span],
            arr.decr(self.span_model.span_length)[self.nodes.has_load_on_span],
            arr.decr(self.span_model.elevation_difference)[
                self.nodes.has_load_on_span
            ],
            self.k_load[self.nodes.has_load_on_span],
            self.current_temperature[self.nodes.has_load_on_span],
            self.parameter[self.nodes.has_load_on_span],
            self.nodes.bundle_number,
            deformation_model_type=type(self.deformation_model),
            deformation_law=self.deformation_model.law,
            deformation_state=self.load_spans_deformation_state(),
        )

    def initialize_cable(self, cable_array):
        """Configure cable data from cable_array by copying attributes to local. Mainly used during full reset."""
        self.cable_array = cable_array
        # TODO: temporary solution to manage cable data, must find a better way to do this
        self.cable_section = np.float64(self.cable_array.data.section.iloc[0])
        self.diameter = np.float64(self.cable_array.data.diameter.iloc[0])
        self.linear_weight = np.float64(
            self.cable_array.data.linear_weight.iloc[0]
        )
        self.young_modulus = np.float64(
            self.cable_array.data.young_modulus.iloc[0]
        )
        self.dilatation_coefficient = np.float64(
            self.cable_array.data.dilatation_coefficient.iloc[0]
        )
        self.temperature_reference = np.float64(
            self.cable_array.data.temperature_reference.iloc[0]
        )

    def initialize_solvers(self):
        """initialize_solvers initializes the solvers used in the model."""

        self.find_param_model = FindParamModel(
            self.span_model, self.deformation_model
        )
        self.find_param_solver = self.find_param_solver_type(
            self.find_param_model
        )
        self.load_solver = BalanceSolver(
            **options.solver.balance_solver_load_params
        )

    @property
    def adjustment(self) -> bool:
        """Boolean property indicating if the model is in adjustment mode or change state mode."""
        return self._adjustment

    @adjustment.setter
    def adjustment(self, value: bool) -> None:
        self._adjustment = value

    def chain_displacement(self) -> np.ndarray:
        """Get the displacement vector of the chains.

        Format: [[x0, y0, z0], [x1, y1, z1],...]
        """
        return self.nodes.dxdydz.T

    def get_dxdydz(self) -> np.ndarray:
        """Get the dxdydz vector of the nodes.

        dxdydz and chain_displacement are the transpose of each other

        Format: [[x0, x1, x2,...], [y0, y1, y2,...], [z0, z1, z2,...]]
        """
        return self.nodes.dxdydz

    @property
    def attachment_altitude_after_solve(self) -> np.ndarray:
        """Attachment altitude after considering chain displacement.

        Format: [z0, z1, z2,...]
        """
        return self.nodes.z

    @property
    def k_load(self) -> np.ndarray:
        # TODO: fix length array issues with mechaphlowers
        """Load coefficient, taking into account wind and ice.
        Last value removed because it is a NaN.
        """
        return arr.decr(self.cable_loads.load_coefficient)

    @property
    def alpha(self) -> np.ndarray:
        beta = self.beta
        return (
            -np.acos(
                self.a / (self.a**2 + self.b**2 * np.sin(beta) ** 2) ** 0.5
            )
            * np.sign(beta)
            * np.sign(self.b)
        )

    @property
    def beta(self) -> np.ndarray:
        """Angle between the cable plane and the vertical plane, created because of wind, in radians.
        Remove last value for consistency between this and mechaphlowers

        mechaphlowers: `beta = [beta0, beta1, beta2, nan]`

        Here: `beta = [beta0, beta1, beta2]` because the last value refers to the last support (no span related to this support)
        """
        # TODO: check why sign different from what already exists in CableLoads
        return -arr.decr(self.cable_loads.load_angle)

    def update_L_ref(self) -> np.ndarray:
        """Update the reference length L_ref, after an adjustment computation.

        Returns:
            np.ndarray: unstressed length, with reference temperature at 0°C.
        """
        self.span_model.compute_values()

        self.deformation_model.tension_mean = self.span_model.T_mean()
        self.deformation_model.cable_length = self.span_model.L
        self.deformation_model.current_temperature = arr.incr(
            self.current_temperature
        )

        L_0 = arr.decr(self.deformation_model.L_0())
        self.L_ref = L_0
        return L_0

    @property
    def a_prime(self) -> np.ndarray:
        """Span length after wind angle into taking account"""
        return (self.a**2 + self.b**2 * np.sin(self.beta) ** 2) ** 0.5

    @property
    def b_prime(self) -> np.ndarray:
        """Elevation difference after wind angle into taking account"""
        return self.b * np.cos(self.beta)

    def compute_Th_and_extremum(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run FindParamSolver to compute parameter, and then compute Th, x_m and x_n.
        Used only in change_state case.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Th, x_m, x_n, parameter
        """
        # First run approx_parameter to have a closer first value of the parameter. This uses the parabola model.
        parameter_parabola = approx_parameter(
            self.a_prime,
            self.b_prime,
            self.L_ref,
            self.k_load,
            self.cable_section,
            self.linear_weight,
            self.deformation_model.law.young_modulus_equivalent,
            self.deformation_model.law.dilatation_coefficient_equivalent,
            self.current_temperature,
        )
        parameter_parabola = arr.incr(parameter_parabola)
        self.find_param_model.set_attributes(
            initial_parameter=parameter_parabola,
            L_ref=arr.incr(self.L_ref),
        )

        parameter = self.find_param_solver.find_parameter()

        self.span_model.set_parameter(parameter)
        Th = arr.decr(self.span_model.T_h())
        x_m = arr.decr(self.span_model.x_m)
        x_n = arr.decr(self.span_model.x_n)
        return Th, x_m, x_n, arr.decr(parameter)

    def update_tensions(self) -> np.ndarray:
        """Compute values of `Th`, `Tv_d` and `Tv_g`.

        There are three cases:

        - adjustment: simple computation

        - change state without loads: run FindParamSolver once

        - change state with loads: solve LoadModel
        """
        # Case: adjustment
        if self._adjustment:
            Th = arr.decr(self.span_model.T_h())
            x_m = arr.decr(self.span_model.compute_x_m())
            x_n = arr.decr(self.span_model.compute_x_n())

        # Case: change state + no load:
        else:
            Th, x_m, x_n, parameter = self.compute_Th_and_extremum()

            # Case: change state + with load
            if not self._adjustment and self.nodes.has_load_on_span.any():
                self.x_i = self.nodes.load_position * self.a_prime
                # TODO: Don't know why adding x_m is needed
                z_i_m = self.span_model.z_one_point(arr.incr(self.x_i + x_m))
                z_m = self.span_model.z_one_point(arr.incr(x_m))
                self.z_i = arr.decr(z_i_m - z_m)

                self.solve_xi_zi_loads()

                # Left Th and right Th are equal because balance just got solved (same for parameter)
                parameter[self.nodes.has_load_on_span] = (
                    self.load_model.span_model_left.parameter
                )
                Th[self.nodes.has_load_on_span] = (
                    self.load_model.span_model_left.T_h()
                )
                x_m[self.nodes.has_load_on_span] = (
                    self.load_model.span_model_left.x_m
                )
                x_n[self.nodes.has_load_on_span] = (
                    self.load_model.span_model_right.x_n
                )

            self.parameter = parameter
            self.span_model.set_parameter(arr.incr(parameter))

        self.Tv_g = arr.decr(self.span_model.T_v(arr.incr(x_m)))
        self.Tv_d = -arr.decr(self.span_model.T_v(arr.incr(x_n)))
        self.Th = Th
        self.update_projections()

        return Th

    def solve_xi_zi_loads(self) -> None:
        """Run solver to compute the position of the loads on the span.
        Also update the semi-span models in LoadModel: attributes span_model_left and span_model_right.
        They could be used for graphs.
        Only used in change_state case with loads.
        """
        self.load_model.set_all(
            self.L_ref[self.nodes.has_load_on_span],
            self.x_i[self.nodes.has_load_on_span],
            self.z_i[self.nodes.has_load_on_span],
            self.a_prime[self.nodes.has_load_on_span],
            self.b_prime[self.nodes.has_load_on_span],
            self.k_load[self.nodes.has_load_on_span],
            self.current_temperature[self.nodes.has_load_on_span],
            deformation_state=self.load_spans_deformation_state(),
        )

        self.load_solver.solve(self.load_model)

    def load_spans_deformation_state(self) -> DeformationState:
        """Deformation state of the spans with loads, duplicated for the left and right
        semi-spans of [`LoadModel`][mechaphlowers.core.models.balance.models.model_ducloux.LoadModel]:
        both semi-spans share the history of their span."""
        source = self.deformation_model.state
        mask = self.nodes.has_load_on_span
        cache = getattr(self, "_load_state_cache", None)
        if (
            cache is not None
            and cache[0] is source
            and np.array_equal(cache[1], mask)
        ):
            return cache[2]
        state = source.select(np.concatenate((mask, [False])))
        state = DeformationState.concatenate([state, state])
        self._load_state_cache = (source, mask.copy(), state)
        return state

    def loaded_deformation_state(self) -> DeformationState:
        """Deformation state after the current solved situation (ratchet): history is raised
        where the current strain exceeds it. For spans with loads, the maximum of the two
        semi-spans is used. The deformation state of the models is not modified.

        Returns:
            DeformationState: new state, same size as `deformation_model.state`.
        """
        self.deformation_model.tension_mean = self.span_model.T_mean()
        self.deformation_model.cable_length = self.span_model.L
        state = self.deformation_model.updated_state()
        has_load = self.nodes.has_load_on_span
        if self._adjustment or not has_load.any() or state.max_strain is None:
            return state
        load_model = self.load_model
        load_model._span_combined.set_parameter(
            np.concatenate(
                [
                    load_model.span_model_left.parameter,
                    load_model.span_model_right.parameter,
                ]
            )
        )
        load_deformation = load_model._deformation_combined
        load_deformation.tension_mean = load_model._span_combined.T_mean()
        halves = load_deformation.updated_state().max_strain
        assert halves is not None
        n_loads = int(has_load.sum())
        max_strain = state.max_strain.copy()
        max_strain[:, np.flatnonzero(has_load)] = np.fmax(
            halves[:, :n_loads], halves[:, n_loads:]
        )
        return DeformationState(max_strain)

    def update_projections(self) -> None:
        """update attributes of VectorProjection in order to compute with correct values"""
        alpha = self.alpha
        beta = self.beta

        self.compute_inter()
        self.nodes.vector_projection.set_all(
            self.Th,
            self.Tv_d,
            self.Tv_g,
            alpha,
            beta,
            self.proj_angle,
        )

    def compute_inter(self) -> None:
        # TODO: understand this and write docstring
        # warning: counting from right to left
        proj_d_i = self.nodes.proj_d
        proj_diff = self.nodes.proj_g[:, 1:] - proj_d_i[:, :-1]
        # x: initial input to calculate span_length
        self.inter1: np.ndarray = self.nodes.span_length + proj_diff[0]
        self.inter2: np.ndarray = proj_diff[1]
        self.proj_angle: np.ndarray = np.atan2(self.inter2, self.inter1)

    def update_span(self) -> None:
        """Update span lengths and elevation differences in the span model.
        Those values may change because of chain position changing between iterations."""
        # warning for dev : we dont use the first element of span vectors for the moment
        z = self.nodes.z

        self.compute_inter()

        self.a = (self.inter1**2 + self.inter2**2) ** 0.5
        self.b = z[1:] - z[:-1]
        # TODO: fix array lengths?
        self.span_model.set_lengths(
            arr.incr(self.a_prime), arr.incr(self.b_prime)
        )

    def objective_function(self) -> np.ndarray:
        """Objective foncton to minimize: moments at the nodes.
        The balance position is found when every moment is equal to zero.

        Returns:
            np.ndarray: moments at the nodes. The format of the output is: `[Mx0, My0, Mx1, My1,...]`"""
        # Need to run update() before this method if necessary
        self.nodes.compute_moment()

        n = len(self.nodes.Mx)
        out = np.empty(2 * n)
        out[0::2] = self.nodes.Mx
        out[1::2] = self.nodes.My
        return out

    @property
    def state_vector(self) -> np.ndarray:
        """State vector: displacements of chains that matters.
        For suspension, `dx` and `dy` are the variables. For anchors, they are `dz` and `dy`.

        Returns:
            np.ndarray: state vector. Format is `[dz_0, dy_0, dx_1, dy_1, ... , dz_n, dy_n]`
        """
        return self.nodes.state_vector

    @state_vector.setter
    def state_vector(self, value: np.ndarray) -> None:
        self.nodes.state_vector = value

    @property
    def jacobian_half_bandwidth(self) -> int:
        """State and objective have 2 entries per node: `[.., dx_i|dz_i, dy_i, ..]`
        and `[.., Mx_i, My_i, ..]`. The moments at node i only depend on the two
        spans adjacent to node i, hence on nodes i-1, i and i+1: row 2i+k depends
        on columns 2(i-1) to 2(i+1)+1, so |row - col| <= 3.
        Value read from `options.solver.acceleration.banded_jacobian.node_band_size`."""
        return options.solver.acceleration.banded_jacobian.node_band_size

    def update(self) -> None:
        # for the init only, update_span() needs to be call before update_tensions()
        # for other cases, order does not seem to matter
        self.update_span()
        self.update_tensions()

    # For the following vhl methods, the Fz and Fy components are reversed:
    # the z axis is reversed (downwards) for users wanting vhl results
    # the y axis is also reversed: toward oneself (right of the line)

    def vhl_under_chain(self) -> VhlResult:
        Fx, Fy, Fz = self.nodes.vector_projection.force_cable()
        vhl_result = np.array([Fz + self.nodes.signed_counterweight, Fy, Fx])
        return VhlResult(vhl_result, "N", change_frame=True)

    def vhl_under_chain_left(self) -> VhlResult:
        """Get the VHL efforts under chain: without considering insulator_weight.

        VHL at the left of the support.

        Format: [[V0, H0, L0], [V1, H1, L1], ...]

        Returns:
            VhlResult: VhlResult object
        """
        Fx, Fy, Fz = self.nodes.vector_projection.force_cable_left()
        vhl_result = np.array([Fz + self.nodes.signed_counterweight, Fy, Fx])
        return VhlResult(vhl_result, "N", change_frame=True)

    def vhl_under_chain_right(self) -> VhlResult:
        """Get the VHL efforts under chain: without considering insulator_weight.

        VHL at the right of the support.

        Format: [[V0, H0, L0], [V1, H1, L1], ...]

        Returns:
            VhlResult: VhlResult object
        """
        Fx, Fy, Fz = self.nodes.vector_projection.force_cable_right()
        vhl_result = np.array([Fz + self.nodes.signed_counterweight, Fy, Fx])
        return VhlResult(vhl_result, "N", change_frame=True)

    def vhl_under_console(self) -> VhlResult:
        Fx, Fy, Fz = self.nodes.vector_projection.force_cable()
        Fz_with_weights = (
            Fz
            + self.nodes.signed_insulator_weight
            + self.nodes.signed_counterweight
        )
        vhl_result = np.array([Fz_with_weights, Fy, Fx])
        return VhlResult(vhl_result, "N", change_frame=True)

    @property
    def has_loads(self) -> bool:
        return self.nodes.has_load_on_span.any()

    def update_nodes_span_model(self) -> None:
        """update_nodes_span_model updates nodes_span_model.

        It integrates the nodes models left and right inside the span model creating new virtual nodes.
        """
        # If no loads, only update with data from self.span_model
        if not self.has_loads:
            self.nodes_span_model.mirror(self.span_model)
        else:
            return self.merge_loads_to_span_model()

    def merge_loads_to_span_model(self):
        """Fetch load_model and give it to nodes_span_model, splitting spans into two, if they contains a load."""
        if not hasattr(self, "_merge_normal_idx"):
            self._precompute_merge_indices()

        normal_idx = self._merge_normal_idx
        left_idx = self._merge_left_idx
        right_idx = self._merge_right_idx
        not_load_mask = self._merge_not_load_mask

        def build_merged(original, left_values, right_values):
            result = np.empty(self._merge_n_total, dtype=original.dtype)
            result[normal_idx] = original[not_load_mask]
            result[left_idx] = left_values
            result[right_idx] = right_values
            return result

        self.nodes_span_model.parameter = build_merged(
            self.span_model.parameter,
            self.load_model.span_model_left.parameter,
            self.load_model.span_model_right.parameter,
        )
        self.nodes_span_model.span_length = build_merged(
            self.span_model.span_length,
            self.load_model.span_model_left.span_length,
            self.load_model.span_model_right.span_length,
        )
        self.nodes_span_model.elevation_difference = build_merged(
            self.span_model.elevation_difference,
            self.load_model.span_model_left.elevation_difference,
            self.load_model.span_model_right.elevation_difference,
        )
        self.nodes_span_model.span_index = self._merge_span_index
        self.nodes_span_model.span_type = self._merge_span_type

    def _precompute_merge_indices(self):
        """Pre-compute index maps for merge_loads_to_span_model.

        Called once, then reused on every subsequent merge call.
        Replaces the repeated np.insert + copy allocations with
        direct index assignment into pre-sized arrays.
        """
        bool_mask = np.concatenate((self.nodes.has_load_on_span, [False]))
        not_load_mask = ~bool_mask
        self._merge_not_load_mask = not_load_mask

        n_original = len(bool_mask)
        n_total = n_original + np.count_nonzero(bool_mask)
        self._merge_n_total = n_total

        # Each original position maps to 1 slot (normal) or
        # 2 slots (left + right) in the expanded array.
        expanded_pos = np.cumsum(np.where(bool_mask, 2, 1)) - 1
        self._merge_right_idx = expanded_pos[bool_mask]
        self._merge_left_idx = self._merge_right_idx - 1
        self._merge_normal_idx = expanded_pos[not_load_mask]

        # span_index and span_type are constant across calls
        np_arange = np.arange(n_original)
        span_index = np.empty(n_total, dtype=np_arange.dtype)
        span_index[self._merge_normal_idx] = np_arange[not_load_mask]
        span_index[self._merge_left_idx] = np_arange[bool_mask]
        span_index[self._merge_right_idx] = np_arange[bool_mask]
        self._merge_span_index = span_index

        span_type = np.zeros(n_total, dtype=np.float64)
        span_type[self._merge_left_idx] = 1
        span_type[self._merge_right_idx] = 2
        self._merge_span_type = span_type

    def sync_after_memento_restore(
        self, span_model_to_mirror: ISpan, dxdydz: np.ndarray
    ):
        # The restored memento may carry a different load layout than the one
        # for which the merge indices were last computed. Invalidate the cache
        # so merge_loads_to_span_model rebuilds it for the restored layout.
        self._invalidate_merge_cache()
        self.nodes.dxdydz[:] = dxdydz
        self.nodes_span_model.mirror(span_model_to_mirror)
        self.nodes.compute_dx_dy_dz()
        self.nodes.vector_projection.set_tensions(
            self.Th,
            self.Tv_d,
            self.Tv_g,
        )
        self.update_tensions()
        self.nodes.compute_moment()

    def dict_to_store(self) -> dict:
        return {
            "dx": self.nodes.dx,
            "dy": self.nodes.dy,
            "dz": self.nodes.dz,
        }

    def __repr__(self) -> str:
        data = {
            'parameter': self.parameter,
            'cable_temperature': self.current_temperature,
            'Th': self.Th,
            'Tv_d': self.Tv_d,
            'Tv_g': self.Tv_g,
        }
        out = pd.DataFrame(data)

        return str(out)

    def __str__(self) -> str:
        return self.__repr__()


def approx_parameter(
    a: np.ndarray,
    b: np.ndarray,
    L0: np.ndarray,
    k_load: np.ndarray,
    cable_section: np.float64,
    linear_weight: np.float64,
    young_modulus: np.float64,
    dilatation_coefficient: np.float64,
    cable_temperature: np.ndarray,
) -> np.ndarray:
    """Computes an approximation of the parameter using the parabola model.
    The solution is found by resolving a cubic equation, using the Cardano method.

    Args:
        a (np.ndarray): span length
        b (np.ndarray): elevation difference
        L0 (np.ndarray): unstressed length of cable
        k_load (np.ndarray): load coefficient
        cable_section (np.float64): area of the section of the cable
        linear_weight (np.float64): linear weight of the cable
        young_modulus (np.float64): young modulus of the cable
        dilatation_coefficient (np.float64): dilatation coefficient of the cable
        cable_temperature (np.ndarray): cable current temperature

    Returns:
        np.ndarray: approximated values of the parameter using the parabola model
    """
    # TODO: mathematical documentation
    circle_chord = (a**2 + b**2) ** 0.5

    factor = linear_weight * k_load / young_modulus / cable_section

    p3 = factor * L0
    p2 = L0 - circle_chord + dilatation_coefficient * cable_temperature * L0
    p1 = 0 * L0
    p0 = -(a**4) / 24 / circle_chord

    # we have to do p3 * x**3 + p2 * x**2 + p1 * x + p0 = 0
    # p = p3 | p2 | p1 | p0
    p = np.vstack((p3, p2, p1, p0)).T
    roots = _cubic_solver.solve(p)
    return roots.real


class Nodes:
    def __init__(
        self,
        insulator_length: np.ndarray,
        insulator_weight: np.ndarray,
        crossarm_length: np.ndarray,
        line_angle: np.ndarray,
        initial_attach_alt: np.ndarray,
        span_length: np.ndarray,
        # load and load_position must of length nb_supports - 1
        load_weight: np.ndarray,
        load_position: np.ndarray,
        counterweight: np.ndarray,
        v_chain: npt.NDArray[np.bool],
        bundle_number: int,  # np.ndarray?
    ):
        # TODO: docstring of this whole class

        nodes_type = [
            "anchor_first"
            if i == 0
            else "anchor_last"
            if i == len(insulator_weight) - 1
            else "suspension"
            for i in range(len(insulator_weight))
        ]
        self.masks = Masks(nodes_type, insulator_length, v_chain)
        self.init_coordinates(initial_attach_alt, insulator_length)

        self.insulator_length = insulator_length
        # insulator_weight is absolute value. Add a negative sign because weight is downwards
        self.signed_insulator_weight = -insulator_weight
        # arm length: positive length means further from observer
        self.crossarm_length = crossarm_length
        # line_angle: anti clockwise
        self.line_angle = line_angle
        self.span_length = span_length

        self.load_weight = load_weight
        self.load_position = load_position
        self.has_load_on_span = np.logical_and(
            load_weight != 0, load_position != 0
        )
        self.signed_counterweight = -counterweight
        self.bundle_number = bundle_number
        self.vector_projection = VectorProjection(
            self.line_angle, self.bundle_number
        )

    @property
    def dx(self) -> np.ndarray:
        return self.dxdydz[0]

    @dx.setter
    def dx(self, value: np.ndarray) -> None:
        self.dxdydz[0] = value

    @property
    def dy(self) -> np.ndarray:
        return self.dxdydz[1]

    @dy.setter
    def dy(self, value: np.ndarray) -> None:
        self.dxdydz[1] = value

    @property
    def dz(self) -> np.ndarray:
        return self.dxdydz[2]

    @dz.setter
    def dz(self, value: np.ndarray) -> None:
        self.dxdydz[2] = value

    def __len__(self):
        return len(self.insulator_length)

    @property
    def z(self) -> np.ndarray:
        """This property returns the altitude of the end the chain.  $z = z_arm + dz$"""
        return self.z_arm + self.dz

    @property
    def proj_g(self) -> np.ndarray:
        arm_length = self.crossarm_length
        gamma = self.line_angle
        proj_s_axis = -(arm_length + self.dy) * np.sin(gamma / 2) + (
            self.dx
        ) * np.cos(gamma / 2)
        proj_t_axis = (arm_length + self.dy) * np.cos(gamma / 2) + (
            self.dx
        ) * np.sin(gamma / 2)

        return np.array([proj_s_axis, proj_t_axis])

    @property
    def proj_d(self) -> np.ndarray:
        arm_length = self.crossarm_length
        gamma = self.line_angle
        proj_s_axis = (arm_length + self.dy) * np.sin(gamma / 2) + (
            self.dx
        ) * np.cos(gamma / 2)
        proj_t_axis = (arm_length + self.dy) * np.cos(gamma / 2) - (
            self.dx
        ) * np.sin(gamma / 2)

        return np.array([proj_s_axis, proj_t_axis])

    @property
    def state_vector(self) -> np.ndarray:
        """Getter for state_vector, using self.dxdydz

        Format of state_vector : [dz_0, dy_0, dx_1, dy_1, ... , dz_n, dy_n]

        Format of self.dxdydz: [[dx0, dx1,...], [dy0, dy1,...], [dz0, dz1,...]]

        Returns:
            np.ndarray: state_vector, used by the solver.
        """

        # get lines dx and dy, for suspension supports
        # dxdy = [[dx1, dx2, dx3,...], [dy1, dy2, dy3,...]]
        dxdy = self.dxdydz[[0, 1]][:, self.masks.is_suspension]
        # get lines dz and dy, for anchor supports
        # dzdy = [[dz1, dz2, dz3,...], [dy1, dy2, dy3,...]]
        dzdy = self.dxdydz[[2, 1]][:, self.masks.is_anchor]
        return np.vstack([dzdy[:, 0], dxdy.T, dzdy[:, 1]]).flatten()

    @state_vector.setter
    def state_vector(self, state_vector: np.ndarray):
        """Setter for state_vector.

        Recalculate and update dx, dy, dz.

        Args:
            state_vector (np.ndarray): Format: [dz_0, dy_0, dx_1, dy_1, ... , dz_n, dy_n]
        """
        # [dz_0, dx_1, dx2, ..., dz_n]
        dzdxdz = state_vector[::2]
        dy = state_vector[1::2]

        is_sus = self.masks.is_suspension
        is_anchor = self.masks.is_anchor
        self.dy = dy
        # Get dx for suspensions and dz for anchors
        self.dx[is_sus] = dzdxdz[is_sus]
        self.dz[is_anchor] = dzdxdz[is_anchor]
        self.compute_dx_dy_dz()

    def init_coordinates(
        self, initial_attach_alt: np.ndarray, insulator_length: np.ndarray
    ) -> None:
        """Init self.z_arm (altitude of the arm) and self.dxdydz (array of coordinates of the chain).

        z_arm is a constant used for getting the z coordinates of the attachment.

        dxdydz is a variable storing the coordinates of the chain.

        Args:
            initial_attach_alt (np.ndarray): array of the initial altitude of the attachments (data from SectionArray)
        """
        z_suspension_chain = np.zeros_like(initial_attach_alt)
        is_sus = self.masks.is_suspension
        z_suspension_chain[is_sus] = -insulator_length[is_sus]
        self.z_arm = initial_attach_alt - z_suspension_chain

        # dx, dy, dz are the distances between the attachment point and the arm, including the chain
        # format: [[x0, x1, ...], [y0, y1, ...], [z0, z1, ...]]
        self.dxdydz = np.zeros((3, len(initial_attach_alt)), dtype=np.float64)

    def compute_dx_dy_dz(self) -> None:
        """Update dx and dz according to insulator_length and the other displacement, using Pytagoras.

        For anchor chains: update dx

        For suspension chains: update dz
        """
        self.dx, self.dz = self.masks.compute_dx_dy_dz(
            self.dx, self.dy, self.dz
        )

    def __copy__(self) -> Nodes:
        new = object.__new__(Nodes)
        new.masks = self.masks
        new.z_arm = self.z_arm
        new.dxdydz = self.dxdydz.copy()
        new.insulator_length = self.insulator_length
        new.signed_insulator_weight = self.signed_insulator_weight
        new.crossarm_length = self.crossarm_length
        new.line_angle = self.line_angle
        new.span_length = self.span_length
        new.load_weight = self.load_weight
        new.load_position = self.load_position
        new.has_load_on_span = self.has_load_on_span
        new.signed_counterweight = self.signed_counterweight
        new.bundle_number = self.bundle_number
        new.vector_projection = VectorProjection(
            new.line_angle, new.bundle_number
        )
        return new

    def compute_moment(self) -> None:
        """Compute moments of two forces: force of the cable, and chain weight."""
        F_zeros = np.empty(self.signed_insulator_weight.shape)
        F_zeros.fill(0.0)
        # Force of the cable. Applied at attachement point between cable and chain.
        Fx_cable, Fy_cable, Fz_cable = self.vector_projection.force_cable()
        force_cable = np.vstack((Fx_cable, Fy_cable, Fz_cable)).T
        # add counterweight here (full length chain)
        force_counterweight = np.vstack(
            (F_zeros, F_zeros, self.signed_counterweight)
        ).T
        # size : (nb nodes , 3 for 3D)

        lever_cable = np.array([self.dx, self.dy, self.dz]).T
        M_cable = np.cross(lever_cable, force_cable + force_counterweight)

        # if v chain: add vertical effort only to Mx
        v_chain_effort = np.where(self.masks.v_chain, 1_000_000_000, 0)

        # Weight of the chain. Applied on center of gravity of the chain
        force_chain_weight = np.vstack(
            (F_zeros, F_zeros, self.signed_insulator_weight)
        ).T
        lever_chain_weight = np.array([self.dx, self.dy, self.dz]).T / 2
        M_chain_weight = np.cross(lever_chain_weight, force_chain_weight)

        M = M_cable + M_chain_weight

        Mx = M[:, 0] + v_chain_effort * self.dy
        My = M[:, 1]
        Mz = M[:, 2]
        self.Mx = Mx
        self.My = My
        self.Mz = Mz

    def __repr__(self):
        data = {
            'dx': self.dx,
            'dy': self.dy,
            'dz': self.dz,
            'Mx': self.Mx,
            'My': self.My,
            'Mz': self.Mz,
        }
        out = pd.DataFrame(data)

        return str(out)

    def __str__(self):
        return self.__repr__()


def nodes_builder(section_array: SectionArray, span_loads: SpanLoads) -> Nodes:
    """Builds a Nodes object from a SectionArray and a SpanLoads by extracting and transforming data.

    Args:
        section_array (SectionArray): Section Array to extract the data from.
        span_loads (SpanLoads): SpanLoad representing point loads.

    Returns:
        Nodes: An instance of Nodes initialized with data from section array.

    line_angle is in radians.
    """

    insulator_length = section_array.data.insulator_length.to_numpy()
    insulator_weight = section_array.data.insulator_weight.to_numpy()
    crossarm_length = section_array.data.crossarm_length.to_numpy()
    line_angle = section_array.data.line_angle.to_numpy()
    initial_attach_alt = (
        section_array.data.conductor_attachment_altitude.to_numpy()
    )
    span_length = arr.decr(section_array.data.span_length.to_numpy())

    load_weight = span_loads.load_weight
    load_position = span_loads.load_position.copy()

    counterweight = (
        section_array.data.counterweight.to_numpy()
        if "counterweight" in section_array.data
        else np.zeros(insulator_length.shape)
    )

    v_chain = np.asarray(section_array.data.v_chain.to_numpy(), dtype=bool)
    bundle_number = section_array.bundle_number

    return Nodes(
        insulator_length,
        insulator_weight,
        crossarm_length,
        line_angle,
        initial_attach_alt,
        span_length,
        load_weight,
        load_position,
        counterweight,
        v_chain,
        bundle_number,
    )


class LoadModel(IModelForSolver):
    """Model for solving the position of the loads on the span.
    Used by the BalanceSolver class.
    Also creates two semi-span models (left and right of the load) for solving purposing, and that could be used later for graphs.
    """

    def __init__(
        self,
        cable_array: CableArray,
        load_weight: np.ndarray,
        load_position: np.ndarray,
        # placeholder values for initialization
        a: np.ndarray,
        b: np.ndarray,
        k_load: np.ndarray,
        temperature: np.ndarray,
        parameter: np.ndarray,
        bundle_number: int,
        find_param_solver_type: Type[
            IFindParamSolver
        ] = FindParamSolverForLoop,
        deformation_model_type: Type[IDeformation] = DeformationRte,
        deformation_law: IStressStrainLaw | None = None,
        deformation_state: DeformationState | None = None,
    ):
        self.cable_array = cable_array
        self.cable_section = np.float64(self.cable_array.data.section.iloc[0])
        self.diameter = np.float64(self.cable_array.data.diameter.iloc[0])
        self.linear_weight = np.float64(
            self.cable_array.data.linear_weight.iloc[0]
        )
        self.young_modulus = np.float64(
            self.cable_array.data.young_modulus.iloc[0]
        )
        self.dilatation_coefficient = np.float64(
            self.cable_array.data.dilatation_coefficient.iloc[0]
        )
        self.load_weight = load_weight
        self.load_position = load_position
        self.find_param_solver_type = find_param_solver_type
        self._n_loads = len(load_weight)
        self.bundle_number = bundle_number
        # TODO: Need a way to choose Span model

        # Individual span models for objective_function and external access
        self.span_model_left = CatenarySpan(
            a, b, parameter, k_load, self.linear_weight
        )
        self.span_model_right = CatenarySpan(
            a, b, parameter, k_load, self.linear_weight
        )

        # Combined span model (2N elements: [left..., right...])
        # for batched approx_parameter + find_parameter
        a2 = np.concatenate([a, a])
        b2 = np.concatenate([b, b])
        p2 = np.concatenate([parameter, parameter])
        k2 = np.concatenate([k_load, k_load])
        t2 = np.concatenate([temperature, temperature])

        self._span_combined = CatenarySpan(a2, b2, p2, k2, self.linear_weight)
        self._deformation_combined = deformation_model_builder(
            self.cable_array,
            self._span_combined,
            t2,
            deformation_model_type,
            state=deformation_state,
            law=deformation_law,
        )
        self._find_param_model = FindParamModel(
            self._span_combined, self._deformation_combined
        )
        self._find_param_solver = self.find_param_solver_type(
            self._find_param_model
        )

    def set_all(
        self,
        L_ref: np.ndarray,
        x_i: np.ndarray,
        z_i: np.ndarray,
        a_prime: np.ndarray,
        b_prime: np.ndarray,
        k_load: np.ndarray,
        temperature: np.ndarray,
        deformation_state: DeformationState | None = None,
    ) -> None:
        """Update attributes. This method is used frequently, at every iteration of the main loop

        Args:
            L_ref (np.ndarray): unstressed length of the cable
            x_i (np.ndarray): abscissa of the load on the span
            z_i (np.ndarray): height of the load on the span
            a_prime (np.ndarray): span length
            b_prime (np.ndarray): elevation difference
            k_load (np.ndarray): load coefficient
            temperature (np.ndarray): current temperature
            deformation_state (DeformationState | None): deformation state of the semi-spans
                (`[left..., right...]`). Unchanged if None.
        """
        if (
            deformation_state is not None
            and deformation_state is not self._deformation_combined.state
        ):
            self._deformation_combined.state = deformation_state
        # put L_ref in constructor?
        self.L_ref = L_ref
        self.x_i = x_i
        self.z_i = z_i
        self.a_prime = a_prime
        self.b_prime = b_prime
        self.k_load = k_load
        self.temperature = temperature
        # Warning: arrays legnth are n-1
        # Easier to use, but less consistent with other mechaphlowers objects
        self.update_objects()

    def update_objects(self) -> None:
        self.update_lengths_span_models()
        self.span_model_left.load_coefficient = self.k_load
        self.span_model_right.load_coefficient = self.k_load

        k2 = np.concatenate([self.k_load, self.k_load])
        t2 = np.concatenate([self.temperature, self.temperature])
        self._span_combined.load_coefficient = k2
        self._deformation_combined.current_temperature = t2

    def update_lengths_span_models(self) -> None:
        self.span_model_left.span_length = self.x_i
        self.span_model_left.elevation_difference = self.z_i
        self.span_model_right.span_length = self.a_prime - self.x_i
        self.span_model_right.elevation_difference = self.b_prime - self.z_i

    @property
    def state_vector(self) -> np.ndarray:
        """State vector: position of the loads on the span.
        Returns:
            np.ndarray: state vector. Format is `[x_i0, z_i0, x_i1, z_i1,...]`
        """
        n = len(self.x_i)
        out = np.empty(2 * n)
        out[0::2] = self.x_i
        out[1::2] = self.z_i
        return out

    @state_vector.setter
    def state_vector(self, value: np.ndarray) -> None:
        self.x_i = value[::2]
        self.z_i = value[1::2]
        self.update_lengths_span_models()

    @property
    def jacobian_half_bandwidth(self) -> int:
        """State and objective have 2 entries per load: `[.., x_i, z_i, ..]` and
        `[.., Th_diff_i, Tv_diff_i, ..]`. Each load only depends on its own
        position, so the jacobian is block diagonal (2x2 blocks): |row - col| <= 1.
        Value read from `options.solver.acceleration.banded_jacobian.load_band_size`.
        """
        return options.solver.acceleration.banded_jacobian.load_band_size

    def objective_function(self) -> np.ndarray:
        """Objective function to minimize: differences of tensions at the load position.
        The balance position is found when the tensions are equal on both side of the load.

        Returns:
            np.ndarray: differences of tensions at the load position. Format is `[Th_diff0, Tv_diff0, Th_diff1, Tv_diff1,...]`
        """
        # left side of the load
        Th_left = self.span_model_left.T_h()
        # need to update?
        x_n_left = self.span_model_left.x_n

        Tv_d_loc = -self.span_model_left.T_v(x_n_left)

        # right
        Th_right = self.span_model_right.T_h()
        x_m_right = self.span_model_right.x_m

        Tv_g_loc = self.span_model_right.T_v(x_m_right)

        Th_diff = Th_left - Th_right
        # TODO: check if divide by bundle number here?
        Tv_diff = (
            Tv_d_loc
            + Tv_g_loc
            - self.k_load * self.load_weight / self.bundle_number
        )

        n = len(Th_diff)
        out = np.empty(2 * n)
        out[0::2] = Th_diff
        out[1::2] = Tv_diff
        return out

    def update(self) -> None:
        """Update attributes on both span models: `span length`, `elevation difference`, `L_ref` and `parameter`"""
        self.update_lengths_span_models()
        n = self._n_loads
        L_ref_left = self.load_position * self.L_ref
        L_ref_right = self.L_ref - L_ref_left

        # Concatenate left + right arrays for a single batched call
        a_both = np.concatenate([self.x_i, self.a_prime - self.x_i])
        b_both = np.concatenate([self.z_i, self.b_prime - self.z_i])
        L_ref_both = np.concatenate([L_ref_left, L_ref_right])
        k_both = np.concatenate([self.k_load, self.k_load])
        t_both = np.concatenate([self.temperature, self.temperature])

        # Update combined span model geometry
        self._span_combined.span_length = a_both
        self._span_combined.elevation_difference = b_both

        # Single approx_parameter call (2N elements)
        param_both = approx_parameter(
            a_both,
            b_both,
            L_ref_both,
            k_both,
            self.cable_section,
            self.linear_weight,
            self._deformation_combined.law.young_modulus_equivalent,
            self._deformation_combined.law.dilatation_coefficient_equivalent,
            t_both,
        )

        # Single find_parameter call (2N elements)
        self._find_param_model.set_attributes(
            initial_parameter=param_both,
            L_ref=L_ref_both,
        )
        param_both = self._find_param_solver.find_parameter()

        # Split results and update individual span models
        self.span_model_left.set_parameter(param_both[:n])
        self.span_model_right.set_parameter(param_both[n:])
