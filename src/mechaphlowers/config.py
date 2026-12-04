# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

"""Module for mechaphlowers configuration settings"""

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from mechaphlowers.data.units import convert_angle_to_rad


@dataclass
class OutputUnitsConfig:
    """Units configuration class."""

    force: str = "daN"
    length: str = "m"
    mass: str = "kg"
    time: str = "s"
    temperature: str = "degC"


@dataclass
class PrecisionConfig:
    """Precision configuration class."""

    dtype_float: np.typing.DTypeLike = np.dtype('float64')
    dtype_int: np.typing.DTypeLike = np.dtype('int64')


@dataclass
class DataConfig:
    """configuration for data loading and saving"""

    sagging_temperature_default: float = 15.0
    safety_coefficient_default: float = 1.5
    safety_security_factor: float = 1.5
    rope_lineic_mass_default: float = 0.01


@dataclass
class GraphicsConfig:
    """Graphics configuration class."""

    resolution: int = 30
    marker_size: float = 3.0
    width: float = 8.0
    background_opacity: float = 0.3
    cable_trace_profile: dict = field(
        default_factory=lambda: {
            "name": "Cable",
            "color": "dodgerblue",
        }
    )
    support_trace_profile: dict = field(
        default_factory=lambda: {
            "name": "Support",
            "color": "indigo",
        }
    )
    insulator_trace_profile: dict = field(
        default_factory=lambda: {
            "name": "Insulator",
            "color": "red",
            "size": 5.0,
        }
    )
    aspect_epsilon: float = 1e-4


@dataclass
class BandedJacobianConfig:
    """Configuration of the banded jacobian computation in BalanceSolver.

    If `active` is False, the classic (dense) jacobian is computed. If True, the
    banded jacobian is used, with the half-bandwidth given by `node_band_size`
    for the node model and `load_band_size` for the load model.
    """

    node_band_size: int = 3
    load_band_size: int = 1
    active: bool = True

    # Minimal half-bandwidths ensuring the banded jacobian is exact
    MIN_NODE_BAND_SIZE: ClassVar[int] = 3
    MIN_LOAD_BAND_SIZE: ClassVar[int] = 1

    def __setattr__(self, name: str, value) -> None:
        minimums = {
            "node_band_size": self.MIN_NODE_BAND_SIZE,
            "load_band_size": self.MIN_LOAD_BAND_SIZE,
        }
        if name in minimums and value < minimums[name]:
            raise ValueError(
                f"{name} must be greater than or equal to {minimums[name]}, got {value}"
            )
        super().__setattr__(name, value)


@dataclass
class AccelerationConfig:
    """Configuration of computation accelerations."""

    banded_jacobian: BandedJacobianConfig = field(
        default_factory=BandedJacobianConfig
    )


@dataclass
class SolverConfig:
    """Solvers configuration class."""

    acceleration: AccelerationConfig = field(
        default_factory=AccelerationConfig
    )
    sagtension_zeta: float = 10.0
    param_calibration_zeta: float = 1.0
    papoto_zeta: float = 1.0
    deformation_imag_thresh: float = 1e-5
    cubic_solver: str = "analytical_real"
    balance_solver_change_state_params: dict = field(
        default_factory=lambda: {
            "perturb": 0.0001,
            "stop_condition": 1e-2,
            "relax_ratio": 0.95,  # was previously at 0.8, but 0.95 allows to reach more extreme cases
            "relax_power": 3,
            "max_iter": 100,
        }
    )
    balance_solver_adjustment_params: dict = field(
        default_factory=lambda: {
            "perturb": 0.0001,
            "stop_condition": 1e-2,
            "relax_ratio": 0.9,
            "relax_power": 1,
            "max_iter": 100,
        }
    )
    balance_solver_load_params: dict = field(
        default_factory=lambda: {
            "perturb": 0.001,
            "stop_condition": 1.0,
            "relax_ratio": 0.5,
            "relax_power": 3,
            "max_iter": 100,
        }
    )


@dataclass
class ComputeConfig:
    """ComputeConfig configuration class."""

    span_model: str = "CatenarySpan"
    deformation_model: str = "DeformationRte"


@dataclass
class GroundConfig:
    """Configuration class about ground."""

    default_support_length: float = 30.0
    foot_to_ground_clearance: float = 0.2
    spacer_height: float = 0.4


class LogConfig:
    """Logging configuration class."""

    perfs: bool = True


@dataclass
class InputUnitsConfig:
    cable_array: dict[str, str] = field(
        default_factory=lambda: {
            "section": "mm^2",
            "diameter": "mm",
            "young_modulus": "MPa",
            "linear_mass": "kg/m",
            "dilatation_coefficient": "1/K",
            "temperature_reference": "°C",
            "young_modulus_conductor": "MPa",
            "young_modulus_heart": "MPa",
            "dilatation_coefficient_conductor": "1/K",
            "dilatation_coefficient_heart": "1/K",
            "a0": "MPa",
            "a1": "MPa",
            "a2": "MPa",
            "a3": "MPa",
            "a4": "MPa",
            "b0": "MPa",
            "b1": "MPa",
            "b2": "MPa",
            "b3": "MPa",
            "b4": "MPa",
            "diameter_heart": "mm",
            "section_conductor": "mm^2",
            "section_heart": "mm^2",
            "electric_resistance_20": "ohm/km",
            "linear_resistance_temperature_coef": "1/K",
            "radial_thermal_conductivity": "W/m/K",
            "rts_cable": "N",
            "rts_layer_1": "N",
            "rts_layer_2": "N",
            "rts_layer_3": "N",
            "rts_layer_4": "N",
            "rts_layer_5": "N",
            "rts_layer_6": "N",
            "rts_layer_7": "N",
            "rts_layer_8": "N",
        }
    )
    section_array: dict[str, str] = field(
        default_factory=lambda: {
            "conductor_attachment_altitude": "m",
            "crossarm_length": "m",
            "line_angle": "grad",
            "insulator_length": "m",
            "span_length": "m",
            "insulator_mass": "kg",
            "x_offset": "m",
            "support_height": "m",
            "sagging_parameter": "m",
            "sagging_temperature": "°C",
        }
    )


@dataclass
class ParameterMeasureConfig:
    """Static uncertainty settings of one parameter measure class."""

    # Relative to the parameter (0.01 means 1% of the parameter).
    threshold_value: float = 0.01
    threshold_active: bool = False


@dataclass
class PapotoMeasureConfig(ParameterMeasureConfig):
    """Static uncertainty and Monte Carlo settings of PAPOTO measures."""

    threshold_active: bool = False
    threshold_value: float = 0.01
    draw_number: int = 1000
    angle_error: float = 0.01
    seed: int | None = 42


@dataclass
class PepMeasureConfig:
    threshold_active: bool = False
    threshold_value: float = 0.01
    validity_criteria: float = 0.005
    # Parameter calculus using PEP method can only be precise if the measured point
    # isn't too close to the supports, that's why we raise a UserWarning if the
    # horizontal distance to the hanging points is smaller than
    # span_length * forbidden_zone_percentage.
    forbidden_zone_percentage: float = 0.1


@dataclass
class TangentialSightingMeasureConfig(ParameterMeasureConfig):
    """Static uncertainty settings of tangential sighting measures."""

    threshold_value: float = 0.01
    threshold_active: bool = False


@dataclass
class MeasureUncertaintyConfig:
    step_for_approx_derivative: float = 1e-6
    angle_uncertainty: float = convert_angle_to_rad(0.01)
    span_length_uncertainty: float = 0.5
    input_length_uncertainty: float = 0.1
    distance_uncertainty: float = 0.5
    max_accepted_uncertainty: float = 0.01
    # Class-specific static uncertainty settings.
    papoto: PapotoMeasureConfig = field(default_factory=PapotoMeasureConfig)
    pep: PepMeasureConfig = field(default_factory=PepMeasureConfig)
    tangential_sighting: TangentialSightingMeasureConfig = field(
        default_factory=TangentialSightingMeasureConfig
    )


@dataclass
class Config:
    """Configuration class for mechaphlowers settings.

    This class is not intended to be used directly. Other classes
    are using the options instance to provide configuration settings. Default values are set in the class.
    `options` is available in the module mechaphlowers.config.
    """

    def __init__(self):
        self._graphics = GraphicsConfig()
        self._solver = SolverConfig()
        self._compute_config = ComputeConfig()
        self._precision = PrecisionConfig()
        self._output_units = OutputUnitsConfig()
        self._ground = GroundConfig()
        self._log = LogConfig()
        self._input_units = InputUnitsConfig()
        self._data_config = DataConfig()
        self._measure_uncertainty = MeasureUncertaintyConfig()

    @property
    def ground(self) -> GroundConfig:
        """Ground configuration property."""
        return self._ground

    @property
    def output_units(self) -> OutputUnitsConfig:
        """Output units configuration property."""
        return self._output_units

    @property
    def input_units(self) -> InputUnitsConfig:
        """Input units configuration property."""
        return self._input_units

    @property
    def data(self) -> DataConfig:
        return self._data_config

    @property
    def graphics(self) -> GraphicsConfig:
        """Graphics configuration property."""
        return self._graphics

    @property
    def solver(self) -> SolverConfig:
        """Solver configuration property."""
        return self._solver

    @property
    def compute(self) -> ComputeConfig:
        """Dataframe configuration property."""
        return self._compute_config

    @property
    def precision(self) -> PrecisionConfig:
        """Precision configuration property."""
        return self._precision

    @property
    def log(self) -> LogConfig:
        """Logging configuration property."""
        return self._log

    @property
    def measure_uncertainty(self) -> MeasureUncertaintyConfig:
        """Measure uncertainty configuration property."""
        return self._measure_uncertainty

    class OptionError(Exception):
        """Exception raised when an option is not available."""

        def __init__(self, message: str):
            super().__init__(message)


# Declare below a ready to use options object
options = Config()
