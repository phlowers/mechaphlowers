# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

import logging
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np
import pandas as pd
from numpy import typing as npt
from thermohl import solver  # type: ignore
from thermohl.power.convective_cooling import (  # type: ignore
    compute_wind_attack_angle as thermohl_compute_wind_angle,
)
from thermohl.power.rte.solar_heating import (  # type: ignore
    diffuse_and_beam_radiations,
    estimate_nebulosity,
)

from mechaphlowers.data.units import Q_
from mechaphlowers.entities.arrays import CableArray
from mechaphlowers.entities.errors import (
    InvalidNebulosity,
    ThermalEngineNotSet,
    UncertaintyNotAvailable,
)
from mechaphlowers.utils import Number, check_inputs_are_numbers

logger = logging.getLogger(__name__)


MAGNETIC_COEFF_WITH_MAGNETIC_HEART = 1.006
MAGNETIC_COEFF_WITHOUT_MAGNETIC_HEART = 1.0
MAGNETIC_COEFF_PER_A_WITH_MAGNETIC_HEART = 0.016
MAGNETIC_COEFF_PER_A_WITHOUT_MAGNETIC_HEART = 0.0


class ThermalResults(ABC):
    """Thermal results base class."""

    def __init__(self, input_data: dict | pd.DataFrame):
        self.data = self.parse_results(input_data)

    @staticmethod
    @abstractmethod
    def parse_results(data: dict | pd.DataFrame) -> pd.DataFrame:
        """Parse raw thermal results into a standardized DataFrame format.

        Args:
            data (dict | pd.DataFrame): Raw thermal results as dictionary or DataFrame.

        Returns:
            pd.DataFrame: Parsed results as a pandas DataFrame.
        """
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.data)

    def __str__(self) -> str:
        return self.data.to_string()

    def __repr__(self) -> str:
        class_name = type(self).__name__
        return f"{class_name}\n{self.__str__()}"


class ThermalResultsWithInputs(ThermalResults):
    INPUT_PREFIX = "input_"

    def __init__(
        self,
        input_data: dict | pd.DataFrame,
        return_inputs: bool = True,
    ):
        inputs = self._pop_inputs(input_data)
        self.inputs = inputs if return_inputs else None
        results = self.parse_results(input_data)
        self.data = results

    @classmethod
    def _input_columns(cls, df: pd.DataFrame) -> list[str]:
        return [
            column
            for column in df.columns
            if column.startswith(cls.INPUT_PREFIX)
        ]

    @classmethod
    def _input_keys(cls, data: dict) -> list[str]:
        return [key for key in data.keys() if key.startswith(cls.INPUT_PREFIX)]

    @classmethod
    def _remove_input_prefix(cls, key: str) -> str:
        return key.replace(cls.INPUT_PREFIX, "")

    @classmethod
    def _pop_inputs(cls, data: dict | pd.DataFrame) -> pd.DataFrame:
        if isinstance(data, dict):
            input_keys = cls._input_keys(data)
            inputs = pd.DataFrame(
                {
                    cls._remove_input_prefix(key): value
                    for key, value in data.items()
                    if key in input_keys
                }
            )
            for key in input_keys:
                data.pop(key)
        else:
            input_columns = cls._input_columns(data)
            inputs = data[input_columns]
            data.drop(columns=input_columns, inplace=True)
            inputs.rename(columns=cls._remove_input_prefix, inplace=True)
        return inputs


class CableTemperatureResultsMixin:
    def __init__(self, cable_is_bimetallic: npt.NDArray[np.bool]):
        self.cable_is_bimetallic = cable_is_bimetallic

    def cable_temperature(self) -> np.ndarray:
        """Relevant cable temperature for each span.

        This means core temperature for bimetallic cables and average temperature
        for homogeneous cables.
        """
        return np.where(
            self.cable_is_bimetallic,
            self.data["core_temperature"],  # type: ignore
            self.data["average_temperature"],  # type: ignore
        )


class ThermalTransientResults(
    ThermalResultsWithInputs, CableTemperatureResultsMixin
):
    """Thermal transient results class for transient temperature calculations."""

    def __init__(
        self,
        input_data: dict | pd.DataFrame,
        cable_is_bimetallic: npt.NDArray[np.bool],
        return_inputs=True,
    ):
        super().__init__(input_data, return_inputs)
        CableTemperatureResultsMixin.__init__(self, cable_is_bimetallic)

    @staticmethod
    def parse_results(data: dict | pd.DataFrame) -> pd.DataFrame:
        """Parse transient thermal results into a time-series DataFrame.

        Converts raw transient thermal output into a DataFrame with columns for
        time, cable ID, average temperature, surface temperature, and core temperature.

        Args:
            data (dict | pd.DataFrame): Raw transient results dictionary or DataFrame.

        Returns:
            pd.DataFrame: DataFrame with columns: time, id, average_temperature,
                surface_temperature, core_temperature.

        Raises:
            TypeError: If input is a DataFrame (only dict format is supported).
        """
        if isinstance(data, pd.DataFrame):
            raise TypeError(
                "DataFrame input not supported for transient results parsing."
            )
        input_size = data["average_temperature"].shape
        return pd.DataFrame(
            {
                "time": np.tile(data["time"], input_size[1]),
                "id": np.tile(
                    np.arange(input_size[1]), (input_size[0], 1)
                ).T.flatten(),
                "average_temperature": data["average_temperature"].T.flatten(),
                "surface_temperature": data["surface_temperature"].T.flatten(),
                "core_temperature": data["core_temperature"].T.flatten(),
            }
        )


class ThermalSteadyResults(
    ThermalResultsWithInputs, CableTemperatureResultsMixin
):
    """Thermal steady-state results parser."""

    def __init__(
        self,
        input_data: dict | pd.DataFrame,
        cable_is_bimetallic: npt.NDArray[np.bool],
        return_inputs=True,
    ):
        super().__init__(input_data, return_inputs)
        CableTemperatureResultsMixin.__init__(self, cable_is_bimetallic)

    @staticmethod
    def parse_results(
        data: dict | pd.DataFrame,
    ) -> pd.DataFrame:
        """Parse steady-state thermal results into a DataFrame.

        Converts raw steady-state thermal output into standardized DataFrame format.
        If input is already a DataFrame, returns it as-is. Otherwise converts dict to DataFrame.

        Args:
            data: Raw steady-state results as dictionary or DataFrame.

        Returns:
            Parsed results as a pandas DataFrame.
        """
        if isinstance(data, pd.DataFrame):
            return data.copy()
        return pd.DataFrame(data)


class SteadyIntensityResults(ThermalSteadyResults):
    """Parser for thermal steady-state intensity computation."""


class SteadyTemperatureResults(ThermalSteadyResults):
    """Parser for thermal steady-state temperature computation."""

    @property
    def uncertainty(self) -> np.ndarray:
        if "uncertainty" in self.data.columns:
            return self.data["uncertainty"].to_numpy()
        raise UncertaintyNotAvailable(
            "Uncertainty not available. It hasn't been computed.\n"
            "To compute it, pass 'return_uncertainty=True' when calling thermal_engine.steady_temperature",
        )


class SolarRadiationResults(ThermalResults):
    """Diffuse and beam radiations with their sum."""

    @staticmethod
    def parse_results(data: dict | pd.DataFrame):
        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                "only DataFrame input is supported for solar radiation results parsing."
            )
        return data


class NebulosityResults(ThermalResults):
    """Nebulosity results.

    .data is a DataFrame with two columns: nebulosity and converged.
    """

    def __init__(self, input_data: np.ndarray, converged: bool):
        self.data = self.parse_results(input_data)
        self.data["converged"] = converged

    @staticmethod
    def parse_results(data: dict | pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if not isinstance(data, np.ndarray):
            raise TypeError(
                "only np.array input is supported for nebulosity results parsing."
            )
        return pd.DataFrame({"nebulosity": data})


class ThermalForecastArray:
    """Array for input thermal forecast parameters."""

    # thl is strange to handle time series input TODO ?
    time = np.arange(10)
    wind_speed = np.linspace(0, 5, 10)
    ambient_temp = np.linspace(15, 25, 10)
    solar_irradiance = np.linspace(0, 800, 10)


# TODO: the temperature outputs have some parameters, perhaps properties are not the best way to handle that
# TODO: add latitude/longitude/altitude/azimuth in the section array
# TODO: add weather in the weather array ?
# TODO: warning, the thermal engine is using default parameters from thl, need to mirror that in mechaphlowers / future array structure ?
# TODO: conf array for intensity / target temperature ?
# TODO: builders for ThermalEngine from array
# TODO: add unit for ThermalEngine
# TODO: verify reactivity
# TODO: plot part


def check_inputs(
    **kwargs: npt.NDArray[np.integer | np.floating | np.datetime64] | None,
) -> tuple[
    dict[str, npt.NDArray[np.integer | np.floating | np.datetime64]], int
]:
    """Validate input parameters.

    Ensures all inputs are numpy arrays with the same size. Also ensures that
    nebulosities (if given) are in the right range.

    If given argument is None, will not be present in the returned dictionary

    Args:
        **kwargs: Input parameters as numpy arrays.

    Returns:
        tuple: A tuple containing:
            - dict: Dictionary with the input numpy arrays.
            - int: The common length of all arrays.

    Raises:
        ValueError: If array inputs have incompatible sizes.
        TypeError: If any input is not a numpy array.
    """
    if len(kwargs) == 0:
        return kwargs, 0  # type: ignore[return-value]

    array_length: int | None = None
    keys_to_remove = set()
    optional_keys = {
        "wind_azimuth",
        "wind_attack_angle",
        "measured_global_radiation",
    }

    for key, value in kwargs.items():
        # Will remove argument if value is None
        if value is None and key in optional_keys:
            keys_to_remove.add(key)
            continue
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"Expected numpy array for '{key}', got {type(value).__name__}."
            )
        # Track and validate the length of array inputs
        if array_length is None:
            array_length = value.size
        elif value.size != array_length:
            raise ValueError(
                f"All array inputs must have the same length. "
                f"Expected {array_length}, got {value.size} for {key}."
            )
    for key in keys_to_remove:
        kwargs.pop(key)
    if "nebulosity" in kwargs:
        check_nebulosity_range(kwargs["nebulosity"])  # type: ignore[arg-type]

    return kwargs, array_length  # type: ignore


def check_nebulosity_range(nebulosity: np.ndarray) -> None:
    if not np.all(
        ((0 <= nebulosity) & (nebulosity <= 8)) | np.isnan(nebulosity)
    ):
        raise InvalidNebulosity(
            "Nebulosity values must be in the range [0-8]. Invalid values found in 'nebulosity'."
        )


class ThermalEngine:
    """Thermal engine is a wrapper for cable thermal modeling."""

    available_power_model = {
        "rte": solver.rte,
    }
    available_heat_equation = {
        "3tl": solver.HeatEquationType.THREE_TEMPERATURES_LEGACY,
        "3t": solver.HeatEquationType.THREE_TEMPERATURES,
    }

    def __init__(self):
        """Initialize ThermalEngine.

        Attributes:
            power_model: The power model used for thermal calculations.
            heateq: The heat equation model used.
            dict_input: Dictionary to store input parameters.
            forecast: An instance of ThermalForecastArray for time series data.
            target_temperature: Target temperature for steady-state calculations in celsius.
        """
        self.power_model = self.available_power_model.get("rte", ValueError)
        self.heateq = self.available_heat_equation.get("3tl", ValueError)
        self.dict_input = {}
        self.forecast = ThermalForecastArray()
        self.target_temperature = 65

    def set(
        self,
        cable_array: CableArray,
        latitude: np.ndarray,
        longitude: np.ndarray,
        altitude: np.ndarray,
        azimuth: np.ndarray,
        datetime_utc: npt.NDArray[np.datetime64],
        intensity: np.ndarray,
        ambient_temp: np.ndarray,
        wind_speed: np.ndarray,
        nebulosity: np.ndarray,
        wind_azimuth: np.ndarray | None = None,
        wind_attack_angle: np.ndarray | None = None,
        solar_irradiance: np.ndarray | None = None,
    ):
        """Set input parameters for thermal calculations.

        Either wind_azimuth or wind_attack_angle should be given. If both are given, wind_attack_angle will override

        Careful: wind_attack_angle argument is expected to be given in degrees, but it is stored in radians.

        Args:
            cable_array (CableArray): An instance of CableArray containing cable properties.
            latitude (np.ndarray): Latitude values.
            longitude (np.ndarray): Longitude values.
            altitude (np.ndarray): Altitude values.
            azimuth (np.ndarray): Azimuth values.
            datetime_utc (np.ndarray): Datetime (year is indifferent).
            intensity (np.ndarray): Current intensity values.
            ambient_temp (np.ndarray): Ambient temperature values.
            wind_speed (np.ndarray): Wind speed values in m/s
            nebulosity (np.ndarray): Nebulosity level (ints from 0 to 8). 8 is the most clouded.
            wind_azimuth (np.ndarray | None): Wind angle values in degrees, clockwise from North.
            wind_attack_angle (np.ndarray | None): Wind attack angle with the cable in degrees.
            solar_irradiance (np.ndarray | None): Solar irradiance values (optional). Defaults to None.
        """
        if wind_azimuth is None and wind_attack_angle is None:
            raise AttributeError(
                "wind_azimuth or wind_attack_angle should be given"
            )
        # Convert into radians, because thermohl wants radians
        if wind_attack_angle is not None:
            wind_attack_angle = Q_(wind_attack_angle, "deg").to("rad").m

        # Normalize and validate all input parameters
        # The keys are named as expected in thermohl
        inputs, self._len = check_inputs(
            latitude=latitude,
            longitude=longitude,
            altitude=altitude,
            cable_azimuth=azimuth,
            datetime_utc=datetime_utc,
            transit=intensity,
            ambient_temperature=ambient_temp,
            wind_speed=wind_speed,
            nebulosity=nebulosity,
            wind_azimuth=wind_azimuth,
            wind_attack_angle=wind_attack_angle,
            measured_global_radiation=solar_irradiance,
        )
        self.dict_input = inputs

        self.dict_input.update(
            self._build_cable_dict_input(cable_array, self._len),
        )
        self.bimetallic_cable = cable_array.is_bimetallic
        self._load()
        logger.debug("Thermal attribute set")

    @classmethod
    def _build_cable_dict_input(
        cls, cable_array: CableArray, target_input_length: int
    ) -> dict[str, np.ndarray | float]:
        return {
            "linear_mass": cls._make_array_or_scalar(
                target_input_length,
                cable_array.data.linear_mass.iloc[0],
            ),
            "core_diameter": cls._make_array_or_scalar(
                target_input_length,
                cable_array.data.diameter_heart.iloc[0],
            ),
            "outer_diameter": cls._make_array_or_scalar(
                target_input_length,
                cable_array.data.diameter.iloc[0],
            ),
            "core_area": cls._make_array_or_scalar(
                target_input_length,
                cable_array.data.section_heart.iloc[0],
            ),
            "outer_area": cls._make_array_or_scalar(
                target_input_length,
                cable_array.data.section_conductor.iloc[0],
            ),
            "radial_thermal_conductivity": cls._make_array_or_scalar(
                target_input_length,
                cable_array.data.radial_thermal_conductivity.iloc[0],
            ),
            "solar_absorptivity": cls._make_array_or_scalar(
                target_input_length,
                cable_array.data.solar_absorption.iloc[0],
            ),
            "emissivity": cls._make_array_or_scalar(
                target_input_length,
                cable_array.data.emissivity.iloc[0],
            ),
            "linear_resistance_dc_20c": cls._make_array_or_scalar(
                target_input_length,
                cable_array.data.electric_resistance_20.iloc[0],
            ),
            "temperature_coeff_linear": cls._make_array_or_scalar(
                target_input_length,
                cable_array.data.linear_resistance_temperature_coef.iloc[0],
            ),
            "magnetic_coeff": cls._make_array_or_scalar(
                target_input_length,
                MAGNETIC_COEFF_WITH_MAGNETIC_HEART
                if cable_array.data.has_magnetic_heart.iloc[0]
                else MAGNETIC_COEFF_WITHOUT_MAGNETIC_HEART,
            ),
            "magnetic_coeff_per_a": cls._make_array_or_scalar(
                target_input_length,
                MAGNETIC_COEFF_PER_A_WITH_MAGNETIC_HEART
                if cable_array.data.has_magnetic_heart.iloc[0]
                else MAGNETIC_COEFF_PER_A_WITHOUT_MAGNETIC_HEART,
            ),
        }

    @staticmethod
    def _make_array_or_scalar(target_length: int, value: float):
        if target_length <= 0:
            raise ValueError(f"target_length must be > 0, got {target_length}")
        if target_length == 1:
            return value
        return np.full(target_length, value)

    def load(self):
        """Load or reload the thermal model, and checks the shape of the input parameters.
        Can be used if the input parameters are modified without using set()."""
        check_inputs(**self.dict_input)
        self._load()

    def _load(self):
        """Load the thermal model with the current input parameters."""
        # expected to fail if arguments are not filled
        self.thermal_model = self.power_model(
            dic=self.dict_input,
            heat_equation=self.heateq,
        )

    def steady_temperature(
        self,
        intensity: np.ndarray | None = None,
        return_uncertainty: bool = False,
        return_inputs: bool = True,
    ) -> SteadyTemperatureResults:
        """Compute steady-state temperature results.

        If return_inputs=True, input data are returned in
        result.inputs as a DataFrame.

        Returns:
            SteadyTemperatureResults: An instance containing steady-state temperature data.
        """
        logger.debug("Get steady_temperature()")
        if intensity is not None:
            self.dict_input["transit"] = intensity
            self.load()
        return SteadyTemperatureResults(
            self.thermal_model.steady_temperature(
                return_uncertainty=return_uncertainty,
            ),
            cable_is_bimetallic=self.bimetallic_cable,
            return_inputs=return_inputs,
        )

    def steady_intensity(
        self,
        target_temperature: np.ndarray | None = None,
        return_inputs: bool = True,
    ) -> SteadyIntensityResults:
        """Compute steady-state intensity results.

        If return_inputs=True, input data are returned in
        result.inputs as a DataFrame.

        Returns:
            SteadyIntensityResults: An instance containing steady-state intensity data.
        """
        if target_temperature is not None:
            self.target_temperature = target_temperature

        return SteadyIntensityResults(
            self.thermal_model.steady_intensity(
                self.target_temperature,
            ),
            cable_is_bimetallic=self.bimetallic_cable,
            return_inputs=return_inputs,
        )

    @classmethod
    def reduced_intensity(
        cls,
        measured_temperature_difference: Number,
        measured_intensity: Number,
        ambient_temp: Number,
        wind_speed: Number,
        solar_irradiance: Number,
        max_conductor_temperature: Number,
        cable_array: CableArray,
    ) -> Number:
        """Compute reduced intensity limit from measurements around a faulty sleeve.

        This method is scalar-only (it does not accept numpy arrays).

        Args:
            measured_temperature_difference (Number): The measured temperature difference
                between the sound cable surface and a hotspot on the junction between a cable
                and a faulty sleeve.
            measured_intensity (Number): The measured intensity at which the temperature difference was measured.
            ambient_temp (Number): The ambient temperature.
            wind_speed (Number): The wind speed (more precisely, speed of the wind component perpendicular to the cable).
            solar_irradiance (Number): The measured solar irradiance.
            max_conductor_temperature (Number): The maximum conductor temperature.
            cable_array (CableArray): The description of the cable physical properties.



        """
        check_inputs_are_numbers(
            measured_temperature_difference=measured_temperature_difference,
            measured_intensity=measured_intensity,
            ambient_temp=ambient_temp,
            wind_speed=wind_speed,
            solar_irradiance=solar_irradiance,
            max_conductor_temperature=max_conductor_temperature,
        )

        dict_input = cls._build_cable_dict_input(cable_array, 1)
        power_model: Callable = cls.available_power_model.get("rte")  # type: ignore
        solver_1t = power_model(
            dic=dict_input,
            # reduced intensity is only available with 1 temperature heat equation type
            heat_equation=solver.HeatEquationType.ONE_TEMPERATURE,
        )
        return solver_1t.reduced_intensity(
            measured_temperature_difference,
            measured_intensity,
            ambient_temp,
            wind_speed,
            solar_irradiance,
            max_conductor_temperature,
        )

    def transient_temperature(
        self,
        forecast_control: ThermalForecastArray | None = None,
        return_inputs: bool = True,
    ) -> ThermalTransientResults:
        """Compute transient temperature results.

        If return_inputs=True, input data are returned in
        result.inputs as a DataFrame.

        Returns:
            ThermalTransientResults: An instance containing time-varying temperature data.
        """
        if forecast_control is not None:
            self.forecast = forecast_control

        return ThermalTransientResults(
            self.thermal_model.transient_temperature(
                offset=self.forecast.time
            ),
            cable_is_bimetallic=self.bimetallic_cable,
            return_inputs=return_inputs,
        )

    @staticmethod
    def diffuse_and_beam_solar_radiations(
        datetime_utc: npt.NDArray[np.datetime64],
        latitude: np.ndarray,
        longitude: np.ndarray,
        nebulosity: np.ndarray,
    ) -> SolarRadiationResults:
        """Compute diffuse radiation, beam radiation and their sum.

        Returns:
            SolarRadiationResults: An instance containing the results.
        """
        inputs, _ = check_inputs(
            nebulosity=nebulosity,
            datetime_utc=datetime_utc,
            latitude=latitude,
            longitude=longitude,
        )
        diffuse_radiation, beam_radiation = diffuse_and_beam_radiations(
            inputs["datetime_utc"],
            inputs["latitude"],
            inputs["longitude"],
            inputs["nebulosity"],
        )
        df = pd.DataFrame(
            {
                "diffuse_radiation": diffuse_radiation,
                "beam_radiation": beam_radiation,
                "diffuse_plus_beam_radiation": diffuse_radiation
                + beam_radiation,
            }
        )
        return SolarRadiationResults(df)

    @staticmethod
    def nebulosity(
        diffuse_plus_beam_radiation: np.ndarray,
        datetime_utc: npt.NDArray[np.datetime64],
        latitude: np.ndarray,
        longitude: np.ndarray,
    ) -> NebulosityResults:
        """Compute the nebulosity which gives the closest diffuse + beam radiation
        to the one given as argument.

        Nebulosities are integers between 0 and 8.

        If no nebulosity can yield the given radiation (because it is too high or too low),
        0 or 8 respectively are returned.

        If datetime_utc shows it's the night, np.nan is returned.

        Returns:
            NebulosityResults: an instance containing the results.

        Examples:

        ```python
        >>> results = ThermalEngine.nebulosity(
            np.array([850, 850]),
            np.array(
                [
                    np.datetime64("2026-06-26T12:00"),
                    np.datetime64("2026-06-26T00:00"),  # night
                ]
            ),
            np.array([40.0, 40.0]),
            np.array([0.0, 0.0]),
        )
        >>> results
          nebulosity  converged
        0        3.0       True
        1        NaN      False
        ```
        """
        results = estimate_nebulosity(
            diffuse_plus_beam_radiation,
            datetime_utc,
            latitude,
            longitude,
            return_converged=True,
        )
        return NebulosityResults(*results)

    @property
    def wind_cable_angle(self) -> np.ndarray:
        """Compute the angle between wind and cable direction.

        Triggers ambient_wind_speed mode in models.

        Returns:
            Angle in degrees between wind direction and cable azimuth.
        """
        if "wind_attack_angle" in self.dict_input:
            return Q_(self.dict_input["wind_attack_angle"], "rad").to("deg").m
        elif "wind_azimuth" in self.dict_input:
            return self.compute_wind_attack_angle(
                self.dict_input["cable_azimuth"],
                self.dict_input["wind_azimuth"],
            )
        else:
            raise ThermalEngineNotSet(
                "wind_attack_angle or wind_azimuth are required. Use ThermalEngine.set() method"
            )

    @staticmethod
    def compute_wind_attack_angle(
        cable_azimuth: np.ndarray, wind_azimuth: np.ndarray
    ) -> np.ndarray:
        """Compute the angle between wind and cable.

        Args:
            cable_azimuth (np.ndarray): azimuth of the cable, in degrees
            wind_azimuth (np.ndarray): azimuth of the wind, in degrees

        Returns:
            Angle in degrees between wind direction and cable azimuth.
        """
        return np.rad2deg(
            thermohl_compute_wind_angle(cable_azimuth, wind_azimuth),
        )

    @property
    def normal_wind_mode(self):
        """Get normal wind mode status.

        Triggers normal_wind mode in models. Not implemented yet.

        Raises:
            NotImplementedError: This feature is not yet implemented.
        """
        raise NotImplementedError

    @normal_wind_mode.setter
    def normal_wind_mode(self, value: bool):
        """Set normal wind mode status.

        Triggers normal_wind mode in models. Not implemented yet.

        Args:
            value (bool): Boolean indicating if calculus should be in normal_wind mode.

        Raises:
            TypeError: If value is not a boolean (logged as warning).
        """
        # TODO: same than no wind mode but only for angle
        try:
            if not isinstance(value, bool):
                raise TypeError
            self._normal_wind_mode = bool(value)
        except TypeError:
            logger.warning("normal_wind_mode is expected boolean")

    def __len__(self) -> int:
        """Get the length of input vectors.

        Returns:
            int: Length of input vectors.
        """
        if hasattr(self, "_len"):
            return self._len
        else:
            raise AttributeError(
                "Thermal Engine has no length, please set input parameters first."
            )

    def __str__(self) -> str:
        return f"power_model={self.power_model.__name__}, heateq={self.heateq}"

    def __repr__(self) -> str:
        """Get string representation of ThermalEngine.

        Returns:
            str: String representation of the ThermalEngine instance.
        """
        class_name = type(self).__name__
        return f"<{class_name}(power_model={self.power_model.__name__}, heateq={self.heateq})>"
