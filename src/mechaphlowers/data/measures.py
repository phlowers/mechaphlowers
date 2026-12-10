# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0


"""Measuring module

This module provides functions to compute various measures on sections and spans.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, overload

import numpy as np

from mechaphlowers.config import options
from mechaphlowers.config import options as cfg
from mechaphlowers.core.models.balance.engine import BalanceEngine
from mechaphlowers.core.parameter_measures.papoto import (
    papoto_2_points,
    papoto_validity,
)
from mechaphlowers.core.parameter_measures.pep import compute_parameter as pep
from mechaphlowers.core.parameter_measures.tangential_sighting import (
    compute_parameter__array as tangential_sighting__array,
)
from mechaphlowers.core.parameter_measures.tangential_sighting import (
    compute_parameter__scalar as tangential_sighting__scalar,
)
from mechaphlowers.data.units import convert_angle_to_rad
from mechaphlowers.entities.arrays import CableArray, SectionArray
from mechaphlowers.entities.errors import (
    MeasurementDataNotAvailable,
    MechaphlowersTypeError,
    MechaphlowersValueError,
    MixedScalarAndArrayInputsError,
)
from mechaphlowers.utils import (
    float_to_array,
    is_number,
)

logger = logging.getLogger(__name__)


class ParameterMeasure(ABC):
    """Class to compute measures on parameters.

    The uncertainty calculation can be replaced by a static threshold:
    when `threshold_active` is True, `uncertainty()` returns
    `threshold_value * parameter`. Both properties default to the class settings
    (e.g. `options.measure_uncertainty.papoto`) and can be overridden per instance.
    """

    def __init__(
        self,
        threshold_value: float | None = None,
        threshold_active: bool | None = None,
    ) -> None:
        self._threshold_value: float = (
            threshold_value if threshold_value is not None else 0
        )
        self._threshold_active: bool = (
            threshold_active if threshold_active is not None else False
        )
        raise NotImplementedError("Subclasses must implement the constructor.")

    @property
    def threshold_value(self) -> float:
        """Relative static uncertainty (0.01 means 1% of the parameter)."""
        return self._threshold_value

    @threshold_value.setter
    def threshold_value(self, value: float | None) -> None:
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                "threshold_value must be a non-negative real number."
            )
        self._threshold_value = float(value) if value is not None else 0

    @property
    def threshold_active(self) -> bool:
        """If True, uncertainty() returns the static threshold instead of computing it."""
        return self._threshold_active

    @threshold_active.setter
    def threshold_active(self, value: bool) -> None:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError("threshold_active must be a boolean.")
        self._threshold_active = bool(value)

    def _threshold_uncertainty(self) -> np.ndarray | float:
        """Static uncertainty: threshold_value * parameter (elementwise for arrays)."""
        return self.threshold_value * self.parameter

    @abstractmethod
    def measure_method(self, *args, **kwargs) -> None:
        """Abstract method to be implemented by subclasses."""
        pass

    def uncertainty(self, *args, **kwargs):
        """Method to compute uncertainty."""
        raise NotImplementedError("Uncertainty method not implemented.")

    @property
    def validity(self):
        """Method to compute validity criteria."""
        raise NotImplementedError("Validity criteria method not implemented.")

    def check_validity(self):
        """Method to check validity of the measure."""
        raise NotImplementedError("Check validity method not implemented.")

    @property
    @abstractmethod
    def parameter(self) -> np.ndarray | float:
        """Property to get the computed parameter."""
        pass

    def __call__(self, *args, **kwargs):
        self.measure_method(*args, **kwargs)

    @staticmethod
    def _check_input_measures_are_scalar_or_scalar_like(
        measures: dict[str, np.ndarray | float],
    ) -> dict[str, float]:
        output = {}
        for key, value in measures.items():
            if isinstance(value, np.ndarray) and value.size != 1:
                raise MechaphlowersValueError(
                    "uncertainty() only supports scalar inputs or scalar-like inputs. "
                    "Call measure_method() with proper inputs."
                )
            if isinstance(value, np.ndarray):
                output[key] = value.item()
            else:
                output[key] = value
        return output


class PapotoParameterMeasure(ParameterMeasure):
    """Class to compute PAPOTO parameter measures."""

    validity_criteria = 0.005

    def __init__(
        self,
        threshold_value: float | None = None,
        threshold_active: bool | None = None,
    ) -> None:
        if threshold_active is None:
            self._threshold_active = (
                cfg.measure_uncertainty.papoto.threshold_active
            )
        else:
            self._threshold_active = threshold_active

        if threshold_value is None:
            self._threshold_value = (
                cfg.measure_uncertainty.papoto.threshold_value
            )
        else:
            self._threshold_value = threshold_value

    def measure_method(
        self,
        a: np.ndarray | float,
        HL: np.ndarray | float,
        VL: np.ndarray | float,
        HR: np.ndarray | float,
        VR: np.ndarray | float,
        H1: np.ndarray | float,
        V1: np.ndarray | float,
        H2: np.ndarray | float,
        V2: np.ndarray | float,
        H3: np.ndarray | float,
        V3: np.ndarray | float,
        angle_unit: str = "grad",
    ) -> None:
        """Compute the PAPOTO measure.

        Args:
            a (np.ndarray | float | int): Length of the span
            HL (np.ndarray | float | int): horizontal angle of the left part of the span
            VL (np.ndarray | float | int): vertical angle of the left part of the span
            HR (np.ndarray | float | int): horizontal angle of the right part of the span
            VR (np.ndarray | float | int): vertical angle of the right part of the span
            H1 (np.ndarray | float | int): horizontal angle of point 1
            V1 (np.ndarray | float | int): vertical angle of point 1
            H2 (np.ndarray | float | int): horizontal angle of point 2
            V2 (np.ndarray | float | int): vertical angle of point 2
            H3 (np.ndarray | float | int): horizontal angle of point 3
            V3 (np.ndarray | float | int): vertical angle of point 3
            angle_unit (str): unit of the angles. Default is "grad".

        Returns:
            None
        """
        logger.debug("Start running PapotoParameterMeasure.measure_method()")

        self.a = a
        self._base_measures = {
            "HL": HL,
            "VL": VL,
            "HR": HR,
            "VR": VR,
            "H1": H1,
            "V1": V1,
            "H2": H2,
            "V2": V2,
            "H3": H3,
            "V3": V3,
        }

        self.measures = float_to_array(dict(self._base_measures))
        self.angle_unit = angle_unit
        measures_converted = self.input_conversion(self.measures)
        measures_converted["a"] = a

        (
            self._parameter,
            self._validity,
            self.parameter_1_2,
            self.parameter_2_3,
            self.parameter_1_3,
        ) = self.compute_papoto(measures_converted)
        logger.debug("PapotoParameterMeasure.measure_method() ended")

    def compute_papoto(
        self, measures_converted
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute the PAPOTO parameter and validity from the converted measures.

        Assumes that measures_converted contains the following keys: 'a', 'HL', 'VL', 'HR', 'VR', 'H1', 'V1', 'H2', 'V2', 'H3', 'V3'.

        Args:
            measures_converted (dict): dictionary of converted measures

        Returns:
                mean_parameter (np.ndarray): mean of the three PAPOTO parameters computed from the three pairs of points (1-2, 2-3, 1-3)
                validity (np.ndarray): validity criteria computed from the three PAPOTO parameters
                parameter_1_2 (np.ndarray): PAPOTO parameter computed from points 1 and 2
                parameter_2_3 (np.ndarray): PAPOTO parameter computed from points 2 and 3
                parameter_1_3 (np.ndarray): PAPOTO parameter computed from points 1 and 3
        """

        parameter_1_2 = papoto_2_points(
            **self.select_points_in_dict(1, 2, measures_converted)
        )
        parameter_2_3 = papoto_2_points(
            **self.select_points_in_dict(2, 3, measures_converted)
        )
        parameter_1_3 = papoto_2_points(
            **self.select_points_in_dict(1, 3, measures_converted)
        )
        mean_parameter = np.mean(
            np.array([parameter_1_2, parameter_2_3, parameter_1_3]),
            axis=0,
        )
        validity = papoto_validity(parameter_1_2, parameter_2_3, parameter_1_3)
        return (
            mean_parameter,
            validity,
            parameter_1_2,
            parameter_2_3,
            parameter_1_3,
        )

    @staticmethod
    def select_points_in_dict(point_1, point_2, data):
        """Select points from the input array."""
        output_data = {
            key: value
            for key, value in data.items()
            if key not in ('H1', 'V1', 'H2', 'V2', 'H3', 'V3')
        }
        output_data["H1"], output_data["V1"] = (
            data[f"H{point_1}"],
            data[f"V{point_1}"],
        )
        output_data["H2"], output_data["V2"] = (
            data[f"H{point_2}"],
            data[f"V{point_2}"],
        )
        return output_data

    def input_conversion(self, data: dict) -> dict:
        """Convert inputs to the required format."""
        for key, value in data.items():
            data[key] = convert_angle_to_rad(value, self.angle_unit)
        return data

    @property
    def validity(self):
        return self._validity

    def check_validity(self):
        """Check the validity of the measure."""
        return self._validity < self.validity_criteria

    @property
    def parameter(self) -> np.ndarray | float:
        return self._parameter

    def uncertainty(self) -> np.ndarray | float:
        """Estimate uncertainty on the PAPOTO parameter.

        If `threshold_active` is True, `threshold_value * parameter` is returned
        (scalar or array like the parameter). Otherwise, the uncertainty is estimated
        with `monte_carlo_uncertainty()` using the `options.measure_uncertainty.papoto`
        settings, and is twice the standard deviation of the valid draws
        (`2 * std_parameter_valid_values`).

        Returns:
            np.ndarray | float: Twice the standard deviation of the valid draws,
                or the static uncertainty if `threshold_active` is True.

        Raises:
            MeasurementDataNotAvailable: If measure_method() has not been called first.
        """
        if not hasattr(self, 'measures'):
            raise MeasurementDataNotAvailable(
                "measure_method() must be called before uncertainty()."
            )

        if self.threshold_active:
            return self._threshold_uncertainty()

        papoto_config = cfg.measure_uncertainty.papoto
        monte_carlo_results = self.monte_carlo_uncertainty(
            draw_number=papoto_config.draw_number,
            angle_error=papoto_config.angle_error,
            seed=papoto_config.seed,
        )
        uncertainty_output = (
            2 * monte_carlo_results["std_parameter_valid_values"]
        )
        return uncertainty_output

    def monte_carlo_uncertainty(
        self,
        draw_number: int,
        angle_error: float,
        seed: int | None,
    ) -> dict:
        """Estimate uncertainty on the PAPOTO parameter using Monte Carlo method.

        Args:
            draw_number (int): Number of Monte Carlo random draws.
            angle_error (float): Magnitude of angle measurement error (uniform in
                [-angle_error, +angle_error]).
            seed (int): Seed of the random number generator.

        Returns:
            dict: Dictionary with statistics over valid and non-valid draws.

        Raises:
            MeasurementDataNotAvailable: If measure_method() has not been called first.
        """

        # ===== Check inputs =====

        if not hasattr(self, 'measures'):
            raise MeasurementDataNotAvailable(
                "measure_method() must be called before monte_carlo_uncertainty()."
            )

        self._validate_inputs_uncertainty(draw_number, angle_error)

        _draw_number: int = int(draw_number)
        _angle_error: float = float(angle_error)  # type: ignore[arg-type]

        # ===== Monte Carlo simulation =====

        rng = np.random.default_rng(seed)
        angle_keys = self._base_measures.keys()

        perturbed_converted: dict = {}
        for key in angle_keys:
            random_angle = (
                _angle_error * 2 * rng.random(_draw_number) - _angle_error
            )
            perturbed_converted[key] = (
                np.asarray(self._base_measures[key], dtype=float)
                + random_angle
            )

        self.input_conversion(perturbed_converted)
        perturbed_converted['a'] = self.a

        # Save intermediates from measure_method, compute_papoto overwrites them
        perturbed_parameter, validity, _, _, _ = self.compute_papoto(
            perturbed_converted
        )

        # ===== Post processing results =====
        results = self._post_process_uncertainty(perturbed_parameter, validity)

        return results

    def _post_process_uncertainty(self, perturbed_parameter, validity):
        non_valid_mask = ~(validity < self.validity_criteria)

        valid_parameter = perturbed_parameter[~non_valid_mask]
        non_valid_parameter = perturbed_parameter[non_valid_mask]

        mean_valid = (
            np.mean(valid_parameter) if len(valid_parameter) > 0 else np.nan
        )
        std_valid = (
            np.std(valid_parameter) if len(valid_parameter) > 0 else np.nan
        )
        min_valid = (
            np.min(valid_parameter) if len(valid_parameter) > 0 else np.nan
        )
        max_valid = (
            np.max(valid_parameter) if len(valid_parameter) > 0 else np.nan
        )

        mean_non_valid = (
            np.mean(non_valid_parameter)
            if len(non_valid_parameter) > 0
            else np.nan
        )
        std_non_valid = (
            np.std(non_valid_parameter)
            if len(non_valid_parameter) > 0
            else np.nan
        )

        return {
            'mean_parameter_valid_values': mean_valid,
            'std_parameter_valid_values': std_valid,
            'min_parameter_valid_values': min_valid,
            'max_parameter_valid_values': max_valid,
            'parameter_by_span_length': mean_valid / self.a,
            'number_non_valid_values': int(np.sum(non_valid_mask)),
            'mean_non_valid_values': mean_non_valid,
            'std_non_valid_values': std_non_valid,
            'min_all_values': np.min(perturbed_parameter),
            'max_all_values': np.max(perturbed_parameter),
        }

    def _validate_inputs_uncertainty(self, draw_number, angle_error):
        self._check_input_measures_are_scalar_or_scalar_like(
            self._base_measures
        )
        if (
            isinstance(draw_number, bool)
            or not isinstance(draw_number, (int, np.integer))
            or draw_number <= 0
        ):
            raise ValueError("draw_number must be a positive integer.")

        if (
            isinstance(angle_error, bool)
            or not isinstance(
                angle_error, (int, float, np.floating, np.integer)
            )
            or angle_error < 0
        ):
            raise ValueError("angle_error must be a non-negative real number.")


class PepParameterMeasure(ParameterMeasure):
    def __init__(
        self,
        threshold_value: float | None = None,
        threshold_active: bool | None = None,
    ) -> None:
        if threshold_active is None:
            self._threshold_active = (
                cfg.measure_uncertainty.pep.threshold_active
            )
        else:
            self._threshold_active = threshold_active

        if threshold_value is None:
            self._threshold_value = cfg.measure_uncertainty.pep.threshold_value
        else:
            self._threshold_value = threshold_value
        self.validity_criteria = (
            options.measure_uncertainty.pep.validity_criteria
        )

    def measure_method(
        self,
        span_length: float,
        elevation_difference: float,
        x1: float,
        z1: float,
        x2: float,
        z2: float,
        x3: float,
        z3: float,
    ) -> None:
        """
        Compute the cable parameter from 3 points of the cable, using the Pep method.

        xi, zi are the coordinates of each measured point. They must be in the span frame.
        (Typically, xi is positive and zi is negative.)

        This method is only valid if there was little to no wind during the measurements.
        The 3 measured points should be close to the lowest point of the cable.

        Returns:
            None

        The computed parameter and the intermediate results are available through the `.parameter`, `.p1`, `.p2` and
        `.p3` attributes. The maximum relative error (i.e. the maximum difference between the results computed from each
        measured point) is available through the `.relative_error` attribute.
        """
        logger.debug("Start running PepParameterMeasure.measure_method()")
        self.p1, self.p2, self.p3, self._parameter, self.relative_error = pep(
            span_length, elevation_difference, x1, z1, x2, z2, x3, z3
        )
        logger.debug("PepParameterMeasure.measure_method() ended")

    @property
    def parameter(self) -> float:
        return self._parameter

    def uncertainty(self) -> np.ndarray | float:
        """Return the absolute uncertainty of the PEP parameter.

        By default, this is the maximum pairwise relative error between the
        three parameter estimates multiplied by their mean. If
        `threshold_active` is True, `threshold_value * parameter` is returned
        instead. The threshold does not affect validity.

        Raises:
            MeasurementDataNotAvailable: If measure_method() has not been called first.
        """
        if not hasattr(self, '_parameter'):
            raise MeasurementDataNotAvailable(
                "measure_method() must be called before uncertainty()."
            )
        if self.threshold_active:
            return self._threshold_uncertainty()
        return self.relative_error * self.parameter

    @property
    def validity(self):
        return self.relative_error < self.validity_criteria

    def check_validity(self) -> float:
        return self.validity


class TangentialSightingParameterMeasure(ParameterMeasure):
    """Class to compute a parameter using the tangential sighting method."""

    def __init__(
        self,
        threshold_value: float | None = None,
        threshold_active: bool | None = None,
    ) -> None:
        if threshold_value is None:
            self._threshold_value = (
                cfg.measure_uncertainty.tangential_sighting.threshold_value
            )
        else:
            self._threshold_value = threshold_value
        if threshold_active is None:
            self._threshold_active = (
                cfg.measure_uncertainty.tangential_sighting.threshold_active
            )
        else:
            self._threshold_active = threshold_active

    @overload
    def measure_method(
        self,
        angle_to_cable_tangent: float,
        angle_to_left_support: float,
        angle_to_right_support: float,
        span_length: float,
        input_height: float,
        distance: float,
        angle_unit: str = "grad",
    ) -> None: ...

    @overload
    def measure_method(
        self,
        angle_to_cable_tangent: np.ndarray,
        angle_to_left_support: np.ndarray,
        angle_to_right_support: np.ndarray,
        span_length: np.ndarray,
        input_height: np.ndarray,
        distance: np.ndarray,
        angle_unit: str = "grad",
    ) -> None: ...

    def measure_method(
        self,
        angle_to_cable_tangent: np.ndarray | float,
        angle_to_left_support: np.ndarray | float,
        angle_to_right_support: np.ndarray | float,
        span_length: np.ndarray | float,
        input_height: np.ndarray | float,
        distance: np.ndarray | float,
        angle_unit: str = "grad",
    ) -> None:
        """Compute a parameter using the tangential sighting method.

        Args:
            angle_to_cable_tangent (np.ndarray | float | int): angle between the vertical and the tangent to the cable.
            angle_to_left_support (np.ndarray | float | int): angle between the vertical and the left hanging point (very roughly the top of the left
                support).
            angle_to_right_support (np.ndarray | float | int): angle between the vertical and the right hanging point (very roughly the top of the
                right support).
            span_length (np.ndarray | float | int): length of the span.
            input_height (np.ndarray | float | int): should only be provided if the sighting device is right below (or in rare cases above) the left
                support. This is the distance between the sighting device and the left hanging point. Else it should be
                zero.
            distance (np.ndarray | float | int): distance between the left support and the sighting device (horizontal projection). Positive if the
                sighting device is between the supports, negative if it is left of the left support.
            angle_unit (str): unit of the angles. Default is "grad".

        All angles are not oriented. They must be between 0 and Pi rad (0 and 200 grad).

        Returns:
            None. The computed parameter is available through the `parameter` property.

        Raises:
            ShapeError:
                if arguments (other than angle_unit) are arrays with different shapes,
            MechaphlowersTypeError:
                if an argument (other than angle_unit) is neither a float (int or float) nor an array,
            MixedScalarAndArrayInputsError:
                if arguments (other than angle_unit) mix scalars and arrays,
            InputAngleNotInRangeError:
                if any of the angles is not between 0 and Pi,
            MechaphlowersValueError:
                if angle_to_cable_tangent is zero,
                if span_length is negative or zero,
                if input_height is strictly negative,
                if both distance and input_height are zero (in which case we don't have enough information to compute
                the parameter),
                if both distance and input_height are provided, non-zero and not nan,
                if distance isn't zero, and angle_to_left_support is zero (geometrically impossible).
            ConvergenceError:
                if the computation of the parameter fails to converge.
        """
        self._check_arguments_are_either_all_scalars_or_all_arrays(
            angle_to_cable_tangent,
            angle_to_left_support,
            angle_to_right_support,
            distance,
            input_height,
            span_length,
        )

        angle_to_cable_tangent = convert_angle_to_rad(  # type: ignore
            angle_to_cable_tangent,
            angle_unit,
        )
        angle_to_left_support = convert_angle_to_rad(  # type: ignore
            angle_to_left_support,
            angle_unit,
        )
        angle_to_right_support = convert_angle_to_rad(  # type: ignore
            angle_to_right_support,
            angle_unit,
        )

        self.measures_converted = {
            "angle_to_cable_tangent": angle_to_cable_tangent,
            "angle_to_left_support": angle_to_left_support,
            "angle_to_right_support": angle_to_right_support,
            "span_length": span_length,
            "input_height": input_height,
            "distance": distance,
        }

        if isinstance(angle_to_cable_tangent, np.ndarray):
            self._parameter = tangential_sighting__array(
                angle_to_cable_tangent,
                angle_to_left_support,  # type: ignore
                angle_to_right_support,  # type: ignore
                span_length,  # type: ignore
                input_height,  # type: ignore
                distance,  # type: ignore
            )
        else:
            self._parameter = tangential_sighting__scalar(
                angle_to_cable_tangent,  # type: ignore
                angle_to_left_support,  # type: ignore
                angle_to_right_support,  # type: ignore
                span_length,  # type: ignore
                input_height,  # type: ignore
                distance,  # type: ignore
            )

    @staticmethod
    def _check_arguments_are_either_all_scalars_or_all_arrays(
        angle_to_cable_tangent: np.ndarray[Any, Any] | float | int,
        angle_to_left_support: np.ndarray[Any, Any] | float | int,
        angle_to_right_support: np.ndarray[Any, Any] | float | int,
        distance: np.ndarray[Any, Any] | float | int,
        input_height: np.ndarray[Any, Any] | float | int,
        span_length: np.ndarray[Any, Any] | float | int,
    ):
        kwargs = {
            "angle_to_cable_tangent": angle_to_cable_tangent,
            "angle_to_left_support": angle_to_left_support,
            "angle_to_right_support": angle_to_right_support,
            "span_length": span_length,
            "input_height": input_height,
            "distance": distance,
        }

        if isinstance(angle_to_cable_tangent, np.ndarray):
            for key, value in kwargs.items():
                if not isinstance(value, np.ndarray):
                    raise MixedScalarAndArrayInputsError(
                        f"Arguments of TangentialSightingParameterMeasure.measure_method must either all be scalars or all be arrays.\n"
                        f"Got 'angle_to_cable_tangent' of type {type(angle_to_cable_tangent).__name__} and '{key}' of type {type(value).__name__}."
                    )
        elif is_number(angle_to_cable_tangent):
            for key, value in kwargs.items():
                if not is_number(value):
                    raise MixedScalarAndArrayInputsError(
                        f"Arguments of TangentialSightingParameterMeasure.measure_method must either all be scalars or all be arrays.\n"
                        f"Got 'angle_to_cable_tangent' of type {type(angle_to_cable_tangent).__name__} and '{key}' of type {type(value).__name__}."
                    )
        else:
            raise MechaphlowersTypeError(
                "Arguments of TangentialSightingParameterMeasure.measure_method must be scalars or arrays.\n"
                "Got 'angle_to_cable_tangent' of type {type(angle_to_cable_tangent).__name__}"
            )

    @property
    def parameter(self) -> np.ndarray | float:
        return self._parameter

    def absolute_uncertainty(self) -> float:
        """Returns the absolute uncertainty of the parameter, computed using the GUM method.

        Raises MechaphlowersValueError if the input measures are not scalar or scalar-like.
        Raises MeasurementDataNotAvailable if measure_method() has not been called before.
        """
        if not hasattr(self, 'measures_converted'):
            raise MeasurementDataNotAvailable(
                "measure_method() must be called before uncertainty()."
            )
        return self.error_from_gum()

    def error_from_gum(self) -> float:
        # We only support uncertainty computation for scalar inputs
        scalar_measures = self._check_input_measures_are_scalar_or_scalar_like(
            self.measures_converted,
        )

        if (
            np.isnan(scalar_measures["distance"])
            or scalar_measures["distance"] == 0
        ):  # sighting device at left support
            return _absolute_uncertainty_from_gum_method(
                tangential_sighting__scalar,
                f_kwargs=scalar_measures,
                variable_uncertainties={
                    "angle_to_cable_tangent": cfg.measure_uncertainty.angle_uncertainty,
                    "angle_to_right_support": cfg.measure_uncertainty.angle_uncertainty,
                    "span_length": cfg.measure_uncertainty.span_length_uncertainty,
                    "input_height": cfg.measure_uncertainty.input_length_uncertainty,
                },
            )
        else:  # sighting device not at left support (inside or outside the span)
            return _absolute_uncertainty_from_gum_method(
                tangential_sighting__scalar,
                f_kwargs=scalar_measures,
                variable_uncertainties={
                    "angle_to_cable_tangent": cfg.measure_uncertainty.angle_uncertainty,
                    "angle_to_left_support": cfg.measure_uncertainty.angle_uncertainty,
                    "angle_to_right_support": cfg.measure_uncertainty.angle_uncertainty,
                    "span_length": cfg.measure_uncertainty.span_length_uncertainty,
                    "distance": cfg.measure_uncertainty.distance_uncertainty,
                },
            )

    def relative_uncertainty(self) -> float:
        """Returns the relative uncertainty of the parameter, computed using the GUM method.

        Raises MechaphlowersValueError if the input measures are not scalar or scalar-like.
        Raises MeasurementDataNotAvailable if measure_method() has not been called before.
        """
        absolute_uncertainty = self.absolute_uncertainty()
        if isinstance(self.parameter, np.ndarray):
            parameter = self.parameter.item()  # type: ignore
        else:
            parameter = self.parameter
        return absolute_uncertainty / parameter  # type: ignore

    def uncertainty(self) -> np.ndarray | float:
        """Returns the absolute uncertainty of the parameter, computed using the GUM method.

        If `threshold_active` is True, GUM is bypassed and `threshold_value * parameter`
        is returned instead (scalar or array like the parameter). This does not
        affect `relative_uncertainty()` nor `check_validity()`.

        Raises MechaphlowersValueError if the input measures are not scalar or scalar-like
        (only when the threshold is not active).
        Raises MeasurementDataNotAvailable if measure_method() has not been called before.
        """
        if self.threshold_active:
            if not hasattr(self, 'measures_converted'):
                raise MeasurementDataNotAvailable(
                    "measure_method() must be called before uncertainty()."
                )
            return self._threshold_uncertainty()
        return self.absolute_uncertainty()

    def check_validity(self) -> bool:
        """Returns True if the parameter is valid, False otherwise.

        The parameter is considered valid if its relative uncertainty is below a certain threshold.
        """
        return (
            self.relative_uncertainty()
            <= cfg.measure_uncertainty.max_accepted_uncertainty
        )


def param_calibration(
    measured_parameter: float,
    measured_temperature: float,
    section_array: SectionArray,
    cable_array: CableArray,
    span_index: int,
    sagging_temperature: float = 15.0,
) -> float:
    """Compute an approximation of the parameter at sagging temperature (usually 15 degrees Celsius), based on the measured parameter, at a given temperature.

    This approximation is computed using only one loop of a Newton-Raphson method, more precision is not needed.

    This method only works for one span at a time, so span index must be provided.

    Args:
        measured_parameter (float): parameter value measured, using papoto method usually
        measured_temperature (float): temperature at which the parameter was measured
        section_array (SectionArray): Section array
        cable_array (CableArray): Cable array
        span_index (int): index of the span to compute the parameter for
        sagging_temperature (float): temperature at which the parameter is computed. Defaults to 15.0 degrees Celsius.
    """

    logger.debug("Start running param_calibration()")
    _ZETA = options.solver.param_calibration_zeta

    def compute_parameter(
        sagging_parameter: float,
        sagging_temperature: float,
        new_temperature: float,
    ):
        section_array.set_sagging_parameter(sagging_parameter)
        section_array.set_sagging_temperature(sagging_temperature)
        balance_engine = BalanceEngine(
            cable_array=cable_array, section_array=section_array
        )
        balance_engine.solve_adjustment()
        balance_engine.solve_change_state(new_temperature=new_temperature)
        return balance_engine.parameter[span_index]

    # first estimation of the parameter at sagging temperature
    param_approx = compute_parameter(
        measured_parameter, measured_temperature, sagging_temperature
    )

    # computing the delta function to be zeroed
    parameter_mes_0 = compute_parameter(
        param_approx, sagging_temperature, measured_temperature
    )
    delta = parameter_mes_0 - measured_parameter

    # computing derivative by finite difference
    parameter_mes_1 = compute_parameter(
        param_approx + _ZETA, sagging_temperature, measured_temperature
    )
    delta_1 = parameter_mes_1 - measured_parameter
    derivative = (delta_1 - delta) / _ZETA

    # derivative == 0 means we got the exact solution, avoid division by zero
    if derivative != 0:
        # newton-raphson update
        param_approx = param_approx - delta / derivative
    logger.debug(f"param_calibration() finished, param found: {param_approx}")
    return param_approx


def _approx_partial_derivative(
    f: Callable,
    variable_name: str,
    kwargs: dict[str, Any],
) -> float:
    """Returns a partial derivative of the input function computed using centered approximation.

    Example:

        >>> def f(x, y):
        ...     return x**2 + y**2
        >>> _approx_partial_derivative(f, "x", {"x": 1, "y": 2})
        2.0
    """
    if variable_name not in kwargs:
        raise ValueError(f"Variable {variable_name} not found in kwargs")
    kwargs = kwargs.copy()
    variable_value = kwargs.pop(variable_name)
    step = cfg.measure_uncertainty.step_for_approx_derivative
    return (
        f(
            **kwargs,
            **{variable_name: variable_value + step},
        )
        - f(
            **kwargs,
            **{variable_name: variable_value - step},
        )
    ) / (2 * step)


def _absolute_uncertainty_from_gum_method(
    f: Callable,
    f_kwargs: dict[str, Any],
    variable_uncertainties: dict[str, float],
) -> float:
    """Returns the absolute uncertainty of a function computed using the GUM method.

    Args:
        f: The function to compute the uncertainty of.
        f_kwargs: The keyword arguments to pass to f.
        variable_uncertainties: The uncertainties of the variables.
            Note: some variables may not have an uncertainty and be omitted in this argument.

    Example:
        >>> def f(x, y):
        ...     return x**2 + y**2
        >>> _absolute_uncertainty_from_gum_method(
        ...     f, {"x": 1, "y": 2}, {"x": 0.1, "y": 0.2}
        ... )
        np.float64(0.8246211251526301)
        >>> _absolute_uncertainty_from_gum_method(
        ...     f,
        ...     {"x": 1, "y": 2},
        ...     {"y": 0.2},
        ... )
        np.float64(0.8000000000230046)
    """
    square_uncertainty = sum(
        _approx_partial_derivative(
            f,
            variable_name,
            f_kwargs,
        )
        ** 2
        * variable_uncertainty**2
        for variable_name, variable_uncertainty in variable_uncertainties.items()
    )
    return np.sqrt(square_uncertainty)
