# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0


import logging

import numpy as np
import pytest

from mechaphlowers.config import options
from mechaphlowers.data.measures import (
    PapotoParameterMeasure,
    PepParameterMeasure,
    TangentialSightingParameterMeasure,
    param_calibration,
)
from mechaphlowers.entities.arrays import CableArray, SectionArray
from mechaphlowers.entities.errors import (
    ConvergenceError,
    MeasurementDataNotAvailable,
    MechaphlowersTypeError,
    MechaphlowersValueError,
    MixedScalarAndArrayInputsError,
    ShapeError,
)

PAPOTO_INPUTS = dict(
    a=498.565922913587,
    HL=0.0,
    VL=97.4327311161033,
    HR=162.614599621714,
    VR=88.6907631859419,
    H1=5.1134354937127,
    V1=98.4518011880176,
    H2=19.6314054626454,
    V2=97.6289296721015,
    H3=97.1475339907774,
    V3=87.9335010245142,
)


def test_papoto_floats():
    a = 498.565922913587
    HL = 0.0
    VL = 97.4327311161033
    HR = 162.614599621714
    VR = 88.6907631859419
    H1 = 5.1134354937127
    V1 = 98.4518011880176
    H2 = 19.6314054626454
    V2 = 97.6289296721015
    H3 = 97.1475339907774
    V3 = 87.9335010245142

    papoto = PapotoParameterMeasure()
    papoto(
        a=a,
        HL=HL,
        VL=VL,
        HR=HR,
        VR=VR,
        H1=H1,
        V1=V1,
        H2=H2,
        V2=V2,
        H3=H3,
        V3=V3,
    )
    np.testing.assert_allclose(
        papoto.parameter, np.array([2000, np.nan]), atol=1.0
    )
    np.testing.assert_allclose(
        papoto.parameter_1_2, np.array([1999.78, np.nan]), atol=0.1
    )
    np.testing.assert_allclose(
        papoto.validity, np.array([8.85880213e-05, np.nan]), atol=1e-5
    )
    np.testing.assert_allclose(
        papoto.check_validity(), np.array([True, False]), atol=0.1
    )


def test_papoto_parameter_measure():
    a = np.array([498.565922913587, np.nan])
    HL = np.array([0.0, np.nan])
    VL = np.array([97.4327311161033, np.nan])
    HR = np.array([162.614599621714, np.nan])
    VR = np.array([88.6907631859419, np.nan])
    H1 = np.array([5.1134354937127, np.nan])
    V1 = np.array([98.4518011880176, np.nan])
    H2 = np.array([19.6314054626454, np.nan])
    V2 = np.array([97.6289296721015, np.nan])
    H3 = np.array([97.1475339907774, np.nan])
    V3 = np.array([87.9335010245142, np.nan])

    papoto = PapotoParameterMeasure()
    papoto(
        a=a,
        HL=HL,
        VL=VL,
        HR=HR,
        VR=VR,
        H1=H1,
        V1=V1,
        H2=H2,
        V2=V2,
        H3=H3,
        V3=V3,
    )

    np.testing.assert_allclose(
        papoto.parameter, np.array([2000, np.nan]), atol=1.0
    )
    np.testing.assert_allclose(
        papoto.parameter_1_2, np.array([1999.78, np.nan]), atol=0.1
    )
    np.testing.assert_allclose(
        papoto.validity, np.array([8.85880213e-05, np.nan]), atol=1e-5
    )
    np.testing.assert_allclose(
        papoto.check_validity(), np.array([True, False]), atol=0.1
    )


def test_select_points_in_dict():
    # Prepare mock data
    data = {
        "a": np.array([1]),
        "HL": np.array([2]),
        "VL": np.array([3]),
        "HR": np.array([4]),
        "VR": np.array([5]),
        "H1": np.array([10]),
        "V1": np.array([11]),
        "H2": np.array([20]),
        "V2": np.array([21]),
        "H3": np.array([30]),
        "V3": np.array([31]),
    }

    # Select points 1 and 3
    result = PapotoParameterMeasure.select_points_in_dict(1, 3, data)

    # Check that only H1/V1 and H3/V3 are present, and H2/V2 are replaced
    assert result["H1"].tolist() == [10]
    assert result["V1"].tolist() == [11]
    assert result["H2"].tolist() == [30]
    assert result["V2"].tolist() == [31]
    # Other keys should be present and unchanged
    assert result["a"].tolist() == [1]
    assert result["HL"].tolist() == [2]
    assert result["VL"].tolist() == [3]
    assert result["HR"].tolist() == [4]
    assert result["VR"].tolist() == [5]
    # H3/V3 should not be present as keys
    assert "H3" not in result
    assert "V3" not in result

    # Select points 2 and 1
    result2 = PapotoParameterMeasure.select_points_in_dict(2, 1, data)
    assert result2["H1"].tolist() == [20]
    assert result2["V1"].tolist() == [21]
    assert result2["H2"].tolist() == [10]
    assert result2["V2"].tolist() == [11]


def test_parameter_15_deg(
    section_array_complete: SectionArray, cable_array_AM600: CableArray
):
    # checks that no error is raised
    param_calibration(
        2000, 60, section_array_complete, cable_array_AM600, span_index=0
    )

    param_calibration(
        2000, 60, section_array_complete, cable_array_AM600, span_index=1
    )

    param_calibration(
        2000, 60, section_array_complete, cable_array_AM600, span_index=2
    )


EXPECTED_UNCERTAINTY_KEYS = {
    'mean_parameter_valid_values',
    'std_parameter_valid_values',
    'min_parameter_valid_values',
    'max_parameter_valid_values',
    'parameter_by_span_length',
    'number_non_valid_values',
    'mean_non_valid_values',
    'std_non_valid_values',
    'min_all_values',
    'max_all_values',
}


def test_uncertainty_raises_before_measure_method():
    """uncertainty() must raise MeasurementDataNotAvailable if measure_method() not called first."""
    papoto = PapotoParameterMeasure()
    with pytest.raises(MeasurementDataNotAvailable):
        papoto.uncertainty()


def test_uncertainty_returns_expected_keys():
    """uncertainty() must return a dict with all expected keys."""
    papoto = PapotoParameterMeasure()
    papoto(**PAPOTO_INPUTS)
    result = papoto.monte_carlo_uncertainty(
        draw_number=100, angle_error=0.01, seed=42
    )
    assert isinstance(result, dict)
    assert set(result.keys()) == EXPECTED_UNCERTAINTY_KEYS


def test_uncertainty_number_non_valid_is_int():
    """number_non_valid_values must be an integer."""
    papoto = PapotoParameterMeasure()
    papoto(**PAPOTO_INPUTS)
    result = papoto.monte_carlo_uncertainty(
        draw_number=100, angle_error=0.01, seed=42
    )
    assert isinstance(result['number_non_valid_values'], int)


def test_uncertainty_uses_papoto_config_for_monte_carlo(monkeypatch):
    """uncertainty() must run the Monte Carlo with the papoto config values."""
    monkeypatch.setattr(options.measure_uncertainty.papoto, "draw_number", 50)
    monkeypatch.setattr(
        options.measure_uncertainty.papoto, "angle_error", 0.02
    )
    monkeypatch.setattr(options.measure_uncertainty.papoto, "seed", 7)
    papoto = PapotoParameterMeasure()
    papoto(**PAPOTO_INPUTS)

    result = papoto.uncertainty()

    expected = papoto.monte_carlo_uncertainty(
        draw_number=50, angle_error=0.02, seed=7
    )
    assert result == 2 * expected["std_parameter_valid_values"]


def test_uncertainty_valid_values_consistent():
    """mean/std/min/max over valid draws must be internally consistent."""
    papoto = PapotoParameterMeasure()
    papoto(**PAPOTO_INPUTS)

    result = papoto.monte_carlo_uncertainty(
        draw_number=500, angle_error=0.01, seed=42
    )

    assert (
        result['min_parameter_valid_values']
        <= result['mean_parameter_valid_values']
    )
    assert (
        result['mean_parameter_valid_values']
        <= result['max_parameter_valid_values']
    )
    assert result['std_parameter_valid_values'] >= 0
    assert result['min_all_values'] <= result['max_all_values']


def test_uncertainty_parameter_by_span_length():
    """parameter_by_span_length must equal mean_valid / a."""
    papoto = PapotoParameterMeasure()
    papoto(**PAPOTO_INPUTS)
    result = papoto.monte_carlo_uncertainty(
        draw_number=200, angle_error=0.01, seed=42
    )
    expected = result['mean_parameter_valid_values'] / PAPOTO_INPUTS['a']
    np.testing.assert_allclose(result['parameter_by_span_length'], expected)


def test_uncertainty_non_valid_nan_when_all_valid():
    """When all draws are valid, non-valid stats should be NaN."""
    papoto = PapotoParameterMeasure()
    papoto(**PAPOTO_INPUTS)

    # Use angle_error=0 so all draws are identical and valid
    result = papoto.monte_carlo_uncertainty(
        draw_number=200, angle_error=0, seed=42
    )

    assert result['number_non_valid_values'] == 0
    assert np.isnan(result['mean_non_valid_values'])
    assert np.isnan(result['std_non_valid_values'])


@pytest.mark.parametrize("bad_draw_number", [0, -1, 1.5, "100", True, None])
def test_uncertainty_invalid_draw_number(bad_draw_number):
    """draw_number must be a positive integer; anything else raises ValueError."""
    papoto = PapotoParameterMeasure()
    papoto(**PAPOTO_INPUTS)
    with pytest.raises(ValueError, match="draw_number"):
        papoto.monte_carlo_uncertainty(
            draw_number=bad_draw_number, angle_error=0.01, seed=42
        )


@pytest.mark.parametrize(
    "bad_angle_error", [-0.01, -1, "0.01", True, None, [0.01]]
)
def test_uncertainty_invalid_angle_error(bad_angle_error):
    """angle_error must be a non-negative real scalar; anything else raises ValueError."""
    papoto = PapotoParameterMeasure()
    papoto(**PAPOTO_INPUTS)
    with pytest.raises(ValueError, match="angle_error"):
        papoto.monte_carlo_uncertainty(
            draw_number=100, angle_error=bad_angle_error, seed=42
        )


def test_threshold_defaults_and_instance_override(monkeypatch):
    papoto = PapotoParameterMeasure()
    assert papoto.threshold_value == 0.01
    assert papoto.threshold_active is False

    # Instance override wins over config
    monkeypatch.setattr(
        options.measure_uncertainty.papoto, "threshold_value", 0.02
    )
    monkeypatch.setattr(
        options.measure_uncertainty.papoto, "threshold_active", True
    )
    papoto = PapotoParameterMeasure()
    assert papoto.threshold_value == 0.02
    assert papoto.threshold_active is True
    papoto.threshold_value = 0.05
    papoto.threshold_active = False
    assert papoto.threshold_value == 0.05
    assert papoto.threshold_active is False
    # None as threshold_value resets to 0, threshold_active must be a boolean
    papoto.threshold_value = None
    assert papoto.threshold_value == 0
    with pytest.raises(ValueError, match="threshold_active"):
        papoto.threshold_active = None


def test_threshold_config_is_specific_per_class(monkeypatch):
    monkeypatch.setattr(
        options.measure_uncertainty.papoto, "threshold_value", 0.03
    )
    monkeypatch.setattr(
        options.measure_uncertainty.tangential_sighting,
        "threshold_active",
        True,
    )
    papoto = PapotoParameterMeasure()
    tangential_sighting = TangentialSightingParameterMeasure()
    assert papoto.threshold_value == 0.03
    assert papoto.threshold_active is False
    assert tangential_sighting.threshold_value == 0.01
    assert tangential_sighting.threshold_active is True


@pytest.mark.parametrize("bad_value", [-0.1, "0.01", True, [0.01], np.nan])
def test_threshold_value_invalid(bad_value):
    with pytest.raises(ValueError, match="threshold_value"):
        PapotoParameterMeasure().threshold_value = bad_value


@pytest.mark.parametrize("bad_value", [1, "True", 0.5])
def test_threshold_active_invalid(bad_value):
    with pytest.raises(ValueError, match="threshold_active"):
        PapotoParameterMeasure().threshold_active = bad_value


def test_papoto_uncertainty_threshold_bypasses_monte_carlo():
    papoto = PapotoParameterMeasure()
    papoto(**PAPOTO_INPUTS)
    parameter, validity = papoto.parameter, papoto.validity
    papoto.threshold_active = True
    papoto.threshold_value = 0.02

    # Monte Carlo arguments come from the config and are not used when the threshold is active
    result = papoto.uncertainty()

    np.testing.assert_allclose(result, 0.02 * parameter)
    assert papoto.parameter is parameter
    assert papoto.validity is validity


def test_papoto_uncertainty_threshold_array_inputs():
    papoto = PapotoParameterMeasure()
    papoto(
        **{
            key: np.array([value, value * 1.01])
            for key, value in PAPOTO_INPUTS.items()
        }
    )
    papoto.threshold_active = True

    result = papoto.uncertainty()

    if isinstance(result, np.ndarray):
        assert result.shape == (2,)
    np.testing.assert_allclose(result, 0.01 * papoto.parameter)


def test_papoto_uncertainty_threshold_raises_before_measure_method():
    papoto = PapotoParameterMeasure()
    papoto.threshold_active = True
    with pytest.raises(MeasurementDataNotAvailable):
        papoto.uncertainty()


def test_tangential_sighting_parameter_measure__array__ok() -> None:
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=np.array([101.607]),
        angle_to_left_support=np.array([50]),
        angle_to_right_support=np.array([100]),
        span_length=np.array([800]),
        input_height=np.array([0]),
        distance=np.array([50]),
        angle_unit="grad",
    )

    np.testing.assert_allclose(
        tangential_sighting.parameter,
        np.array([2500.1]),
        atol=1.0,
    )


def test_tangential_sighting_parameter_measure__scalar__ok() -> None:
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=101.607,
        angle_to_left_support=50,
        angle_to_right_support=100,
        span_length=800,
        input_height=0,
        distance=50,
        angle_unit="grad",
    )

    np.testing.assert_allclose(
        tangential_sighting.parameter,
        2500.1,
        atol=1.0,
    )


def test_tangential_sighting_parameter_measure__mixed_scalar_array__type_error_1() -> (
    None
):
    tangential_sighting = TangentialSightingParameterMeasure()
    with pytest.raises(MixedScalarAndArrayInputsError, match="span_length"):
        tangential_sighting(
            angle_to_cable_tangent=101.607,
            angle_to_left_support=50,
            angle_to_right_support=100,
            span_length=np.array([800]),
            input_height=0,
            distance=50,
            angle_unit="grad",
        )


def test_tangential_sighting_parameter_measure__mixed_scalar_array__type_error_2() -> (
    None
):
    tangential_sighting = TangentialSightingParameterMeasure()
    with pytest.raises(MixedScalarAndArrayInputsError, match="distance"):
        tangential_sighting(
            angle_to_cable_tangent=np.array([101.607]),
            angle_to_left_support=np.array([50]),
            angle_to_right_support=np.array([100]),
            span_length=np.array([800]),
            input_height=np.array([0]),
            distance=50,
            angle_unit="grad",
        )


def test_tangential_sighting_parameter_measure__invalid_type__type_error() -> (
    None
):
    tangential_sighting = TangentialSightingParameterMeasure()
    with pytest.raises(MechaphlowersTypeError, match="scalars or arrays"):
        tangential_sighting(
            angle_to_cable_tangent="abc",
            angle_to_left_support=50,
            angle_to_right_support=100,
            span_length=800,
            input_height=0,
            distance=50,
            angle_unit="grad",
        )


def test_tangential_sighting_parameter_measure__bool__type_error() -> None:
    tangential_sighting = TangentialSightingParameterMeasure()
    with pytest.raises(MechaphlowersTypeError):
        tangential_sighting(
            angle_to_cable_tangent=True,
            angle_to_left_support=50,
            angle_to_right_support=100,
            span_length=800,
            input_height=0,
            distance=50,
            angle_unit="grad",
        )


def test_tangential_sighting_parameter_measure__different_shapes__value_error() -> (
    None
):
    tangential_sighting = TangentialSightingParameterMeasure()
    with pytest.raises(ShapeError, match="same shape"):
        tangential_sighting(
            angle_to_cable_tangent=np.array([101.607, 101.607]),
            angle_to_left_support=np.array([50, 50]),
            angle_to_right_support=np.array([100, 100]),
            span_length=np.array([800]),
            input_height=np.array([0, 0]),
            distance=np.array([50, 50]),
            angle_unit="grad",
        )


def test_tangential_sighting_parameter_measure__array__error() -> None:
    tangential_sighting = TangentialSightingParameterMeasure()
    with pytest.raises(ConvergenceError):
        tangential_sighting(
            angle_to_cable_tangent=np.array([91.631]),
            angle_to_left_support=np.array([124.224]),
            angle_to_right_support=np.array([106.345]),
            span_length=np.array([250]),
            input_height=np.array([0]),
            distance=np.array([-50]),
            angle_unit="grad",
        )


def test_tangential_sighting_parameter_measure__scalar__error() -> None:
    tangential_sighting = TangentialSightingParameterMeasure()
    with pytest.raises(ConvergenceError):
        tangential_sighting(
            angle_to_cable_tangent=91.631,
            angle_to_left_support=124.224,
            angle_to_right_support=106.345,
            span_length=250,
            input_height=0,
            distance=-50,
            angle_unit="grad",
        )


def test_tangential_sighting_relative_uncertainty__left_of_support() -> None:
    # First test case of H. Ducloux
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=95.622,
        angle_to_left_support=75.776,
        angle_to_right_support=94.228,
        span_length=500,
        input_height=0,
        distance=-50,
        angle_unit="grad",
    )
    parameter = tangential_sighting.parameter
    np.testing.assert_allclose(parameter, 2199.3, atol=0.1)
    uncertainty = tangential_sighting.relative_uncertainty()
    np.testing.assert_allclose(uncertainty, 0.0078, atol=0.0001)


def test_tangential_sighting_relative_uncertainty__at_support() -> None:
    # 2nd test case of H. Ducloux
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=98.999,
        angle_to_left_support=0.0,
        angle_to_right_support=96.820,
        span_length=400,
        input_height=20,
        distance=0,
        angle_unit="grad",
    )
    parameter = tangential_sighting.parameter
    np.testing.assert_allclose(parameter, 1200.0, atol=0.1)
    uncertainty = tangential_sighting.relative_uncertainty()
    np.testing.assert_allclose(uncertainty, 0.0044, atol=0.0001)


def test_tangential_sighting_relative_uncertainty__between_supports_1() -> (
    None
):
    # 3nd test case of H. Ducloux
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=101.607,
        angle_to_left_support=50,
        angle_to_right_support=100,
        span_length=800,
        input_height=0,
        distance=50,
        angle_unit="grad",
    )
    parameter = tangential_sighting.parameter
    np.testing.assert_allclose(parameter, 2500.1, atol=0.1)
    uncertainty = tangential_sighting.relative_uncertainty()
    np.testing.assert_allclose(uncertainty, 0.0067, atol=0.0001)


def test_tangential_sighting_relative_uncertainty__between_supports_2() -> (
    None
):
    # 4nd test case of H. Ducloux
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=91.631,
        angle_to_left_support=91.562,
        angle_to_right_support=91.562,
        span_length=300,
        input_height=0,
        distance=150,
        angle_unit="grad",
    )
    parameter = tangential_sighting.parameter
    np.testing.assert_allclose(parameter, 1000.4, atol=0.1)
    uncertainty = tangential_sighting.relative_uncertainty()
    np.testing.assert_allclose(uncertainty, 0.0127, atol=0.0001)


def test_tangential_sighting_uncertainty_single_element_array_inputs_ok() -> (
    None
):
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=np.array([101.607]),
        angle_to_left_support=np.array([50]),
        angle_to_right_support=np.array([100]),
        span_length=np.array([800]),
        input_height=np.array([0]),
        distance=np.array([50]),
        angle_unit="grad",
    )
    uncertainty = tangential_sighting.relative_uncertainty()
    np.testing.assert_allclose(uncertainty, 0.0067, atol=0.0001)


def test_tangential_sighting_relative_uncertainty_single_element_array_inputs_ok() -> (
    None
):
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=np.array([101.607]),
        angle_to_left_support=np.array([50]),
        angle_to_right_support=np.array([100]),
        span_length=np.array([800]),
        input_height=np.array([0]),
        distance=np.array([50]),
        angle_unit="grad",
    )

    np.testing.assert_allclose(
        tangential_sighting.relative_uncertainty(),
        0.00679768,
        atol=1.0,
    )


def test_tangential_sighting_uncertainty_before_measure_method_error() -> None:
    tangential_sighting = TangentialSightingParameterMeasure()
    with pytest.raises(MeasurementDataNotAvailable):
        tangential_sighting.uncertainty()


def test_tangential_sighting_uncertainty_multi_element_array_inputs_error() -> (
    None
):
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=np.array([101.607, 101.607]),
        angle_to_left_support=np.array([50, 50]),
        angle_to_right_support=np.array([100, 100]),
        span_length=np.array([800, 800]),
        input_height=np.array([0, 0]),
        distance=np.array([50, 50]),
        angle_unit="grad",
    )
    with pytest.raises(MechaphlowersValueError, match="scalar"):
        tangential_sighting.uncertainty()


def test_tangential_sighting_uncertainty_threshold_array_inputs() -> None:
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=np.array([101.607, 101.607]),
        angle_to_left_support=np.array([50, 50]),
        angle_to_right_support=np.array([100, 100]),
        span_length=np.array([800, 800]),
        input_height=np.array([0, 0]),
        distance=np.array([50, 50]),
        angle_unit="grad",
    )
    tangential_sighting.threshold_active = True
    tangential_sighting.threshold_value = 0.02

    np.testing.assert_allclose(
        tangential_sighting.uncertainty(),
        0.02 * tangential_sighting.parameter,
    )


def test_tangential_sighting_threshold_does_not_change_validity() -> None:
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=95.622,
        angle_to_left_support=75.776,
        angle_to_right_support=94.228,
        span_length=500,
        input_height=0,
        distance=-50,
        angle_unit="grad",
    )
    relative_uncertainty = tangential_sighting.relative_uncertainty()
    validity = tangential_sighting.check_validity()

    tangential_sighting.threshold_active = True
    tangential_sighting.threshold_value = 0.5

    assert tangential_sighting.relative_uncertainty() == relative_uncertainty
    assert tangential_sighting.check_validity() == validity


def test_tangential_sighting_uncertainty_threshold_before_measure_method_error() -> (
    None
):
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting.threshold_active = True
    with pytest.raises(MeasurementDataNotAvailable):
        tangential_sighting.uncertainty()


def test_tangential_sighting_check_validity__left_of_support() -> None:
    # 1st test case of H. Ducloux (uncertainty 0.0078)
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=95.622,
        angle_to_left_support=75.776,
        angle_to_right_support=94.228,
        span_length=500,
        input_height=0,
        distance=-50,
        angle_unit="grad",
    )
    assert tangential_sighting.check_validity()


def test_tangential_sighting_check_validity__at_support() -> None:
    # 2nd test case of H. Ducloux (uncertainty 0.0044)
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=98.999,
        angle_to_left_support=0.0,
        angle_to_right_support=96.820,
        span_length=400,
        input_height=20,
        distance=0,
        angle_unit="grad",
    )
    assert tangential_sighting.check_validity()


def test_tangential_sighting_check_validity__between_supports() -> None:
    # 3rd test case of H. Ducloux (uncertainty 0.0067)
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=101.607,
        angle_to_left_support=50,
        angle_to_right_support=100,
        span_length=800,
        input_height=0,
        distance=50,
        angle_unit="grad",
    )
    assert tangential_sighting.check_validity()


def test_tangential_sighting_check_validity__not_valid() -> None:
    # 4th test case of H. Ducloux (uncertainty 0.0127 > 0.01)
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=91.631,
        angle_to_left_support=91.562,
        angle_to_right_support=91.562,
        span_length=300,
        input_height=0,
        distance=150,
        angle_unit="grad",
    )
    assert not tangential_sighting.check_validity()


def test_tangential_sighting_check_validity__nan_distance() -> None:
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=98.999,
        angle_to_left_support=0.0,
        angle_to_right_support=96.820,
        span_length=400,
        input_height=20,
        distance=np.nan,
        angle_unit="grad",
    )
    assert tangential_sighting.check_validity()


def test_tangential_sighting_check_validity__threshold(
    monkeypatch,
) -> None:
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=101.607,
        angle_to_left_support=50,
        angle_to_right_support=100,
        span_length=800,
        input_height=0,
        distance=50,
        angle_unit="grad",
    )
    relative_uncertainty = tangential_sighting.relative_uncertainty()
    monkeypatch.setattr(
        options.measure_uncertainty,
        "max_accepted_uncertainty",
        relative_uncertainty,
    )
    assert tangential_sighting.check_validity()

    monkeypatch.setattr(
        options.measure_uncertainty,
        "max_accepted_uncertainty",
        relative_uncertainty * 1.001,
    )
    assert tangential_sighting.check_validity()

    monkeypatch.setattr(
        options.measure_uncertainty,
        "max_accepted_uncertainty",
        relative_uncertainty * 0.999,
    )
    assert not tangential_sighting.check_validity()


def test_tangential_sighting_check_validity__before_measure_method_error() -> (
    None
):
    tangential_sighting = TangentialSightingParameterMeasure()
    with pytest.raises(MeasurementDataNotAvailable):
        tangential_sighting.check_validity()


def test_tangential_sighting_check_validity__multi_element_array_error() -> (
    None
):
    tangential_sighting = TangentialSightingParameterMeasure()
    tangential_sighting(
        angle_to_cable_tangent=np.array([101.607, 101.607]),
        angle_to_left_support=np.array([50, 50]),
        angle_to_right_support=np.array([100, 100]),
        span_length=np.array([800, 800]),
        input_height=np.array([0, 0]),
        distance=np.array([50, 50]),
        angle_unit="grad",
    )
    with pytest.raises(MechaphlowersValueError, match="scalar"):
        tangential_sighting.check_validity()


def test_pep_parameter_measure__ok() -> None:
    pep = PepParameterMeasure(threshold_active=False)
    pep(
        466.067,
        -1.560,
        198.332,
        -13.288,
        205.037,
        -13.444,
        298.816,
        -12.879,
    )
    np.testing.assert_allclose(
        pep.parameter,
        2104,
        atol=1.0,
    )
    np.testing.assert_allclose(pep.p1, 2105, atol=1.0)
    np.testing.assert_allclose(pep.p2, 2100, atol=1.0)
    np.testing.assert_allclose(pep.p3, 2106, atol=1.0)
    np.testing.assert_equal(pep.validity, True)
    np.testing.assert_allclose(pep.relative_error, 0.002892, atol=0.00001)
    assert pep.uncertainty() == pytest.approx(
        pep.relative_error * pep.parameter
    )


def test_pep_parameter_measure__not_valid() -> None:
    measure_error = 50
    pep = PepParameterMeasure(threshold_active=False)
    pep(
        span_length=466.067,
        elevation_difference=-1.560,
        x1=198.332 + measure_error,
        z1=-13.288,
        x2=205.037,
        z2=-13.444,
        x3=298.816,
        z3=-12.879,
    )
    np.testing.assert_allclose(
        pep.parameter,
        2126,
        atol=1.0,
    )
    np.testing.assert_allclose(pep.p1, 2172, atol=1.0)
    np.testing.assert_allclose(pep.p2, 2100, atol=1.0)
    np.testing.assert_allclose(pep.p3, 2106, atol=1.0)
    assert pep.relative_error > 0.005
    # Measure deemed not valid because the parameters computed from
    # each measure are too different.
    assert not pep.validity
    assert pep.uncertainty() == pytest.approx(
        pep.relative_error * pep.parameter
    )


def test_pep_uncertainty_threshold(monkeypatch) -> None:
    monkeypatch.setattr(
        options.measure_uncertainty.pep, "threshold_active", True
    )
    pep = PepParameterMeasure()
    pep(466.067, -1.560, 198.332, -13.288, 205.037, -13.444, 298.816, -12.879)
    validity = pep.validity

    assert pep.uncertainty() == pytest.approx(0.02 * pep.parameter)
    assert pep.validity == validity

    pep.threshold_active = False
    assert pep.uncertainty() == pytest.approx(
        pep.relative_error * pep.parameter
    )


@pytest.mark.parametrize("threshold_active", [False, True])
def test_pep_uncertainty_before_measurement(threshold_active: bool) -> None:
    pep = PepParameterMeasure(threshold_active=threshold_active)
    with pytest.raises(MeasurementDataNotAvailable):
        pep.uncertainty()


def test_pep_parameter_measure__error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pep = PepParameterMeasure()
    with caplog.at_level(logging.ERROR):
        with pytest.raises(ConvergenceError):
            pep(
                span_length=500,
                elevation_difference=0,
                x1=200,
                z1=-10,
                x2=250,
                z2=-5,
                x3=300,
                z3=-10,
            )
