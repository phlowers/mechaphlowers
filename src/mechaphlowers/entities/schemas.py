# Copyright (c) 2025, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0


from typing import Iterable, Optional

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import pandas as pdt


class SectionArrayInput(pa.DataFrameModel):
    """Schema for the data expected for a dataframe used to instantiate a SectionArray.

    Each row describes a support and the following span (except the last row which "only" describes the last support).

    Notes:
        Line angles are expressed in degrees.

        insulator_length should be zero for the first and last supports, since for now mechaphlowers
        ignores them when computing the state of a span or section.
        Taking them into account might be implemented later.

        span_length should be zero or numpy.nan for the last row.
    """

    name: pdt.Series[str]
    suspension: pdt.Series[bool]
    conductor_attachment_altitude: pdt.Series[float] = pa.Field(coerce=True)
    crossarm_length: pdt.Series[float] = pa.Field(coerce=True)
    line_angle: pdt.Series[float] = pa.Field(coerce=True)
    insulator_length: pdt.Series[float] = pa.Field(coerce=True)
    span_length: pdt.Series[float] = pa.Field(nullable=True, coerce=True)
    insulator_mass: pdt.Series[float] = pa.Field(coerce=True)
    ground_altitude: pdt.Series[float] | None = pa.Field(
        nullable=True, coerce=True
    )
    counterweight_mass: pdt.Series[float] | None = pa.Field(
        nullable=True, coerce=True
    )
    x_offset: pdt.Series[float] | None = pa.Field(nullable=True, coerce=True)
    support_height: pdt.Series[float] | None = pa.Field(
        nullable=True,
        coerce=True,
        ge=0,
    )
    sagging_parameter: pdt.Series[float] | None = pa.Field(
        nullable=True, coerce=True
    )
    sagging_temperature: pdt.Series[float] | None = pa.Field(
        nullable=True, coerce=True
    )
    v_chain: pdt.Series[bool] | None

    @pa.dataframe_check(
        description="""Each row in the dataframe contains information about a support
        and the span next to it, except the last support which doesn't have a "next" span.
        So, specifying a span_length in the last row doesn't make any sense.
        Please set span_length to "not a number" (numpy.nan) to suppress this error.""",
    )
    def no_span_length_for_last_row(cls, df: pd.DataFrame) -> bool:
        return bool(df.tail(1)["span_length"].isin([0, np.nan]).all())

    @pa.dataframe_check(
        description="""Each row in the dataframe contains information about a support
        and the span next to it, except the last support which doesn't have a "next" span.
        So, specifying a sagging parameter or temperature in the last row doesn't make any sense.
        Please set the last sagging_parameter and sagging_temperature to "not a number" (numpy.nan)
        to suppress this error.""",
    )
    def no_sagging_properties_for_last_row(cls, df: pd.DataFrame) -> bool:
        sagging_columns = [
            column
            for column in ("sagging_parameter", "sagging_temperature")
            if column in df.columns
        ]
        return (not sagging_columns) or cls.last_values_are_nan_for_columns(
            df, sagging_columns
        )

    @classmethod
    def last_values_are_nan_for_columns(
        cls, df: pd.DataFrame, columns: Iterable[str]
    ) -> bool:
        return bool(df.tail(1)[columns].isna().all().all())


class CableArrayInput(pa.DataFrameModel):
    """Schema for the data expected for a dataframe used to instantiate a CableArray.

    Attributes:
            section (float): Area of the section, in mm²
            diameter (float): Diameter of the cable, in mm
            linear_weight (float): Linear weight, in N/m
            young_modulus (float): Young modulus in GPa
            dilatation_coefficient (float): Dilatation coefficient in 10⁻⁶/°C
            temperature_reference (float): Temperature used to compute unstressed cable length (usually 0°C or 15°C)
            a0/a1/a2/a3/a4 (float): Coefficients of the relation between stress $\\sigma$ and deformation $\\varepsilon$ for the conductor: $\\sigma = a0 + a1*\\varepsilon + a2*\\varepsilon^2 + a3*\\varepsilon^3 + a4*\\varepsilon^4$
            b0/b1/b2/b3/b4 (float): Coefficients of the relation between stress $\\sigma$ and deformation $\\varepsilon$ for the heart: $\\sigma = b0 + b1*\\varepsilon + b2*\\varepsilon^2 + b3*\\varepsilon^3 + b4*\\varepsilon^4$
            young_modulus_conductor (float, optional): Young modulus of the conductor, in MPa. Can be missing or NaN for linear cables.
            young_modulus_heart (float, optional): Young modulus of the heart, in MPa. Can be missing or NaN for linear cables.
            dilatation_coefficient_conductor (float, optional): Dilatation coefficient of the conductor, in 1/K. Can be missing or NaN for linear cables.
            dilatation_coefficient_heart (float, optional): Dilatation coefficient of the heart, in 1/K. Can be missing or NaN for linear cables.
    """

    section: pdt.Series[float] = pa.Field(coerce=True)
    diameter: pdt.Series[float] = pa.Field(coerce=True)
    linear_mass: pdt.Series[float] = pa.Field(coerce=True)
    young_modulus: pdt.Series[float] = pa.Field(coerce=True)
    dilatation_coefficient: pdt.Series[float] = pa.Field(coerce=True)
    temperature_reference: pdt.Series[float] = pa.Field(coerce=True)
    a0: pdt.Series[float] = pa.Field(coerce=True)
    a1: pdt.Series[float] = pa.Field(coerce=True)
    a2: pdt.Series[float] = pa.Field(coerce=True)
    a3: pdt.Series[float] = pa.Field(coerce=True)
    a4: pdt.Series[float] = pa.Field(coerce=True)
    b0: pdt.Series[float] = pa.Field(coerce=True)
    b1: pdt.Series[float] = pa.Field(coerce=True)
    b2: pdt.Series[float] = pa.Field(coerce=True)
    b3: pdt.Series[float] = pa.Field(coerce=True)
    b4: pdt.Series[float] = pa.Field(coerce=True)
    diameter_heart: pdt.Series[float] = pa.Field(coerce=True)
    section_heart: pdt.Series[float] = pa.Field(coerce=True)
    section_conductor: pdt.Series[float] = pa.Field(coerce=True)
    solar_absorption: pdt.Series[float] = pa.Field(coerce=True)
    emissivity: pdt.Series[float] = pa.Field(coerce=True)
    electric_resistance_20: pdt.Series[float] = pa.Field(coerce=True)
    linear_resistance_temperature_coef: pdt.Series[float] = pa.Field(
        coerce=True
    )
    is_polynomial: pdt.Series[bool]
    radial_thermal_conductivity: pdt.Series[float] = pa.Field(coerce=True)
    has_magnetic_heart: pdt.Series[bool]
    rts_cable: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    rts_layer_1: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    rts_layer_2: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    rts_layer_3: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    rts_layer_4: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    rts_layer_5: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    rts_layer_6: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    rts_layer_7: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    rts_layer_8: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    safety_coefficient: Optional[pdt.Series[float]] = pa.Field(
        nullable=True, coerce=True
    )
    nb_strand_layer_1: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    nb_strand_layer_2: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    nb_strand_layer_3: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    nb_strand_layer_4: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    nb_strand_layer_5: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    nb_strand_layer_6: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    nb_strand_layer_7: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    nb_strand_layer_8: Optional[pdt.Series[pd.Int64Dtype()]] = pa.Field(  # type: ignore[valid-type]
        nullable=True, coerce=True
    )
    young_modulus_conductor: Optional[pdt.Series[float]] = pa.Field(
        nullable=True, coerce=True
    )
    young_modulus_heart: Optional[pdt.Series[float]] = pa.Field(
        nullable=True, coerce=True
    )
    dilatation_coefficient_conductor: Optional[pdt.Series[float]] = pa.Field(
        nullable=True, coerce=True
    )
    dilatation_coefficient_heart: Optional[pdt.Series[float]] = pa.Field(
        nullable=True, coerce=True
    )


class WeatherArrayInput(pa.DataFrameModel):
    """Schema describing the expected dataframe for instantiating a WeatherArray.

    Attributes:
            ice_thickness (float): Thickness of the ice layer on the cable, in cm
            wind_pressure (float): Pressure of the perpendicular component of the wind, in Pa
    """

    ice_thickness: pdt.Series[float] = pa.Field(
        coerce=True, ge=0.0, nullable=True
    )
    wind_pressure: pdt.Series[float] = pa.Field(coerce=True, nullable=True)


class ObstacleArrayInput(pa.DataFrameModel):
    """Schema describing the expected dataframe for instantiating an ObstacleArray.

    A row describes a point of an obstacle. The whole ObstacleArray may contain multiple obstacles.

    Attributes:
            name (str): Name of the obstacle
            point_index (int): Index of the point related to the obstacle
            span_index (int): Number of the span in which the obstacle is located
            x (float): X coordinate of the obstacle in the support frame, in meters
            y (float): Y coordinate of the obstacle in the support frame, in meters
            z (float): Z coordinate of the obstacle in the support frame, in meters
            object_type (str): Type of obstacle (e.g., "tree", "ground", etc.)
    """

    name: pdt.Series[str]
    point_index: pdt.Series[int] = pa.Field(coerce=True)
    span_index: pdt.Series[int] = pa.Field(coerce=True)
    x: pdt.Series[float] = pa.Field(coerce=True)
    y: pdt.Series[float] = pa.Field(coerce=True)
    z: pdt.Series[float] = pa.Field(coerce=True)
    object_type: pdt.Series[str]
