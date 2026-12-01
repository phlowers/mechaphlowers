# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from plotly import graph_objects as go

from mechaphlowers.api.section_study import SectionStudy
from mechaphlowers.core.models.balance.engine import BalanceEngine
from mechaphlowers.core.models.estimation import BrentMethod
from mechaphlowers.data.units import Q_, convert_weight_to_mass
from mechaphlowers.entities.arrays import (
    CableArray,
    SectionArray,
)
from mechaphlowers.entities.errors import (
    BalanceEngineWarning,
    SuspectedChainReversal,
)
from mechaphlowers.plotting.plot import PlotEngine
from test.conftest import show_figures


class TestSectionStudyLifecycle:
    def test_solve_and_access_results(
        self, balance_engine_base_test: BalanceEngine
    ):
        """Use SectionStudy for a full solve cycle."""
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        study.solve_adjustment()
        study.solve_change_state(wind_pressure=200, new_temperature=90)

        points = study.get_supports_points()
        assert points.shape[1] == 3  # xyz coordinates

        data = study.get_data_spans()
        assert "parameter" in data
        assert "T_h" in data

    def test_save_restore_through_facade(
        self, balance_engine_base_test: BalanceEngine
    ):
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        study.solve_adjustment()
        memento = study.save_state()

        study.solve_change_state(new_temperature=90)
        study.restore_state(memento)

        np.testing.assert_array_almost_equal(
            study.balance_engine.balance_model.nodes.dxdydz,
            memento.dxdydz,
        )

    def test_save_restore_angles(self, cable_array_AM600: CableArray):
        section_array = SectionArray(
            pd.DataFrame(
                {
                    "name": ["1", "2", "3", "4"],
                    "suspension": [False, True, True, False],
                    "conductor_attachment_altitude": [50, 60, 40, 50],
                    "crossarm_length": [10, 10, 10, 10],
                    "line_angle": [0, 10, 15, 5],
                    "insulator_length": [3, 3, 3, 3],
                    "span_length": [500, 500, 500, np.nan],
                    "insulator_mass": [100.0, 50.0, 50.0, 100.0],
                    "load_mass": [0, 50, 50, 0],
                    "load_position": [0, 0.4, 0.6, 0],
                }
            ),
            sagging_parameter=2000,
            sagging_temperature=15,
            bundle_number=2,
        )
        section_array.add_units({"line_angle": "grad"})
        study = SectionStudy(
            cable_array=cable_array_AM600,
            section_array=section_array,
        )
        study.solve_adjustment()
        study.solve_change_state(wind_pressure=200)
        vhl_before_save = study.vhl_under_chain()
        memento = study.save_state()

        # test that using restore reverts correcty
        study.solve_change_state(wind_pressure=0, ice_thickness=2e-2)
        study.restore_state(memento)
        vhl_after_restore = study.vhl_under_chain()

        np.testing.assert_array_almost_equal(
            vhl_before_save.vhl_matrix.value(),
            vhl_after_restore.vhl_matrix.value(),
        )

        # test that solve_change_state in the same state will give same results
        study.solve_change_state(wind_pressure=200)
        vhl_after_change_state = study.vhl_under_chain()

        np.testing.assert_array_almost_equal(
            vhl_before_save.vhl_matrix.value(),
            vhl_after_change_state.vhl_matrix.value(),
        )

    def test_save_restore_loads(self, cable_array_AM600: CableArray):
        section_array = SectionArray(
            pd.DataFrame(
                {
                    "name": ["1", "2", "3", "4"],
                    "suspension": [False, True, True, False],
                    "conductor_attachment_altitude": [50, 60, 40, 50],
                    "crossarm_length": [10, 10, 10, 10],
                    "line_angle": [0, 10, 15, 5],
                    "insulator_length": [3, 3, 3, 3],
                    "span_length": [500, 500, 500, np.nan],
                    "insulator_mass": [100.0, 50.0, 50.0, 100.0],
                }
            ),
            sagging_parameter=2000,
            sagging_temperature=15,
        )
        section_array.add_units({"line_angle": "grad"})
        study = SectionStudy(
            cable_array=cable_array_AM600,
            section_array=section_array,
        )
        study.solve_adjustment()
        study.solve_change_state()
        vhl_before_save = study.vhl_under_chain()
        memento = study.save_state()

        # test that using restore reverts correcty
        study.set_loads(
            load_position_distance=np.array([0, 300, 0]),
            load_mass=np.array([0, 100, 0]),
        )
        study.solve_change_state()
        study.restore_state(memento)
        study.solve_change_state()
        vhl_after_restore = study.vhl_under_chain()

        np.testing.assert_array_almost_equal(
            vhl_before_save.vhl_matrix.value(),
            vhl_after_restore.vhl_matrix.value(),
        )

    # TODO: test that changing state does not affect memento

    def test_restore_notifies_position_engine(
        self, balance_engine_base_test: BalanceEngine
    ):
        """After restore_state, PositionEngine should have fresh data."""
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        study.solve_adjustment()
        memento = study.save_state()
        points_adj = study.get_supports_points().copy()

        study.solve_change_state(wind_pressure=200, new_temperature=90)
        study.restore_state(memento)
        points_restored = study.get_supports_points()

        np.testing.assert_array_almost_equal(points_adj, points_restored)

    def test_set_estimation_method(
        self, balance_engine_base_test: BalanceEngine
    ) -> None:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        method = BrentMethod(tol=0.01)
        study.set_estimation_method(method)
        assert study.estimation_engine.method is method
        assert study.estimation_engine._study is study

    def test_repr_and_str(
        self, balance_engine_base_test: BalanceEngine
    ) -> None:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        assert repr(study).startswith("SectionStudy(")
        assert str(study) == repr(study)

    def test_change_state_wrong_array_shape(
        self, balance_engine_base_test: BalanceEngine
    ) -> None:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        with pytest.raises(ValueError, match="expected array of shape"):
            study.solve_change_state(wind_pressure=np.array([1.0]))

    def test_change_state_accepts_array_conditions(
        self, balance_engine_base_test: BalanceEngine
    ) -> None:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        study.solve_adjustment()
        span_shape = study.balance_engine.section_array.data.span_length.shape
        wind_pressure = np.full(span_shape, 200.0)

        study.solve_change_state(wind_pressure=wind_pressure)

        np.testing.assert_array_equal(
            study.balance_engine.balance_model.cable_loads.wind_pressure,
            wind_pressure,
        )

    def test_add_loads_deprecated_adapter(
        self,
        balance_engine_base_test: BalanceEngine,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        captured: tuple[np.ndarray, np.ndarray] | None = None

        def set_loads(
            self: SectionStudy,
            load_position_distance: np.ndarray | list[float],
            load_mass: np.ndarray | list[float],
        ) -> None:
            nonlocal captured
            captured = (
                np.asarray(load_position_distance),
                np.asarray(load_mass),
            )

        monkeypatch.setattr(SectionStudy, "set_loads", set_loads)
        with pytest.warns(DeprecationWarning, match="add_loads is deprecated"):
            study.add_loads([0.0, 100.0, 0.0, 0.0], [0.0, 50.0, 0.0, 0.0])

        assert captured is not None
        np.testing.assert_array_equal(captured[0], [0.0, 100.0, 0.0])
        np.testing.assert_array_equal(captured[1], [0.0, 50.0, 0.0])


class TestSectionStudyLazyEngines:
    def test_engines_not_created_eagerly(
        self, balance_engine_base_test: BalanceEngine
    ) -> None:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        assert study._plot_engine is None
        assert study._thermal_engine is None
        assert study._guying is None
        assert study._estimation_engine is None

    def test_plot_engine_created_on_access(
        self, balance_engine_base_test: BalanceEngine
    ) -> None:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        engine = study.plot_engine
        assert study._plot_engine is not None

        # Second access returns same instance
        assert study.plot_engine is engine

    def test_thermal_engine_created_on_access(
        self, balance_engine_base_test: BalanceEngine
    ) -> None:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        engine = study.thermal_engine
        assert study._thermal_engine is not None

        # Second access returns same instance
        assert study.thermal_engine is engine

    def test_guying_created_on_access(
        self, balance_engine_base_test: BalanceEngine
    ) -> None:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        guying = study.guying
        assert study._guying is not None

        # Second access returns same instance
        assert study.guying is guying

    def test_estimation_engine_created_on_access(
        self, balance_engine_base_test: BalanceEngine
    ) -> None:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        estimation_engine = study.estimation_engine
        assert study._estimation_engine is not None

        # Second access returns same instance
        assert study.estimation_engine is estimation_engine


class TestSectionStudySubEngines:
    def test_balance_engine_property(
        self, balance_engine_base_test: BalanceEngine
    ):
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        assert isinstance(study.balance_engine, BalanceEngine)

    def test_position_engine_observes_balance(
        self, balance_engine_base_test: BalanceEngine
    ):
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        # PositionEngine should be registered as observer
        assert study.position_engine in study.balance_engine._observers


class TestSectionStudyPlotEngine:
    def test_link_plot_engine(self, balance_engine_base_test: BalanceEngine):
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        study.solve_adjustment()
        study.solve_change_state(new_temperature=90)
        fig_study = go.Figure()
        study.solve_change_state(wind_pressure=500, new_temperature=90)
        study.plot_engine.preview_line3d(fig_study)

        balance_engine_base_test.solve_adjustment()
        balance_engine_base_test.solve_change_state(new_temperature=90)
        fig_engine = go.Figure()
        plot_engine = PlotEngine(balance_engine_base_test)
        balance_engine_base_test.solve_change_state(
            wind_pressure=500, new_temperature=90
        )
        plot_engine.preview_line3d(fig_engine)

        if show_figures:
            fig_study.show()
            fig_engine.show()


class TestStudyErrorAndRestoreState:
    def test_error_back_to_default_state(
        self, balance_engine_base_test: BalanceEngine
    ):
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        study.solve_adjustment()
        study.solve_change_state()
        basic_state = study.save_state()
        with pytest.raises(Exception):
            study.solve_change_state(ice_thickness=7)
        np.testing.assert_array_equal(
            basic_state.dxdydz, study.chain_displacement().T
        )

    def test_change_state_error_ice(
        self, balance_engine_base_test: BalanceEngine
    ):
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        study.solve_adjustment()
        study.solve_change_state()
        with pytest.raises(Exception):
            study.solve_change_state(ice_thickness=7)

        # check solver runs correctly after error
        study.solve_change_state(ice_thickness=2e-2)

    def test_change_state_error_wind(
        self, balance_engine_base_test: BalanceEngine
    ):
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        study.solve_adjustment()
        study.solve_change_state()
        with pytest.raises(Exception):
            study.solve_change_state(wind_pressure=-99999)

        # check solver runs correctly after error
        study.solve_change_state(wind_pressure=400)

    def test_change_state_virtual_support(
        self, balance_engine_base_test: BalanceEngine
    ):
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        study.solve_adjustment()
        study.solve_change_state()
        study.set_virtual_support(
            {
                0: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 1000.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
            }
        )
        with pytest.raises(SuspectedChainReversal):
            study.solve_change_state(wind_pressure=10)

        # check solver runs correctly after error: should remove the manipulation (?)
        study.set_virtual_support({})
        study.solve_change_state(wind_pressure=10)


class TestSectionStudyDelegates:
    """Verify that SectionStudy delegate methods return the same values as
    the underlying BalanceEngine / PositionEngine."""

    @pytest.fixture
    def solved_study(
        self, balance_engine_base_test: BalanceEngine
    ) -> SectionStudy:
        study = SectionStudy(
            cable_array=balance_engine_base_test.cable_array,
            section_array=balance_engine_base_test.section_array,
        )
        study.solve_adjustment()
        study.solve_change_state(new_temperature=30)
        return study

    def test_get_data_spans(self, solved_study: SectionStudy):
        result = solved_study.get_data_spans()
        expected = solved_study.balance_engine.get_data_spans()
        assert result == expected

    def test_chain_displacement(self, solved_study: SectionStudy):
        result = solved_study.chain_displacement()
        expected = (
            solved_study.balance_engine.balance_model.chain_displacement()
        )
        np.testing.assert_array_equal(result, expected)

    def test_vhl_under_chain(self, solved_study: SectionStudy):
        result = solved_study.vhl_under_chain()
        expected = solved_study.balance_engine.balance_model.vhl_under_chain()
        np.testing.assert_array_equal(
            result.vhl_matrix.value(), expected.vhl_matrix.value()
        )

    def test_vhl_under_console(self, solved_study: SectionStudy):
        result = solved_study.vhl_under_console()
        expected = (
            solved_study.balance_engine.balance_model.vhl_under_console()
        )
        np.testing.assert_array_equal(
            result.vhl_matrix.value(), expected.vhl_matrix.value()
        )

    def test_supports_number(self, solved_study: SectionStudy):
        result = solved_study.supports_number()
        expected = solved_study.balance_engine.support_number
        assert result == expected

    def test_get_spans_points(self, solved_study: SectionStudy):
        result = solved_study.get_spans_points("section")
        expected = solved_study.position_engine.get_spans_points("section")
        np.testing.assert_array_equal(result, expected)

    def test_get_points_for_plot(self, solved_study: SectionStudy):
        result_span, _, _ = solved_study.get_points_for_plot()
        expected_span, _, _ = solved_study.position_engine.get_points_for_plot(
            project=False, frame_index=0
        )
        np.testing.assert_array_equal(result_span.coords, expected_span.coords)


class TestSectionStudyManipulation:
    """Integration tests for manipulations triggered through SectionStudy."""

    @pytest.fixture
    def study(self, cable_array_AM600: CableArray) -> SectionStudy:
        section_array = SectionArray(
            pd.DataFrame(
                {
                    "name": ["1", "2", "3", "4"],
                    "suspension": [False, True, True, False],
                    "conductor_attachment_altitude": [30, 50, 60, 65],
                    "crossarm_length": [0, 0, 0, 0],
                    "line_angle": [0, 0, 0, 0],
                    "insulator_length": [3, 3, 3, 3],
                    "span_length": [500, 300, 400, np.nan],
                    "insulator_mass": [1000, 500, 500, 1000],
                }
            ),
            sagging_parameter=2000,
            sagging_temperature=15,
        )
        section_array.add_units({"line_angle": "grad"})
        return SectionStudy(
            cable_array=cable_array_AM600, section_array=section_array
        )

    # Support manipulation: checks section array is correctly modified before adjustment
    def test_support_manipulation(self, study: SectionStudy):
        study.solve_adjustment()
        study.modify_support({1: {"z": 10.0}, 2: {"z": -10.0}})

        new_altitude = study._balance_engine.section_array.data[
            "conductor_attachment_altitude"
        ].to_numpy()
        expected_altitude = np.array([30, 60, 50, 65])
        np.testing.assert_array_equal(new_altitude, expected_altitude)

        # Run adjustment and change state to ensure that no error is raised
        # but adjustment actually not needed

        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)

    # Support manipulation: checks section array is correctly modified after a reset (no need to adjustment)
    def test_reset_support_manipulation(self, study: SectionStudy):
        study.solve_adjustment()
        study.modify_support({1: {"z": 10.0}, 2: {"z": -10.0}})
        # should work with or without solve_adjustment()
        altitude_with_manipulation = study._balance_engine.section_array.data[
            "conductor_attachment_altitude"
        ].to_numpy()
        study.reset_support()
        reset_altitude = study._balance_engine.section_array.data[
            "conductor_attachment_altitude"
        ].to_numpy()
        expected_altitude = np.array([30, 50, 60, 65])
        np.testing.assert_array_equal(reset_altitude, expected_altitude)
        assert not np.allclose(
            reset_altitude, altitude_with_manipulation, rtol=1e-6
        )

    def test_modify_cable_shift(self, study: SectionStudy):
        study.solve_adjustment()
        previous_L_ref = study.balance_engine.L_ref
        study.modify_cable(
            shift_support={
                1: 1.0,
            }
        )
        expected_L_ref = previous_L_ref + np.array([1, -1, 0])
        np.testing.assert_allclose(
            study.balance_engine.L_ref, expected_L_ref, rtol=1e-6
        )
        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)
        # Should complete without error

    def test_modify_cable_shorten(self, study: SectionStudy):
        study.solve_adjustment()
        previous_L_ref = study.balance_engine.L_ref
        study.modify_cable(
            shorten_span={
                1: 1.0,
            }
        )
        expected_L_ref = previous_L_ref + np.array([0, -1, 0])
        np.testing.assert_allclose(
            study.balance_engine.L_ref, expected_L_ref, rtol=1e-6
        )
        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)

    def test_reset_modify_cable(self, study: SectionStudy):
        study.solve_adjustment()
        previous_L_ref = study.balance_engine.L_ref
        study.modify_cable(
            shorten_span={
                1: 1.0,
            }
        )
        L_ref_with_manipulation = study.balance_engine.L_ref
        study.reset_cable()

        np.testing.assert_allclose(
            study.balance_engine.L_ref, previous_L_ref, rtol=1e-6
        )
        assert not np.allclose(
            study.balance_engine.L_ref, L_ref_with_manipulation, rtol=1e-6
        )
        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)

    def test_rope_manipulation(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_rope_or_chain(
            {
                1: {"type": "rope", "length": 6.0, "lineic_mass": 0.01},
                2: {"type": "rope", "length": 4.0, "lineic_mass": 0.01},
            }
        )

        new_insulator_length = study._balance_engine.section_array.data[
            "insulator_length"
        ].to_numpy()
        expected_insulator_length = np.array([3, 6, 4, 3])
        np.testing.assert_array_equal(
            new_insulator_length, expected_insulator_length
        )

        new_insulator_mass = study._balance_engine.section_array.data[
            "insulator_mass"
        ].to_numpy()
        expected_insulator_mass = np.array([1000, 0.06, 0.04, 1000])
        np.testing.assert_array_equal(
            new_insulator_mass, expected_insulator_mass
        )

        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)
        # Should complete without error

    def test_rope_manipulation_no_adjustment(self, study: SectionStudy):
        with pytest.warns(BalanceEngineWarning):
            study.set_rope_or_chain(
                {
                    1: {"type": "rope", "length": 6.0},
                    2: {"type": "rope", "length": 4.0},
                }
            )

        new_insulator_length = study._balance_engine.section_array.data[
            "insulator_length"
        ].to_numpy()
        np.testing.assert_array_equal(
            new_insulator_length, np.array([3, 6, 4, 3])
        )

        new_insulator_mass = study._balance_engine.section_array.data[
            "insulator_mass"
        ].to_numpy()
        np.testing.assert_array_equal(
            new_insulator_mass, np.array([1000, 0.06, 0.04, 1000])
        )

        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)
        # Should complete without error

    def test_reset_rope_manipulation(self, study: SectionStudy):
        initial_insulator_length = np.array([3, 3, 3, 3])
        initial_insulator_mass = np.array([1000, 500, 500, 1000])
        study.solve_adjustment()
        study.set_rope_or_chain(
            {
                1: {"type": "rope", "length": 6.0},
                2: {"type": "rope", "length": 4.0},
            }
        )
        manipulated_insulator_length = (
            study._balance_engine.section_array.data[
                "insulator_length"
            ].to_numpy()
        )

        study.reset_rope()

        new_insulator_length = study._balance_engine.section_array.data[
            "insulator_length"
        ].to_numpy()
        new_insulator_mass = study._balance_engine.section_array.data[
            "insulator_mass"
        ].to_numpy()

        np.testing.assert_array_equal(
            new_insulator_length, initial_insulator_length
        )
        np.testing.assert_array_equal(
            new_insulator_mass, initial_insulator_mass
        )
        assert not np.allclose(
            new_insulator_length, manipulated_insulator_length, rtol=1e-6
        )
        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)

    def test_rope_multiple(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_rope_or_chain({0: {"type": "rope", "length": 9.0}})
        study.set_rope_or_chain(
            {
                1: {"type": "rope", "length": 6.0},
                2: {"type": "rope", "length": 4.0},
            }
        )
        # should take into account only last call

        new_insulator_length = study._balance_engine.section_array.data[
            "insulator_length"
        ].to_numpy()
        expected_insulator_length = np.array([3, 6, 4, 3])
        np.testing.assert_array_equal(
            new_insulator_length, expected_insulator_length
        )

        new_insulator_mass = study._balance_engine.section_array.data[
            "insulator_mass"
        ].to_numpy()
        expected_insulator_mass = np.array([1000, 0.06, 0.04, 1000])
        np.testing.assert_array_equal(
            new_insulator_mass, expected_insulator_mass
        )

        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)
        # Should complete without error

    def test_reset_rope_manipulation_chain_displacement(
        self, study: SectionStudy
    ):
        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)
        displacement_original = study.chain_displacement().copy()
        study.set_rope_or_chain({1: {"type": "rope", "length": 6.0}})
        study.solve_change_state(new_temperature=15.0)
        displacement_with_manip = study.chain_displacement().copy()
        study.reset_rope()
        study.solve_change_state(new_temperature=15.0)
        displacement_restored = study.chain_displacement()

        np.testing.assert_allclose(
            displacement_original, displacement_restored, atol=1e-8
        )
        assert not np.allclose(
            displacement_restored, displacement_with_manip, rtol=1e-6
        )

    def test_virtual_support(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_virtual_support(
            {
                0: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
            }
        )

        assert len(study._balance_engine.section_array.data["name"]) == 5

        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)
        # Should complete without error

    def test_reset_virtual_support(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_virtual_support(
            {
                0: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
            }
        )

        study.reset_virtual_support()
        assert len(study._balance_engine.section_array.data["name"]) == 4
        study.solve_change_state(new_temperature=15.0)
        # Should complete without error

    def test_virtual_support_and_modify_support(self, study: SectionStudy):
        # testing multiple manipulations
        study.solve_adjustment()
        study.set_virtual_support(
            {
                0: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
            }
        )
        study.modify_support({1: {"z": 10.0}, 2: {"z": -10.0}})

        # modify_support ok
        new_altitude = study._balance_engine.section_array.data[
            "conductor_attachment_altitude"
        ].to_numpy()

        np.testing.assert_array_equal(
            new_altitude, np.array([30, 55, 60, 50, 65])
        )
        # virtual support ok
        assert len(study._balance_engine.section_array.data["name"]) == 5

        study.solve_adjustment()
        study.solve_change_state(new_temperature=15.0)
        # Should complete without error

    def test_virtual_support_overwrite_0(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_virtual_support(
            {
                0: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
            }
        )
        assert len(study._balance_engine.section_array.data["name"]) == 5
        study.set_virtual_support(
            {
                0: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
                1: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
            }
        )
        # last call should override the first one: only two support are added in total
        assert len(study._balance_engine.section_array.data["name"]) == 6

    def test_virtual_support_overwrite_1(self, study: SectionStudy):
        study.set_loads(np.array([200, 0, 0]), np.array([500, 0, 0]))
        study.solve_adjustment()
        study.set_virtual_support(
            {
                0: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
            }
        )

        study.set_virtual_support(
            {
                1: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
            }
        )
        study.solve_change_state()
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass, np.array([500, 0, 0, 0])
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0.4, 0, 0, 0]),
        )


class TestSectionStudyUpdateLoads:
    """Testing if loads are registered correctly within SectionStudy."""

    @pytest.fixture
    def study(self, cable_array_AM600: CableArray) -> SectionStudy:
        section_array = SectionArray(
            pd.DataFrame(
                {
                    "name": ["1", "2", "3", "4"],
                    "suspension": [False, True, True, False],
                    "conductor_attachment_altitude": [30, 50, 60, 65],
                    "crossarm_length": [0, 0, 0, 0],
                    "line_angle": [0, 0, 0, 0],
                    "insulator_length": [3, 3, 3, 3],
                    "span_length": [500, 500, 500, np.nan],
                    "insulator_mass": [1000, 500, 500, 1000],
                }
            ),
            sagging_parameter=2000,
            sagging_temperature=15,
        )
        section_array.add_units({"line_angle": "grad"})
        return SectionStudy(
            cable_array=cable_array_AM600, section_array=section_array
        )

    def test_loads_and_adjustment(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_loads(np.array([200, 0, 0]), np.array([500, 0, 0]))
        study.solve_adjustment()
        # adjustment does not break loads
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass, np.array([500, 0, 0])
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0.4, 0, 0]),
        )

    def test_empty_loads_and_modify_cable(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_loads(np.array([200, 0, 0]), np.array([500, 0, 0]))
        study.modify_cable()
        # manipulation ndoes not break loads
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass, np.array([500, 0, 0])
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0.4, 0, 0]),
        )

    def test_loads_and_modify_cable(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_loads(np.array([200, 0, 0]), np.array([500, 0, 0]))
        study.modify_cable({1: 0.5, 2: 1})
        # manipulation ndoes not break loads
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass, np.array([500, 0, 0])
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0.4, 0, 0]),
        )
        np.testing.assert_array_equal(
            study.balance_engine.balance_model.nodes.load_position,
            np.array([0.4, 0, 0]),
        )

    def test_modify_cable_and_loads(self, study: SectionStudy):
        study.solve_adjustment()
        # reverse order compared to previous test
        study.modify_cable({1: 0.5, 2: 1})
        study.set_loads(np.array([200, 0, 0]), np.array([500, 0, 0]))
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass, np.array([500, 0, 0])
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0.4, 0, 0]),
        )

    def test_loads_and_virtual_support(self, study: SectionStudy):
        # check that set_loads -> set_virtual_support support works
        study.solve_adjustment()
        study.set_loads(np.array([200, 0, 0]), np.array([500, 0, 0]))
        study.set_virtual_support(
            (
                {
                    1: {
                        "x": 100.0,
                        "y": 0.0,
                        "z": 55.0,
                        "insulator_length": 3.0,
                        "insulator_mass": 500.0,
                        "hanging_cable_point_from_left_support": 100.0,
                    }
                }
            )
        )
        study.solve_adjustment()
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass, np.array([500, 0, 0, 0])
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0.4, 0, 0, 0]),
        )

    def test_virtual_support_then_loads(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_virtual_support(
            (
                {
                    1: {
                        "x": 100.0,
                        "y": 0.0,
                        "z": 55.0,
                        "insulator_length": 3.0,
                        "insulator_mass": 500.0,
                        "hanging_cable_point_from_left_support": 100.0,
                    }
                }
            )
        )
        study.set_loads(np.array([200, 0, 0]), np.array([500, 0, 0]))
        # check that set_virtual_support support -> set_loads works
        study.solve_change_state()
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass, np.array([500, 0, 0, 0])
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0.4, 0, 0, 0]),
        )

    def test_virtual_support_then_loads_error_length(
        self, study: SectionStudy
    ):
        study.solve_adjustment()
        study.set_virtual_support(
            (
                {
                    1: {
                        "x": 100.0,
                        "y": 0.0,
                        "z": 55.0,
                        "insulator_length": 3.0,
                        "insulator_mass": 500.0,
                        "hanging_cable_point_from_left_support": 100.0,
                    }
                }
            )
        )
        with pytest.raises(ValueError):
            # Arrays lengths should not change because of virtual support
            study.set_loads(np.array([200, 0, 0, 0]), np.array([500, 0, 0, 0]))

    def test_multiple_virtual_support_and_loads(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_loads(np.array([0, 200, 0]), np.array([0, 500, 0]))
        study.set_virtual_support(
            {
                0: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
                2: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
            }
        )
        study.solve_adjustment()
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass,
            np.array([0, 0, 500, 0, 0]),
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0, 0, 0.4, 0, 0]),
        )

    def test_loads_and_virtual_support_multiple_adjustments(
        self, study: SectionStudy
    ):
        study.solve_adjustment()
        study.set_loads(np.array([200, 0, 0]), np.array([500, 0, 0]))
        study.set_virtual_support(
            (
                {
                    1: {
                        "x": 100.0,
                        "y": 0.0,
                        "z": 55.0,
                        "insulator_length": 3.0,
                        "insulator_mass": 500.0,
                        "hanging_cable_point_from_left_support": 100.0,
                    }
                }
            )
        )
        study.solve_adjustment()
        study.solve_adjustment()
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass, np.array([500, 0, 0, 0])
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0.4, 0, 0, 0]),
        )

    def test_loads_and_virtual_support_same_span(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_loads(np.array([0, 200, 0]), np.array([0, 500, 0]))
        study.set_virtual_support(
            {
                1: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                }
            }
        )
        # test that loads are set to 0 if virutal support is set on the loaded span
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass, np.array([0, 0, 0, 0])
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0, 0, 0, 0]),
        )

    def test_virtual_support_and_loads_same_span_order(
        self, study: SectionStudy
    ):
        study.solve_adjustment()
        # different order than previous test
        study.set_virtual_support(
            {
                1: {
                    "x": 100.0,
                    "y": 0.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                }
            }
        )
        study.set_loads(np.array([0, 200, 0]), np.array([0, 500, 0]))
        # test that loads are set to 0 if virutal support is set on the loaded span
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_mass, np.array([0, 0, 0, 0])
        )
        np.testing.assert_array_equal(
            study.balance_engine.span_loads.load_position,
            np.array([0, 0, 0, 0]),
        )

    def test_loads_update_nodes(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_loads(np.array([200, 0, 0]), np.array([500, 0, 0]))
        np.testing.assert_array_equal(
            study.balance_engine.balance_model.nodes.load_position,
            np.array([0.4, 0, 0]),
        )


class TestSectionStudyRestoreState:
    @pytest.fixture
    def study(self, cable_array_AM600: CableArray) -> SectionStudy:
        section_array = SectionArray(
            pd.DataFrame(
                {
                    "name": ["1", "2", "3", "4"],
                    "suspension": [False, True, True, False],
                    "conductor_attachment_altitude": [30, 50, 60, 65],
                    "crossarm_length": [0, 0, 0, 0],
                    "line_angle": [0, 0, 0, 0],
                    "insulator_length": [3, 3, 3, 3],
                    "span_length": [500, 500, 500, np.nan],
                    "insulator_mass": [1000, 500, 500, 1000],
                }
            ),
            sagging_parameter=2000,
            sagging_temperature=15,
        )
        section_array.add_units({"line_angle": "grad"})
        return SectionStudy(
            cable_array=cable_array_AM600, section_array=section_array
        )

    def test_position_engine_link_manipulations(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_rope_or_chain(
            {
                1: {"type": "rope", "length": 6.0},
                2: {"type": "rope", "length": 4.0},
            }
        )
        new_insulator_mass = study.position_engine.section_array.data[
            "insulator_mass"
        ].to_numpy()
        np.testing.assert_array_equal(
            new_insulator_mass, np.array([1000, 0.06, 0.04, 1000])
        )

    def test_restore_manipulations_after_error(self, study: SectionStudy):
        study.solve_adjustment()
        study.set_rope_or_chain(
            {
                1: {"type": "rope", "length": 6.0},
                2: {"type": "rope", "length": 4.0},
            }
        )
        with pytest.raises(SuspectedChainReversal):
            study.solve_change_state(wind_pressure=20000)

        new_insulator_mass = study.balance_engine.section_array.data[
            "insulator_mass"
        ].to_numpy()
        np.testing.assert_array_equal(
            new_insulator_mass, np.array([1000, 0.06, 0.04, 1000])
        )

    def test_manipulations_warm_state(self, study: SectionStudy):
        study.solve_adjustment()
        study.solve_change_state()
        param_original = study.balance_engine.parameter.copy()
        study.modify_cable(shorten_span={1: 2.0})

        study.solve_change_state()
        param_current = study.balance_engine.parameter.copy()
        # the two states should be different
        assert not np.allclose(param_current, param_original, rtol=1e-6)


class TestSectionStudyCopy:
    point = np.array([250.0, 10.0, 20.0])
    virtual_support = {
        0: {
            "x": 100.0,
            "y": 0.0,
            "z": 55.0,
            "insulator_length": 3.0,
            "insulator_mass": 500.0,
            "hanging_cable_point_from_left_support": 100.0,
        },
    }

    @pytest.fixture
    def study(self, cable_array_AM600: CableArray) -> SectionStudy:
        section_array = SectionArray(
            pd.DataFrame(
                {
                    "name": ["1", "2", "3", "4"],
                    "suspension": [False, True, True, False],
                    "conductor_attachment_altitude": [30, 50, 60, 65],
                    "crossarm_length": [0, 0, 0, 0],
                    "line_angle": [0, 0, 0, 0],
                    "insulator_length": [3, 3, 3, 3],
                    "span_length": [500, 300, 400, np.nan],
                    "insulator_mass": [1000, 500, 500, 1000],
                }
            ),
            sagging_parameter=2000,
            sagging_temperature=15,
        )
        section_array.add_units({"line_angle": "grad"})
        study = SectionStudy(
            cable_array=cable_array_AM600, section_array=section_array
        )
        study.solve_adjustment()
        return study

    def _distance(self, study: SectionStudy, x: float = 250.0) -> float:
        point = np.array([x, 10.0, 20.0])
        return study.position_engine.point_distance(0, point).distance_3d

    def test_copy_independence(self, study: SectionStudy):
        memento = study.intermediate_memento
        dxdydz = study.balance_engine.balance_model.nodes.dxdydz.copy()
        masses = np.copy(study._clean_engine.span_loads.load_mass)

        clone = study.copy()
        clone.set_loads(
            np.array([100.0, 0.0, 0.0]), np.array([50.0, 0.0, 0.0])
        )
        clone.solve_change_state(new_temperature=80.0, wind_pressure=300.0)

        assert study.intermediate_memento is memento
        np.testing.assert_array_equal(
            study.balance_engine.balance_model.nodes.dxdydz, dxdydz
        )
        np.testing.assert_array_equal(
            study._clean_engine.span_loads.load_mass, masses
        )

    def test_copy_equivalence(self, study: SectionStudy):
        clone = study.copy()
        study.solve_change_state(new_temperature=80.0)
        clone.solve_change_state(new_temperature=80.0)
        assert self._distance(clone) == pytest.approx(self._distance(study))

    def test_copy_with_manipulations(self, study: SectionStudy):
        study.modify_support({1: {"z": 5.0}})
        study.set_virtual_support(self.virtual_support)
        clone = study.copy()
        assert len(clone.balance_engine.section_array.data) == len(
            study.balance_engine.section_array.data
        )
        study.solve_change_state(new_temperature=80.0)
        clone.solve_change_state(new_temperature=80.0)
        assert self._distance(clone, 50.0) == pytest.approx(
            self._distance(study, 50.0)
        )

    def test_copy_unsolved(self, cable_array_AM600: CableArray):
        section_array = SectionArray(
            pd.DataFrame(
                {
                    "name": ["1", "2"],
                    "suspension": [False, False],
                    "conductor_attachment_altitude": [30, 40],
                    "crossarm_length": [0, 0],
                    "line_angle": [0, 0],
                    "insulator_length": [3, 3],
                    "span_length": [500, np.nan],
                    "insulator_mass": [1000, 1000],
                }
            ),
            sagging_parameter=2000,
            sagging_temperature=15,
        )
        section_array.add_units({"line_angle": "grad"})
        study = SectionStudy(cable_array_AM600, section_array)
        clone = study.copy()
        clone.solve_adjustment()
        assert not hasattr(study._clean_engine, "L_ref")


class TestSectionVirtualSupportsGraph:
    """Testing if loads are registered correctly within SectionStudy."""

    @pytest.fixture
    def study(self, cable_array_AM600: CableArray) -> SectionStudy:
        section_array = SectionArray(
            pd.DataFrame(
                {
                    "name": ["1", "2", "3", "4"],
                    "suspension": [False, True, True, False],
                    "conductor_attachment_altitude": [30, 50, 60, 65],
                    "crossarm_length": [0, 0, 0, 0],
                    "line_angle": [0, 10, 5, 0],
                    "insulator_length": [3, 3, 3, 3],
                    "span_length": [500, 500, 500, np.nan],
                    "insulator_mass": [1000, 500, 500, 1000],
                }
            ),
            sagging_parameter=2000,
            sagging_temperature=15,
        )
        section_array.add_units({"line_angle": "deg"})
        return SectionStudy(
            cable_array=cable_array_AM600, section_array=section_array
        )

    # def test_virtual_support_group_points(self, study: SectionStudy):
    #     study.solve_adjustment()
    #     study.set_virtual_support(
    #         {
    #             1: {
    #                 "x": 100.0,
    #                 "y": 0.0,
    #                 "z": 55.0,
    #                 "insulator_length": 3.0,
    #                 "insulator_mass": 500.0,
    #                 "hanging_cable_point_from_left_support": 100.0,
    #             },
    #             2: {
    #                 "x": 100.0,
    #                 "y": 0.0,
    #                 "z": 55.0,
    #                 "insulator_length": 3.0,
    #                 "insulator_mass": 500.0,
    #                 "hanging_cable_point_from_left_support": 100.0,
    #             },
    #         }
    #     )

    #     study.solve_adjustment()
    #     study.solve_change_state(new_temperature=15.0)
    #     group_points = study.position_engine.get_group_points()
    #     new_group_points = group_points.merge_virtual_supports()
    #     assert len(new_group_points.spans.coords) == 3  # type: ignore[union-attr]
    #     assert len(new_group_points.insulators.coords) == 4  # type: ignore[union-attr]
    #     assert len(new_group_points.supports.coords) == 4  # type: ignore[union-attr]
    #     assert len(new_group_points.virtual_insulators.coords) == 2  # type: ignore[union-attr]
    #     assert len(new_group_points.virtual_supports.coords) == 2  # type: ignore[union-attr]

    def test_virtual_support_group_points_from_pos_engine(
        self, study: SectionStudy
    ):
        original_line_angle = deepcopy(
            study._section_array.data["line_angle"].to_numpy()
        )
        study.solve_adjustment()
        study.set_virtual_support(
            {
                1: {
                    "x": 100.0,
                    "y": 10.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
                2: {
                    "x": 100.0,
                    "y": 10.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                },
            }
        )

        study.solve_change_state(new_temperature=15.0)
        group_points = study.position_engine.get_group_points_merged()
        assert len(group_points.spans.coords) == 3  # type: ignore[union-attr]
        assert len(group_points.insulators.coords) == 4  # type: ignore[union-attr]
        assert len(group_points.supports.coords) == 4  # type: ignore[union-attr]
        assert len(group_points.virtual_insulators.coords) == 2  # type: ignore[union-attr]
        assert len(group_points.virtual_supports.coords) == 2  # type: ignore[union-attr]
        np.testing.assert_array_equal(
            group_points.line_angle, original_line_angle
        )  # type: ignore[union-attr]

    # def test_virtual_support_group_points_change_frame(
    #     self, study: SectionStudy
    # ):
    #     study.solve_adjustment()
    #     study.set_virtual_support(
    #         {
    #             1: {
    #                 "x": 100.0,
    #                 "y": 0.0,
    #                 "z": 55.0,
    #                 "insulator_length": 3.0,
    #                 "insulator_mass": 500.0,
    #                 "hanging_cable_point_from_left_support": 100.0,
    #             },
    #             2: {
    #                 "x": 100.0,
    #                 "y": 0.0,
    #                 "z": 55.0,
    #                 "insulator_length": 3.0,
    #                 "insulator_mass": 500.0,
    #                 "hanging_cable_point_from_left_support": 100.0,
    #             },
    #         }
    #     )
    #     study.solve_adjustment()
    #     study.solve_change_state(new_temperature=15.0)
    #     group_points = study.position_engine.get_group_points()
    #     new_group_points_4 = group_points.change_frame(4)
    #     new_group_points_merged_4 = new_group_points_4.merge_virtual_supports()
    #     assert new_group_points_merged_4.current_frame == 2

    #     new_group_points_3 = group_points.change_frame(3)
    #     new_group_points_merged_3 = new_group_points_3.merge_virtual_supports()
    #     assert new_group_points_merged_3.current_frame == 2

    def test_virtual_support_group_points_line_angle(
        self, study: SectionStudy
    ):
        study.solve_adjustment()
        study.set_virtual_support(
            {
                1: {
                    "x": 100.0,
                    "y": 10.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                }
            }
        )
        study.solve_change_state(new_temperature=15.0)
        group_points = study.position_engine.get_group_points_merged()
        expected_line_angle = Q_(np.array([0, 10, 5, 0]), "deg").to("rad").m
        np.testing.assert_almost_equal(
            group_points.line_angle, expected_line_angle
        )

    def test_virtual_support_obstacles(self, cable_array_AM600: CableArray):
        section_array = SectionArray(
            pd.DataFrame(
                {
                    "name": ["1", "2", "3", "4"],
                    "suspension": [False, True, True, False],
                    "conductor_attachment_altitude": [50, 100, 50, 60],
                    "crossarm_length": [10, 10, 10, 10],
                    "line_angle": [0, 0, 0, 0],
                    "insulator_length": [3, 3, 3, 3],
                    "span_length": [500, 500, 500, np.nan],
                    "insulator_mass": convert_weight_to_mass(
                        [1000.0, 500.0, 500.0, 1000.0]
                    ),
                    "load_mass": [0, 0, 0, 0],
                    "load_position": [0, 0, 0, 0],
                }
            ),
            sagging_parameter=2000,
            sagging_temperature=15,
        )
        study = SectionStudy(cable_array_AM600, section_array)
        study.solve_adjustment()
        study.set_virtual_support(
            {
                1: {
                    "x": 127.0,
                    "y": 10.0,
                    "z": 55.0,
                    "insulator_length": 3.0,
                    "insulator_mass": 500.0,
                    "hanging_cable_point_from_left_support": 100.0,
                }
            }
        )
        study.solve_change_state(new_temperature=15.0)
        study.position_engine.add_obstacle(
            name="obs_1",
            span_index=1,
            coords=np.array([[0, 0, 0], [127, 10, 55], [200, 0, 0]]),
            support_reference='left',
        )
        study.position_engine.add_obstacle(
            name="obs_2",
            span_index=2,
            coords=np.array([[0, 0, 0]]),
            support_reference='left',
        )
        group_points = study.position_engine.get_group_points_merged()
        expected_result = np.array(
            [
                [500.0, 0.0, 0.0],
                [627.0, 10, 55],
                [700, 0, 0],
                [1000, 0, 0],
            ]
        )
        np.testing.assert_almost_equal(
            group_points.obstacles.coords, expected_result
        )
