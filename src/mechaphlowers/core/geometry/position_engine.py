# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import logging
import warnings
from typing import Literal

import numpy as np

from mechaphlowers.core.geometry.distances import (
    DistanceEngine,
    DistanceResult,
)
from mechaphlowers.core.geometry.group_points import GroupPoints
from mechaphlowers.core.geometry.planes import change_local_frame
from mechaphlowers.core.geometry.points import CoordsCalculator, Points
from mechaphlowers.core.models.balance.engine import BalanceEngine
from mechaphlowers.entities.arrays import ObstacleArray
from mechaphlowers.entities.errors import (
    NoIntersectionPlaneForDistanceError,
    NoIntersectionPlaneWarning,
)
from mechaphlowers.entities.reactivity import Notifier, Observer

logger = logging.getLogger(__name__)


class PositionEngine(Observer, Notifier):
    """PositionEngine computes point positions, distances, and coordinates.

    Observes a `BalanceEngine` and updates its internal geometry state
    whenever the balance engine notifies observers.  It is also a
    `Notifier` itself, so downstream observers (e.g. a
    `PlotEngine`) are automatically
    notified after every update.

    Users can work with a `PositionEngine` directly — without any Plotly
    dependency — to obtain span points, support positions, obstacle
    coordinates, and point-to-cable distances.

    Args:
        balance_engine: `BalanceEngine` to observe.

    Examples:
        >>> from mechaphlowers.core.geometry.position_engine import PositionEngine
        >>> pos_engine = PositionEngine(balance_engine)
        >>> pos_engine.get_supports_points()
        array(...)
        >>> pos_engine.get_spans_points(frame="section")
        array(...)
    """

    def __init__(self, balance_engine: BalanceEngine) -> None:
        Notifier.__init__(self)
        balance_engine.bind_to(self)

        self.distance_engine = DistanceEngine()
        self.initialize_engine(balance_engine)
        self.reset(balance_engine=balance_engine)

    def initialize_engine(self, balance_engine: BalanceEngine) -> None:
        """Initialise internal references from `balance_engine`."""
        self.span_model = balance_engine.balance_model.nodes_span_model
        self.cable_loads = balance_engine.cable_loads
        self.section_array = balance_engine.section_array
        self.virtual_supports_overlay = balance_engine.virtual_supports_overlay
        self.original_line_angle = balance_engine.original_line_angle
        self.obstacle_array = ObstacleArray.build_empty_array()
        self.additional_points_array = ObstacleArray.build_empty_array()
        self.coords_calculator = CoordsCalculator(
            section_array=self.section_array,
            span_model=self.span_model,
            cable_loads=self.cable_loads,
            get_displacement=balance_engine.get_displacement,
            obstacle_array=self.obstacle_array,
            additional_points_array=self.additional_points_array,
            virtual_supports_overlay=self.virtual_supports_overlay,
            original_line_angle=self.original_line_angle,
        )

    @property
    def section_pts(self):
        warnings.warn(
            "section_pts was renamed coords_calculator. Use self.coords_calculator instead",
            DeprecationWarning,
        )
        return self.coords_calculator

    def reset(self, balance_engine: BalanceEngine) -> None:
        """Reset geometry state from `balance_engine`.

        Called automatically by `update` when the balance engine
        notifies; can also be called manually after direct modifications to
        the section array.

        Raises:
            TypeError: If `balance_engine` is not a `BalanceEngine`.
        """
        if not isinstance(balance_engine, BalanceEngine):
            raise TypeError(
                "balance_engine must be an instance of BalanceEngine"
            )
        if balance_engine.initialized is False:
            self.initialize_engine(balance_engine)
        self.coords_calculator.reset()

    def update(self, notifier: Notifier) -> None:
        """Observer callback — invoked by `BalanceEngine` on state change."""
        logger.debug("Position engine notified from balance engine.")
        if isinstance(notifier, BalanceEngine):
            self.reset(balance_engine=notifier)
            # Propagate the notification to any downstream observers (e.g. PlotEngine).
            self.notify()

    # ── Obstacle management ───────────────────────────────────────────────────

    def add_obstacle_array(self, obstacle_array: ObstacleArray) -> None:
        """Attach an `ObstacleArray` for coordinate computation."""
        self.obstacle_array = obstacle_array
        self.coords_calculator.obstacle_array = self.obstacle_array
        self.coords_calculator.refresh_obstacles()

    def add_obstacle(
        self,
        name: str,
        span_index: int,
        coords: np.ndarray,
        object_type: str = "ground",
        support_reference: Literal['left', 'right'] = 'left',
        span_length: np.ndarray | None = None,
    ):
        """Delegate to [`ObstacleArray.add_obstacle`][mechaphlowers.entities.arrays.ObstacleArray.add_obstacle]."""
        self.obstacle_array.add_obstacle(
            name,
            span_index,
            coords,
            object_type,
            support_reference,
            span_length,
        )
        # Replace by a Notifier/Observer pattern?
        self.coords_calculator.refresh_obstacles()

    def delete_obstacle(self, obs_names_to_delete: str | list[str]) -> None:
        """Delegate to [`ObstacleArray.delete_obstacle`][mechaphlowers.entities.arrays.ObstacleArray.delete_obstacle]."""
        self.obstacle_array.delete_obstacle(obs_names_to_delete)
        self.coords_calculator.refresh_obstacles()

    def delete_point(self, obs_name: str, point_index: int) -> None:
        """Delegate to [`ObstacleArray.delete_point`][mechaphlowers.entities.arrays.ObstacleArray.delete_point]."""
        self.obstacle_array.delete_point(obs_name, point_index)
        self.coords_calculator.refresh_obstacles()

    def add_additional_points_array(
        self, additional_points_array: ObstacleArray
    ) -> None:
        """Attach an `ObstacleArray` for additional points coordinate computation."""
        self.additional_points_array = additional_points_array
        self.coords_calculator.additional_points_array = (
            self.additional_points_array
        )
        self.coords_calculator.refresh_additional_points()

    def add_additional_point(
        self,
        name: str,
        span_index: int,
        coords: np.ndarray,
        support_reference: Literal['left', 'right'] = 'left',
        span_length: np.ndarray | None = None,
    ):
        """Delegate to [`ObstacleArray.add_obstacle`][mechaphlowers.entities.arrays.ObstacleArray.add_obstacle]."""
        self.additional_points_array.add_obstacle(
            name,
            span_index,
            coords,
            object_type="additional",
            support_reference=support_reference,
            span_length=span_length,
        )
        self.coords_calculator.refresh_additional_points()

    def delete_additional_point(
        self, names_to_delete: str | list[str]
    ) -> None:
        """Delegate to [`ObstacleArray.delete_obstacle`][mechaphlowers.entities.arrays.ObstacleArray.delete_obstacle]."""
        self.additional_points_array.delete_obstacle(names_to_delete)
        self.coords_calculator.refresh_additional_points()

    def delete_additional_point_by_index(
        self, name: str, point_index: int
    ) -> None:
        """Delegate to [`ObstacleArray.delete_point`][mechaphlowers.entities.arrays.ObstacleArray.delete_point]."""
        self.additional_points_array.delete_point(name, point_index)
        self.coords_calculator.refresh_additional_points()

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def beta(self) -> np.ndarray:
        """Load angle ($\\beta$) for each span, in radians."""
        return self.cable_loads.load_angle

    # ── Data retrieval methods ────────────────────────────────────────────────

    def get_spans_points(
        self, frame: Literal["section", "localsection", "cable"]
    ) -> np.ndarray:
        """Return span cable points in the requested coordinate frame.

        Args:
            frame: One of ``"section"``, ``"localsection"``, or ``"cable"``.

        Returns:
            numpy array of shape ``(n_points, 3)``.
        """
        return self.coords_calculator.get_spans(frame).points(True)

    def get_supports_points(self) -> np.ndarray:
        """Return support structure points (absolute section frame)."""
        return self.coords_calculator.get_supports().points(True)

    def get_insulators_points(self) -> np.ndarray:
        """Return insulator attachment points (absolute section frame)."""
        return self.coords_calculator.get_insulators().points(True)

    def get_obstacles_points(self) -> np.ndarray:
        """Return obstacle coordinates transformed to the section frame."""
        return self.coords_calculator.compute_obstacle_coords().points(True)

    def get_additional_points(self) -> np.ndarray:
        """Return additional points coordinates transformed to the section frame."""
        return (
            self.coords_calculator.compute_additional_points_coords().points(
                True
            )
        )

    def obstacles_dict(self, project=False, frame_index=0) -> dict:
        """Return obstacle coordinates keyed by obstacle name.

        Format: ``{'obs_0': [[x0, y0, z0], [x1, y1, z1], ...]}``.
        """
        return self.coords_calculator.obstacles_dict(project, frame_index)

    def get_loads_coords(
        self, project: bool = False, frame_index: int = 0
    ) -> dict:
        """Return a dictionary of load coordinates indexed by span.

        If loads exist on spans 0 and 2, the result looks like:
        ``{0: [x0, y0, z0], 2: [x2, y2, z2]}``.

        Args:
            project: ``True`` to project all objects into a support frame
                (for 2-D graphs). Defaults to ``False``.
            frame_index: Index of the support frame used for projection.
                Must be in ``[0, nb_supports - 1]``.  Unused when
                `project` is `False`.  Defaults to ``0``.

        Returns:
            Dict mapping span index (``int``) to coordinate array of shape
            ``(3,)``.
        """
        spans_points, _, _ = self.get_points_for_plot(project, frame_index)
        loads_spans_idx, loads_points_idx = self.span_model.loads_indices
        result_dict: dict = {}
        for index_in_small_array, span_index in enumerate(loads_spans_idx):
            point_index = loads_points_idx[index_in_small_array]
            result_dict[int(span_index)] = spans_points.coords[
                span_index, point_index
            ]
        return result_dict

    def get_loads_coords_group_points(
        self, project: bool = False, frame_index: int = 0
    ) -> dict:
        """Same as get_loads_coords() but uses GroupPoints object

        Return a dictionary of load coordinates indexed by span.

        If loads exist on spans 0 and 2, the result looks like:
        ``{0: [x0, y0, z0], 2: [x2, y2, z2]}``.

        Args:
            project: ``True`` to project all objects into a support frame
                (for 2-D graphs). Defaults to ``False``.
            frame_index: Index of the support frame used for projection.
                Must be in ``[0, nb_supports - 1]``.  Unused when
                `project` is `False`.  Defaults to ``0``.

        Returns:
            Dict mapping span index (``int``) to coordinate array of shape
            ``(3,)``.
        """
        group_points = self.get_group_points()
        if project:
            group_points = group_points.change_frame(frame_index)
        spans_points = group_points.spans
        loads_spans_idx, loads_points_idx = self.span_model.loads_indices
        result_dict: dict = {}
        for index_in_small_array, span_index in enumerate(loads_spans_idx):
            point_index = loads_points_idx[index_in_small_array]
            result_dict[int(span_index)] = spans_points.coords[  # type: ignore[union-attr]
                span_index, point_index
            ]
        return result_dict

    def get_points_for_plot(
        self, project: bool = False, frame_index: int = 0
    ) -> tuple[Points, Points, Points]:
        """Return `Points` objects for spans, supports, and insulators.

        Args:
            project: `True` to project into a support frame (2-D mode).
            frame_index: Index of the support frame for projection.

        Returns:
            Tuple of ``(spans, supports, insulators)`` as `Points`.

        Raises:
            ValueError: If `frame_index` is out of range.
        """
        return self.coords_calculator.get_points_for_plot(project, frame_index)

    # ── Coordinate / distance analysis ────────────────────────────────────────

    def point_relative_to_absolute(
        self, span_index: int, point_relative: np.ndarray
    ) -> np.ndarray:
        """Convert a point from the span-local frame to absolute coordinates.

        Span-local frame definition:

        - X: along the span direction projected onto the XY plane
        - Y: perpendicular to X in the XY plane
        - Z: vertical (global Z)

        Args:
            span_index: Span index in ``[0, num_supports - 2]``.
            point_relative: Coordinate ``[x, y, z]`` in the span-local frame.

        Returns:
            Absolute coordinate array of shape ``(3,)``.

        Raises:
            IndexError: If `span_index` is out of range.
            ValueError: If `point_relative` does not have shape ``(3,)``.
        """
        point_relative = np.asarray(point_relative)
        if point_relative.shape != (3,):
            raise ValueError("point_relative must be a 1D array of shape (3,)")

        ground_supports = self.coords_calculator.supports_ground_coords
        if span_index < 0 or span_index >= len(ground_supports) - 1:
            raise IndexError(
                f"span_index {span_index} out of range"
                f" [0, {len(ground_supports) - 2}]"
            )

        return change_local_frame(
            ground_supports[span_index],
            ground_supports[span_index + 1],
            point_relative,
        )

    def point_distance(
        self, span_index: int, point: np.ndarray
    ) -> DistanceResult:
        """Compute the minimum distance from `point` to a cable span.

        Args:
            span_index: Span index in ``[0, num_supports - 2]``.
            point: Absolute coordinates of shape ``(3,)``.

        Returns:
            `DistanceResult` with the distance value and closest-point coordinates.

        Raises:
            IndexError: If `span_index` is out of range.
            ValueError: If `point` does not have shape ``(3,)``.
        """
        point = np.asarray(point)
        if point.shape != (3,):
            raise ValueError("point must be a 1D array of shape (3,)")

        ground_supports = self.coords_calculator.supports_ground_coords.copy()
        if span_index < 0 or span_index >= len(ground_supports) - 1:
            raise IndexError(
                f"span_index {span_index} out of range"
                f" [0, {len(ground_supports) - 2}]"
            )

        self.distance_engine.add_span_frame(
            ground_supports[span_index], ground_supports[span_index + 1]
        )
        self.distance_engine.add_curves(
            self.coords_calculator.get_spans(frame="section").coords[
                span_index
            ]
        )
        return self.distance_engine.plane_distance(point, frame="section")

    def get_distances_from_obstacles(
        self,
    ) -> dict[str, dict[int, DistanceResult]]:
        """Compute distances for all obstacles to their respective spans.

        Only in absolute coordiantes.

        {
            'obs_0': {0: DistanceResult, 1: DistanceResult},
            'obs_1': {0: DistanceResult}
        }

        Returns:
            dict: dictionary of DistanceResult, sorted by obstacles
        """

        distance_dict_result = {}
        # self.coord_calculator.compute_obstacle_coords()?
        obstacle_sparse_points = self.coords_calculator.obstacles_points
        # index of obstacle point among total points
        loop_index = 0
        for (
            obstacle_name,
            obstacle_coords_array,
        ) in obstacle_sparse_points.dict_coords().items():
            current_distance_result = {}
            # create dict {0: DistanceResult, 1:: DistanceResult, ...} per obstacle
            for obstacle_coords in obstacle_coords_array:
                span_index = obstacle_sparse_points.span_index[loop_index]
                point_index = obstacle_sparse_points.point_index[loop_index]
                try:
                    distance_result = self.point_distance(
                        span_index, obstacle_coords
                    )
                except NoIntersectionPlaneForDistanceError as error:
                    message = (
                        f"No intersection found between obstacle '{obstacle_name}' "
                        f"(point index {point_index}) and span {span_index} - "
                        f"skipping distance computation for this point. ({error})"
                    )
                    logger.warning(message)
                    warnings.warn(
                        message, NoIntersectionPlaneWarning, stacklevel=2
                    )
                    loop_index += 1
                    continue
                current_distance_result[point_index] = distance_result
                loop_index += 1
            distance_dict_result[obstacle_name] = current_distance_result

        return distance_dict_result

    def get_group_points(self) -> GroupPoints:
        spans_points: Points = self.coords_calculator.get_spans("section")
        supports_points: Points = self.coords_calculator.get_supports()
        insulators_points: Points = self.coords_calculator.get_insulators()

        obstacles_points = None
        additional_points = None
        distances_dict = None

        if (
            hasattr(self, "obstacle_array")
            and not self.obstacle_array.data_original.empty
        ):
            self.coords_calculator.compute_obstacle_coords()
            obstacles_points = self.coords_calculator.obstacles_points

        if (
            hasattr(self, "additional_points_array")
            and not self.additional_points_array.data_original.empty
        ):
            self.coords_calculator.compute_additional_points_coords()
            additional_points = self.coords_calculator.additional_points

        # Only compute distances if we have obstacles
        if obstacles_points is not None or additional_points is not None:
            distances_dict = {}
            if obstacles_points is not None:
                distances_dict.update(self.get_distances_from_obstacles())

        return GroupPoints(
            line_angle=self.coords_calculator.line_angle,
            spans=spans_points,
            supports=supports_points,
            insulators=insulators_points,
            obstacles=obstacles_points,
            additional_points=additional_points,
            distances=distances_dict,
            virtual_supports_overlay=self.virtual_supports_overlay,
        )

    def get_group_points_merged(self) -> GroupPoints:
        spans_points: Points = self.coords_calculator.get_spans("section")
        supports_points: Points = self.coords_calculator.get_supports()
        insulators_points: Points = self.coords_calculator.get_insulators()

        obstacles_points = None
        additional_points = None
        distances_dict = None
        virtual_supports = None
        virtual_insulators = None
        if (
            hasattr(self, "obstacle_array")
            and not self.obstacle_array.data_original.empty
        ):
            self.coords_calculator.compute_obstacle_coords()  # add argument true indices here?
            obstacles_points = self.coords_calculator.obstacles_points

        if (
            hasattr(self, "additional_points_array")
            and not self.additional_points_array.data_original.empty
        ):
            self.coords_calculator.compute_additional_points_coords()
            additional_points = self.coords_calculator.additional_points

        # Only compute distances if we have obstacles
        if obstacles_points is not None or additional_points is not None:
            distances_dict = {}
            if obstacles_points is not None:
                distances_dict.update(self.get_distances_from_obstacles())

        virtual_supports_overlay = self.virtual_supports_overlay
        line_angle = self.coords_calculator.line_angle

        if len(virtual_supports_overlay) > 0:
            (
                spans_points,
                supports_points,
                insulators_points,
                virtual_supports,
                virtual_insulators,
            ) = self._merge_group_points_data(
                spans_points.coords,
                supports_points.coords,
                insulators_points.coords,
                self.virtual_supports_overlay,
            )
            if self.original_line_angle is not None:
                line_angle = self.original_line_angle
            else:
                # compute manually?
                raise NotImplementedError()

        return GroupPoints(
            line_angle=line_angle,
            spans=spans_points,
            supports=supports_points,
            insulators=insulators_points,
            obstacles=obstacles_points,
            additional_points=additional_points,
            distances=distances_dict,
            virtual_supports=virtual_supports,
            virtual_insulators=virtual_insulators,
        )

    @staticmethod
    def _merge_group_points_data(spans, supports, insulators, vs_overlay):
        true_indices_vs = (
            np.array(sorted(vs_overlay.keys()), dtype=int)
            + np.array(range(len(vs_overlay)))
            + 1
        )
        # Spans
        modified_spans_coords = (
            PositionEngine._reformat_spans_virtual_supports(
                spans, true_indices_vs
            )
        )
        new_spans = Points(modified_spans_coords)

        # Supports
        deleted_supports_coords = np.delete(supports, true_indices_vs, axis=0)

        new_supports = Points(deleted_supports_coords)

        # Insulators
        deleted_insulators_coords = np.delete(
            insulators, true_indices_vs, axis=0
        )
        new_insulators = Points(deleted_insulators_coords)
        # TODO: use boolean mask and 'supports[~mask]' instead?
        # Add virtual supports and insulators
        new_virtual_supports = Points(supports[true_indices_vs])
        new_virtual_insulators = Points(insulators[true_indices_vs])

        return (
            new_spans,
            new_supports,
            new_insulators,
            new_virtual_supports,
            new_virtual_insulators,
        )

    @staticmethod
    def _reformat_spans_virtual_supports(
        spans_coords: np.ndarray, true_indices_vs: np.ndarray
    ) -> np.ndarray:
        """Transform spans coords with virtual supports separating spans, into merged spans coords:
        spans with virtual supports are considered as 1 span (and not 2)
        """
        for span_index in true_indices_vs:
            extracted_spans = np.take(
                spans_coords, [span_index - 1, span_index], axis=0
            )
            new_span = extracted_spans.reshape(
                1, extracted_spans.shape[1] * 2, 3
            )
            # Take one value every two points, for adjusting array length
            # The point of the virtual support will always be taken, because this point is duplicated
            new_span_resized = new_span[0][::2]
            # But we need the last point because it is the attachement point
            new_span_resized[-1] = new_span[0][-1]
            spans_coords[span_index - 1] = new_span_resized
            # add new span, and remove the useless one
        modified_spans_coords = np.delete(
            spans_coords, true_indices_vs, axis=0
        )
        return modified_spans_coords

    # ── String representations ────────────────────────────────────────────────

    def __str__(self) -> str:
        return (
            f"number of supports: {self.section_array.data.span_length.shape[0]}\n"
            f"parameter: {self.span_model.parameter}\n"
            f"wind: {self.cable_loads.wind_pressure}\n"
            f"ice: {self.cable_loads.ice_thickness}\n"
            f"beta: {self.beta}\n"
        )

    def __repr__(self) -> str:
        class_name = type(self).__name__
        return f"{class_name}\n{self.__str__()}"
