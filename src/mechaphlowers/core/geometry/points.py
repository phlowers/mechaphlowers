# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

from typing import Callable, Self, TypeVar

import numpy as np
from typing_extensions import Literal  # type: ignore[attr-defined]

from mechaphlowers.config import options as cfg
from mechaphlowers.core.geometry.line_angles import (
    CablePlane,
    get_attachment_coords,
    get_insulator_layer,
    get_supports_coords,
    get_supports_layer,
)
from mechaphlowers.core.geometry.references import (
    cable_to_beta_plane,
    cable_to_localsection_frame,
    project_coords,
    translate_cable_to_support_from_attachments,
    translate_to_absolute_frame,
)
from mechaphlowers.core.geometry.rotation import rotation_quaternion_same_axis
from mechaphlowers.core.models.cable.span import ISpan
from mechaphlowers.core.models.external_loads import CableLoads
from mechaphlowers.entities.arrays import ObstacleArray, SectionArray


def stack_nan(coords: np.ndarray) -> np.ndarray:
    """Stack NaN values to the coords array to ensure consistent shape when plot and separate layers in a 2D array."""
    stack_array = np.zeros((coords.shape[0], 1, coords.shape[2])) * np.nan
    return np.concatenate((coords, stack_array), axis=1).reshape(
        -1, 3, order='C'
    )


def vectors_to_coords(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """Convert 3 vectors of coordinates into an array of points.

    Takes 3 numpy arrays representing x, y, and z coordinates and combines them into a single array of 3D points.
    The input vector format is expected to be (N, L) where N is the number of points per layer and L is the number of layers.
    The output will be an array of shape (number of layers, number of points, 3) where each row represents a point in 3D space.

    Args:
        x (np.ndarray): Array of x-coordinates (N, L)
        y (np.ndarray): Array of y-coordinates (N, L)
        z (np.ndarray): Array of z-coordinates (N, L)

    Returns:
        np.ndarray: Array of points with shape (L,N,3) where N is the length of input vectors

    """
    return np.array([x, y, z]).T


def coords_to_points(coords: np.ndarray) -> np.ndarray:
    """Convert the support coordinates to a format suitable for plotting.

    Args:
        coords (np.ndarray): A 3D array of shape (layers, n_points, 3) where each row is a point (x, y, z).

    Returns:
        np.ndarray: A 2D array of shape (number of points, 3) where each row is a point (x, y, z).
    """
    return coords.reshape(-1, 3, order='F')


class Points:
    """This class handles a set of points in 3D space, represented as a 3D numpy array.
    The points are stored in a 3D array with shape (number of layers, number of points, 3),
    where the last dimension represents the x, y, and z coordinates of each point.

    It provides methods to convert the coordinates to vectors, points, and to create a Points object from.

    Do not use this class directly, use the factory methods `from_vectors` or `from_coords`.

    Examples:
        >>> points = Points.from_vectors(x, y, z)
        >>> span0, span1, span2, ... = points.coords
        >>> span0
        array([[x0, y0, z0],
            [x1, y1, z1],
            ...
            ])
    """

    def __init__(self, coords: np.ndarray):
        if coords.ndim != 3 or coords.shape[2] != 3:
            raise ValueError(
                "Coordinates must be a 3D array with shape (number of layers, number of points, 3)"
            )
        self.coords = coords

    @property
    def vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert the coordinates to vectors. Returns the x, y, z coordinates as separate 2D arrays.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Three 2D arrays representing the x, y, and z coordinates.

        Examples:
            >>> x, y, z = points.vectors
            >>> x
            array([[x0_span0, x0_span1, x0_span2],
                [x1_span0, x1_span1, x1_span2],
                ...
                ])

        """
        return (
            self.coords[:, :, 0].T,
            self.coords[:, :, 1].T,
            self.coords[:, :, 2].T,
        )

    def points(self, stack=False) -> np.ndarray:
        """Convert the coordinates to a 2D array of points for plotting or other uses.

        Args:
            stack (bool, optional): If True, stack NaN values to separate spans when plotting. Defaults to False.

        Returns:
            np.ndarray: A 2D array of shape (number of points, 3) where each row is a point (x, y, z).

        Examples:
            >>> points_array = points.points(stack=False)
            >>> points_array
            array([[x0, y0, z0],
                [x1, y1, z1],
                [x2, y2, z2],
                ...
                ])
            >>> points_array_stacked = points.points(stack=True)
            >>> points_array_stacked
            array([[x0_span0, y0_span0, z0_span0],
                [x1_span0, y1_span0, z1_span0],
                [x2_span0, y2_span0, z2_span0],
                ...
                [nan, nan, nan]
                [x0_span1, y0_span1, z0_span1],
                ...
                ])
        """
        if stack is False:
            return coords_to_points(self.coords)
        else:
            return stack_nan(self.coords)

    def flat_layer(self) -> np.ndarray:
        """Convert the coordinates to a 2D array of points with a column dedicated to layer number for plotting or other uses as dataframe usage.

        Not implemented yet

        Returns:
            np.ndarray: A 2D array of shape (number of layers x number of points, 4) where each row is a point (num layer, x, y, z).
        """
        raise NotImplementedError

    def __repr__(self):
        return f"Points(coords={self.coords})"

    def __len__(self):
        """Return the number of points."""
        return self.coords.shape[0]

    @classmethod
    def from_vectors(cls, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Self:
        # Mypy does not support the Self type from typing
        """Create Points from a vector of coordinates.

        Args:
            x (np.ndarray): Array of x-coordinates (N, L).
            y (np.ndarray): Array of y-coordinates (N, L).
            z (np.ndarray): Array of z-coordinates (N, L).

        Returns:
            Points: An instance of the Points class containing the coordinates.

        Raises:
            ValueError: If x, y, or z are not 2D arrays.
        """
        if x.ndim != 2 or y.ndim != 2 or z.ndim != 2:
            raise ValueError("x, y, and z must be 2D arrays")

        return cls(vectors_to_coords(x, y, z))

    @classmethod
    def from_coords(cls, coords: np.ndarray) -> Self:
        """Create Points from separate x, y, and z coordinates.
        Args:
            coords (np.ndarray): A 3D array of shape (layers, n_points, 3) where each row is a point (x, y, z).

        Returns:
            Points: An instance of the Points class containing the coordinates.
        """
        return cls(coords)


class SparsePoints:
    """Class handle set of 3D points grouped by objects, but all objects do not have the same number of points.

    Main use case is for managing obstacle points.
    """

    def __init__(
        self,
        object_name: list,
        point_index: np.ndarray,
        span_index: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        object_type: list,
    ) -> None:
        self.object_name = object_name
        self.point_index = point_index
        self.span_index = span_index
        self.x = x
        self.y = y
        self.z = z
        self.object_type = object_type

    @classmethod
    def builder_from_obstacle_array(
        cls, obstacle_array: ObstacleArray
    ) -> Self:
        data = obstacle_array.data
        object_name = data["name"].to_list()
        point_index = data["point_index"].to_numpy()
        span_index = data["span_index"].to_numpy()
        x = data["x"].to_numpy()
        y = data["y"].to_numpy()
        z = data["z"].to_numpy()
        object_type = data["object_type"].to_list()
        return cls(object_name, point_index, span_index, x, y, z, object_type)

    @property
    def coords(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z]).T

    # TODO: test this
    @coords.setter
    def coords(self, new_coords: np.ndarray) -> None:
        self.x = new_coords[:, 0]
        self.y = new_coords[:, 1]
        self.z = new_coords[:, 2]

    def update_vectors(self, x, y, z) -> None:
        self.x = x
        self.y = y
        self.z = z

    @property
    def vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Warning: not same format than Points.vectors,
        # here ([x0, x1, x2,...], [y0, y1, y2,...], [z0, z1, z2,...])
        # instead of array([[x0_span0, x0_span1, x0_span2], [x1_span0, x1_span1, x1_span2], ...])
        return self.x, self.y, self.z

    def points(self, stack=False) -> np.ndarray:
        """
        [[x0, y0, z0], # first obstacle
        [x1, y1, z1],
        [np.nan, np.nan, np.nan], # separator if stack=True
        [x0, y0, z0], # second obstacle
        [x1, y1, z1],
        [x2, y2, z2],
        [np.nan, np.nan, np.nan], # separator if stack=True
        ]
        """
        points = self.coords
        # This method assume that points are correctly ordered by object and point index
        if stack:
            # get indices at the beginning of each object
            insert_indices = np.nonzero(self.point_index == 0)[0]
            nan_array = np.array([np.nan, np.nan, np.nan])
            points = np.insert(points, insert_indices, nan_array, axis=0)
        return points

    def dict_coords(self) -> dict:
        """Returns a dictionary storing object coordinates.

        Key is object name, value is coordinates of object.

        Format: {'obs_0': [[x0, y0, z0], [x1, y1, z1], ...]}
        """
        points = self.points()
        split_indices = np.nonzero(self.point_index == 0)[0]
        if len(split_indices) > 1:
            array_coords = np.split(points, split_indices[1:], axis=0)
        else:
            array_coords = [points]
        dict_coords = {}
        for i in range(len(split_indices)):
            object_name = self.object_name[split_indices[i]]
            dict_coords[object_name] = array_coords[i]
        return dict_coords

    def __repr__(self):
        return f"SparsePoints(coords={self.coords})"


PointsT = TypeVar("PointsT", Points, SparsePoints)


class CoordsCalculator:
    def __init__(
        self,
        section_array: SectionArray,
        span_model: ISpan,
        cable_loads: CableLoads,
        get_displacement: Callable[[], np.ndarray],
        virtual_supports_overlay: dict,
        original_line_angle: np.ndarray,
        obstacle_array: ObstacleArray | None = None,
        additional_points_array: ObstacleArray | None = None,
        **_,
    ):
        """Initialize the CoordsCalculator object with section parameters and a span model.

        Args:
            section_array (SectionArray): section array
            span_model (ISpan): The span model to use for the points generation.
            cable_loads (CableLoads): cable loads, used for beta angle
            get_displacement (Callable): function that returns an array of chain displacement. Usually, comes from BalanceModel.get_displacement()
        """
        if obstacle_array is None:
            obstacle_array = ObstacleArray.build_empty_array()
        if additional_points_array is None:
            additional_points_array = ObstacleArray.build_empty_array()
        self.store_references(
            section_array,
            span_model,
            cable_loads,
            get_displacement,
            obstacle_array,
            additional_points_array,
            virtual_supports_overlay,
            original_line_angle,
        )
        self.reset()

    def store_references(
        self,
        section_array: SectionArray,
        span_model: ISpan,
        cable_loads: CableLoads,
        get_displacement: Callable[[], np.ndarray],
        obstacle_array: ObstacleArray,
        additional_points_array: ObstacleArray,
        virtual_supports_overlay: dict,
        original_line_angle: np.ndarray,
    ):
        self.cable_loads = cable_loads
        self.section_array = section_array
        self.span_model = span_model
        self.get_displacement = get_displacement
        self.obstacle_array = obstacle_array
        self.additional_points_array = additional_points_array
        self.virtual_supports_overlay = virtual_supports_overlay
        self.original_line_angle = original_line_angle

    def reset(self):
        span_length = self.section_array.data.span_length.to_numpy()
        conductor_attachment_altitude = (
            self.section_array.data.conductor_attachment_altitude.to_numpy()
        )
        crossarm_length = self.section_array.data.crossarm_length.to_numpy()
        insulator_length = self.section_array.data.insulator_length.to_numpy()
        line_angle = self.section_array.data.line_angle.to_numpy()
        ground_altitude = self.section_array.data.ground_altitude.to_numpy()

        self.plane = CablePlane(
            span_length,
            conductor_attachment_altitude,
            crossarm_length,
            insulator_length,
            line_angle,
            beta=self.cable_loads.load_angle,
            get_displacement=self.get_displacement,
            get_attachments_coords=self.get_attachments_coords,
        )

        (
            self.supports_ground_coords,
            self.center_arm_coords,
            self.edge_arm_coords,
            self.attachment_coords,
        ) = get_supports_coords(
            span_length,
            line_angle,
            conductor_attachment_altitude,
            crossarm_length,
            insulator_length,
            self.plane.displacement_vector.dxdydz_global_frame,
            ground_altitude,
        )

        self.line_angle = line_angle
        self.crossarm_length = crossarm_length
        self.insulator_length = insulator_length
        self.set_cable_coordinates(resolution=cfg.graphics.resolution)
        self.refresh_sparse_points()

    def set_cable_coordinates(self, resolution: int) -> None:
        """Set the span in the cable frame 2D coordinates based on the span model and resolution."""
        self.x_cable, self.z_cable = self.span_model.get_coords(resolution)

    def refresh_sparse_points(self) -> None:
        """Refresh coordinates for both obstacle_array and additional_points_array."""
        self.obstacles_points = SparsePoints.builder_from_obstacle_array(
            self.obstacle_array
        )
        self.compute_sparse_points_coords(
            self.obstacle_array, self.obstacles_points
        )

        self.additional_points = SparsePoints.builder_from_obstacle_array(
            self.additional_points_array
        )
        self.compute_sparse_points_coords(
            self.additional_points_array, self.additional_points
        )

    def refresh_obstacles(self) -> None:
        """Need to be called when any modification to obstacle_array occurs"""
        self.obstacles_points = SparsePoints.builder_from_obstacle_array(
            self.obstacle_array
        )
        self.compute_sparse_points_coords(
            self.obstacle_array, self.obstacles_points
        )

    def refresh_additional_points(self) -> None:
        """Need to be called when any modification to additional_points_array occurs"""
        self.additional_points = SparsePoints.builder_from_obstacle_array(
            self.additional_points_array
        )
        self.compute_sparse_points_coords(
            self.additional_points_array, self.additional_points
        )

    def compute_obstacle_coords(self) -> SparsePoints:
        return self.compute_sparse_points_coords(
            self.obstacle_array, self.obstacles_points
        )

    def compute_additional_points_coords(self) -> SparsePoints:
        return self.compute_sparse_points_coords(
            self.additional_points_array, self.additional_points
        )

    def compute_sparse_points_coords(
        self, array: ObstacleArray, sparse_pts: SparsePoints
    ) -> SparsePoints:
        local_obstacles_coords = array.get_coords()
        # using original line_angle and indices, before factoring in virtual_supports
        # if no virtual_support, everything is the same
        azimuth_line = np.cumsum(self.original_line_angle)
        span_index = array.data["span_index"].to_numpy()

        # override this span_index if virtual_supports?
        azimuth_line_obstacles = azimuth_line[span_index]

        rotated_coords = rotation_quaternion_same_axis(
            local_obstacles_coords,
            azimuth_line_obstacles,
            rotation_axis=np.array([0, 0, 1]),
        )
        x_rotated, y_rotated, z_rotated = rotated_coords.T

        # supports_ground_coords have new indexing that counts virtual supports
        # adapting the "span_index" variable to match the new indexing
        if self.virtual_supports_overlay:
            vs_adapted_span_index = self.original_span_index_to_expanded(
                span_index, list(self.virtual_supports_overlay.keys())
            )
        else:
            vs_adapted_span_index = span_index

        x_absolute, y_absolute, z_absolute = translate_to_absolute_frame(
            x_rotated,
            y_rotated,
            z_rotated,
            self.supports_ground_coords[vs_adapted_span_index],
        )
        # A solution would be to store vs_adapted_span_index in sparse_pts,
        # to avoid post treatment for distances, but could bring other indexing issues
        sparse_pts.update_vectors(x_absolute, y_absolute, z_absolute)
        return sparse_pts

    @staticmethod
    def original_span_index_to_expanded(
        span_index: np.ndarray, vs_list: list | np.ndarray
    ):
        """Converts an array of span_index from original indexing (without virtual supports)
        to new indexing (with virtual supports)
        """

        nb_frame_to_add = []
        vs_array = np.array(vs_list)
        for element in span_index:
            nb_frame_to_add.append(np.sum(vs_array < element))
        vs_adapted_span_index = span_index + np.array(
            nb_frame_to_add, dtype=int
        )
        return vs_adapted_span_index

    def get_attachments_coords(self):
        self.attachment_coords = get_attachment_coords(
            self.edge_arm_coords,
            self.plane.displacement_vector.dxdydz_global_frame,
        )
        return self.attachment_coords

    @property
    def beta(self) -> np.ndarray:
        """Get the beta angles for the cable spans.
        Beta is the angle du to the load on the cable"""
        return self.cable_loads.load_angle

    def span_in_cable_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get spans as vectors in the cable frame."""
        # Rotate the cable with an angle to represent the wind
        self.set_cable_coordinates(resolution=cfg.graphics.resolution)
        x_span, y_span, z_span = cable_to_beta_plane(
            self.x_cable[:, :-1],
            self.z_cable[:, :-1],
            self.beta[:-1],
            self.plane.a_chain[:-1],
            self.plane.b_chain[:-1],
        )
        return x_span, y_span, z_span

    def span_in_localsection_frame(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get spans as vectors in the localsection frame."""
        x_span, y_span, z_span = self.span_in_cable_frame()
        x_span, y_span, z_span = cable_to_localsection_frame(
            x_span, y_span, z_span, self.plane.azimuth_angle[:-1]
        )
        return x_span, y_span, z_span

    def span_in_section_frame(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get spans as vectors in the section frame."""
        # TODO: warning here : double call to set_cable_coordinates
        x_span, y_span, z_span = self.span_in_localsection_frame()
        x_span, y_span, z_span = translate_cable_to_support_from_attachments(
            x_span,
            y_span,
            z_span,
            self.get_attachments_coords(),
        )
        return x_span, y_span, z_span

    def get_spans(
        self, frame: Literal["cable", "localsection", "section"]
    ) -> Points:
        """get_spans

        Get the spans Points in the specified frame.

        Args:
            frame (Literal['cable', 'localsection', 'section']): frame

        Raises:
            ValueError: If the frame is not one of 'cable', 'localsection', or 'section'.

        Returns:
            Points: Points object containing the spans in the specified frame.
        """
        self.set_cable_coordinates(resolution=cfg.graphics.resolution)
        if frame == "cable":
            x_span, y_span, z_span = self.span_in_cable_frame()
        elif frame == "localsection":
            x_span, y_span, z_span = self.span_in_localsection_frame()
        elif frame == "section":
            x_span, y_span, z_span = self.span_in_section_frame()
        else:
            raise ValueError(
                "Frame must be 'cable', 'localsection' or 'section'"
            )

        return Points.from_vectors(x_span, y_span, z_span)

    def get_supports(self) -> Points:
        """Get the supports in the section frame."""
        supports_layers = get_supports_layer(
            self.supports_ground_coords,
            self.center_arm_coords,
            self.edge_arm_coords,
        )
        return Points.from_coords(supports_layers)

    def get_sea_level_supports(self) -> Points:
        """Get the supports in the section frame."""
        return Points.from_coords(self.supports_ground_coords)

    def get_insulators(self) -> Points:
        """Get the insulators in the section frame."""
        insulator_layers = get_insulator_layer(
            self.edge_arm_coords,
            self.get_attachments_coords(),
        )
        return Points.from_coords(insulator_layers)

    # Proposition: call get_points_for_plot and build the dict from this
    def obstacles_dict(self, project=False, frame_index=0) -> dict:
        if hasattr(self, "obstacle_array"):
            self.compute_obstacle_coords()
            obstacles_points = self.obstacles_points
            if project:
                self._validate_frame_index(frame_index)
                (obstacles_points,) = self.project_to_selected_frame(
                    [obstacles_points], frame_index
                )
            return obstacles_points.dict_coords()
        else:
            return {}

    def _validate_frame_index(self, frame_index: int) -> None:
        if frame_index >= len(self.line_angle) or frame_index < 0:
            raise ValueError(
                f"frame_index out of range. Expected value between 0 and {len(self.line_angle)}, received {frame_index}"
            )

    # After GroupPoints: should return a GroupPoints object
    def get_points_for_plot(
        self,
        project=False,
        frame_index=0,
        # origin_position: Literal[
        #     "support", "attachment", "absolute"
        # ] = "attachment",
    ) -> tuple[Points, Points, Points]:
        """Get Points objects for span, supports and insulators.
        Can be used for plotting 2D or 3D graphs.

        Args:
            project (bool, optional): Set to True if 2d graph: this project all objects into a support frame. Defaults to False.
            frame_index (int, optional): Index of the frame the projection is made. Should be between 0 and nb_supports-1 included. Unused if project is set to False. Defaults to 0.

        Returns:
            tuple[Points, Points, Points]: Points for spans, supports and insulators respectively.

        Raises:
            ValueError: frame_index is out of range
        """
        spans_points: Points = self.get_spans("section")
        supports_points: Points = self.get_supports()
        insulators_points: Points = self.get_insulators()
        # TODO: remove this -> will eventually be delegated to GroupPoints
        if project:
            self._validate_frame_index(frame_index)
            spans_points, supports_points, insulators_points = (
                self.project_to_selected_frame(
                    [spans_points, supports_points, insulators_points],
                    frame_index,
                )
            )
        return spans_points, supports_points, insulators_points

    # TODO: remove this -> will eventually be delegated to GroupPoints
    def project_to_selected_frame(
        self,
        points_array: list[PointsT],
        frame_index: int,
    ) -> list[PointsT]:
        """Project points object into a support frame.

        Used for 2D plots that need to be projected in a specific frame.

        Args:
            points_array (list[PointsT]): array of Points of SparsePoints objects
            frame_index (int): Index of the frame the projection is made.

        Returns:
            list[PointsT]: array of points object projected in local frame
            projected into the frame of support number `frame_index`.
        """
        translation_vector = -self.get_supports().coords[frame_index, 0]
        # set z coordinate to zero
        translation_vector[2] = 0.0
        angle_to_project = np.cumsum(self.line_angle)[frame_index]
        result_points = []
        for original_points in points_array:
            new_points = compute_new_frame(
                original_points, translation_vector, angle_to_project
            )
            # invert y axis to get more natural view
            x, y, z = new_points.vectors
            new_points.coords = np.array([x, -y, z]).T
            result_points.append(new_points)
        return result_points


# TODO: add inplace argument?
def compute_new_frame(
    points: PointsT,
    translation_vector: np.ndarray,
    angle_to_project: np.float64,
) -> PointsT:
    """Change the frame of the given Points by applying a translation and a rotation.

    Args:
        points (Points): points to transform
        translation_vector (np.ndarray): translation vector to apply
        angle_to_project (np.float64): angle of the rotation in radians

    Returns:
        Points: new Points object in the new frame
    """
    points.coords = points.coords + translation_vector

    points.coords = rotate_vector(points.vectors, angle_to_project).T
    return points


def rotate_vector(vector_to_rotate, angle_to_project):
    x, y, z = vector_to_rotate
    x, y = project_coords(x, y, angle_to_project)
    result_vector = np.array([x, y, z])
    return result_vector
