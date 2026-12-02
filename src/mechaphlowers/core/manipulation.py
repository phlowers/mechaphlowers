# Copyright (c) 2026, RTE (http://www.rte-france.com)
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import logging
import warnings
from copy import copy, deepcopy
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from mechaphlowers.config import options
from mechaphlowers.core.models.balance.span_loads import SpanLoads
from mechaphlowers.core.models.cable.span import ISpan
from mechaphlowers.data.units import Q_
from mechaphlowers.entities.arrays import SectionArray
from mechaphlowers.entities.errors import (
    BalanceEngineWarning,
    DataWarning,
    InvalidManipulationIndex,
    InvalidManipulationKeys,
    InvalidManipulationRange,
)
from mechaphlowers.utils import arr

if TYPE_CHECKING:
    from mechaphlowers.core.models.balance.engine import BalanceEngine

logger = logging.getLogger(__name__)


class Manipulation:
    """Stores and applies geometric manipulations to a SectionArray.

    A Manipulation collects support offsets, rope replacements, and virtual
    support insertions.  Calling [`from_section_array`][mechaphlowers.core.manipulation.Manipulation.from_section_array] produces a **copy** of the
    original [`SectionArray`][mechaphlowers.entities.arrays.SectionArray] whose ``_data`` incorporates every active
    overlay.  The original array is never modified.

    If there are successive calls of the same manipulation, only the last one is taken into account.

    Args:
        section_array: The original (clean) section array to manipulate.
    """

    def __init__(self, section_array: SectionArray) -> None:
        self._section_array = section_array
        self._support_overlay: dict[int, dict[str, float]] = {}
        self._rope_or_chain_overlay: dict[int, dict] = {}
        self._virtual_supports_overlay: dict[int, dict] = {}
        n_supports = len(self._section_array._data)
        self._shifting_distance_support: np.ndarray = np.zeros(
            n_supports, dtype=np.float64
        )
        self._shortening_distance_span: np.ndarray = np.zeros(
            n_supports - 1, dtype=np.float64
        )

    # ── Query helpers ─────────────────────────────────────────────────────

    @property
    def has_manipulations(self) -> bool:
        return (
            self.has_modified_support
            or self.has_rope_or_chain
            or self.has_modified_cable
            or self.has_virtual_support
        )

    @property
    def has_modified_support(self) -> bool:
        return len(self._support_overlay) > 0

    @property
    def has_rope_or_chain(self) -> bool:
        return len(self._rope_or_chain_overlay) > 0

    @property
    def has_virtual_support(self) -> bool:
        return len(self._virtual_supports_overlay) > 0

    @property
    def has_shifting(self) -> bool:
        return bool(np.any(self._shifting_distance_support != 0))

    @property
    def has_shortened_span(self) -> bool:
        return bool(np.any(self._shortening_distance_span != 0))

    @property
    def has_modified_cable(self) -> bool:
        return self.has_shifting or self.has_shortened_span

    # ── Cable shifting ────────────────────────────────────────────────────

    @property
    def shift_support(self) -> np.ndarray:
        """Shifting distance, in meters. ``None`` when no shifting is set."""
        return self._shifting_distance_support

    @property
    def shortening_span(self) -> np.ndarray:
        """Shortening distance, in meters. ``None`` when no shifting is set."""
        return self._shortening_distance_span

    def modify_cable(
        self,
        shift_support: dict[int, float] | None = None,
        shorten_span: dict[int, float] | None = None,
    ) -> None:
        """Validate and store cable shifting values.

        Inputs are sparse dicts mapping indices to values in meters.
        Unspecified supports/spans default to 0.

        Args:
            shift_support (dict[int, float] | None): Horizontal shifting of each support, in meters.
                Dictionary mapping support index (0-based) to shift value. The first and last
                supports (index 0 and ``support_number - 1``) are enforced to 0. If ``None``,
                no shifting is applied.
            shorten_span (dict[int, float] | None): Span length modification, in meters.
                Dictionary mapping span index (0-based) to shortening value. Positive values
                shorten the spans, negative values lengthen them. If ``None``, no shortening
                is applied.

        Raises:
            InvalidManipulationIndex: If a support or span index is out of range.
        """
        n_supports = len(self._section_array._data)
        n_spans = n_supports - 1

        shift_support = shift_support or {}
        shorten_span = shorten_span or {}

        # Validate indices
        for idx in shift_support:
            if idx < 0 or idx >= n_supports:
                raise InvalidManipulationIndex(
                    f"shift_support index {idx} is out of range (0 to {n_supports - 1})"
                )
        for idx in shorten_span:
            if idx < 0 or idx >= n_spans:
                raise InvalidManipulationIndex(
                    f"shorten_span index {idx} is out of range (0 to {n_spans - 1})"
                )

        # Convert to numpy arrays
        shift_support_arr = np.zeros(n_supports, dtype=np.float64)
        for idx, val in shift_support.items():
            shift_support_arr[idx] = val

        shorten_span_arr = np.zeros(n_spans, dtype=np.float64)
        for idx, val in shorten_span.items():
            shorten_span_arr[idx] = val

        # Enforce constraints: shifting_distance first and last are 0
        if abs(shift_support_arr[0]) > 0.0 or abs(shift_support_arr[-1]) > 0.0:
            logger.warning(
                "shift_support first and last values must be 0 (support based). "
                "Enforcing this constraint."
            )
            warnings.warn(
                "First and last values of shift_support have been reset to 0",
                BalanceEngineWarning,
            )
        shift_support_arr[0] = 0.0
        shift_support_arr[-1] = 0.0

        # Store in private attributes
        self._shifting_distance_support = shift_support_arr
        self._shortening_distance_span = shorten_span_arr

        logger.debug(
            f"Cable shifting stored: shift_support={shift_support_arr}, shorten_span={shorten_span_arr}"
        )

    def reset_cable(self) -> None:
        """Remove cable shifting.

        Does nothing if no shifting has been applied.
        """
        if len(self._shifting_distance_support) == 0:
            logger.debug("reset_cable called but no shifting was applied.")
            return
        self._shifting_distance_support = np.array([])
        self._shortening_distance_span = np.array([])
        logger.debug("Cable shifting cleared.")

    def _compute_shift_delta(self) -> np.ndarray:
        """Per-span cable length delta from shifting and shortening.

        Must only be called when ``_shifting_distance_support`` is not None.

        Returns:
            Array of length ``n_spans`` (original indices, before any
            virtual-support expansion).
        """
        assert len(self._shifting_distance_support) > 0
        assert len(self._shortening_distance_span) > 0
        shift_span = (
            self._shifting_distance_support[:-1]
            - self._shifting_distance_support[1:]
        )
        return -shift_span - self._shortening_distance_span

    def compute_shifted_L_ref(
        self, initial_L_ref: np.ndarray, *, expand: bool | None = None
    ) -> np.ndarray:
        """Compute L_ref with cable shifting and shortening applied.

        When virtual supports are present the shift vector is expanded to
        match the split span count (zeros inserted for new right sub-spans).

        Args:
            initial_L_ref: Reference cable lengths (span-based).
            expand: Controls virtual-support expansion of the shift vector.

                - ``None`` (default): auto-detect — expand if virtual supports
                  are active.
                - ``True``: force expansion (caller guarantees *initial_L_ref*
                  is already split).
                - ``False``: never expand (original span indices only).

        Returns:
            Shifted L_ref array with same length as *initial_L_ref*.
        """
        if len(self._shifting_distance_support) == 0:
            return initial_L_ref

        shifted_length = self._compute_shift_delta()

        should_expand = (
            expand if expand is not None else self.has_virtual_support
        )
        if should_expand and self._virtual_supports_overlay:
            for offset, span_idx in enumerate(
                sorted(self._virtual_supports_overlay.keys())
            ):
                # The virtual node splits span_idx into left (same index) and
                # right (new index at span_idx + offset + 1).  The shift stays
                # on the left sub-span; insert 0 for the right sub-span.
                insert_pos = span_idx + offset + 1
                shifted_length = np.insert(shifted_length, insert_pos, 0.0)

        return initial_L_ref + shifted_length

    # ── Support manipulation ──────────────────────────────────────────────

    def modify_support(
        self, support_modification: dict[int, dict[str, float]]
    ) -> None:
        """Apply additive offsets to support geometry.

        Stores the offsets as an overlay applied by [`from_section_array`][mechaphlowers.core.manipulation.Manipulation.from_section_array].
        Use [`reset_support`][mechaphlowers.core.manipulation.Manipulation.reset_support] to remove the overlay.

        For each affected support, ``counterweight_mass`` is set to 0 in
        the applied copy.

        Args:
            support_modification: Dictionary mapping support index (0-based) to
                offsets.  Each value is a dict with optional keys:

                - ``"y"``: added to ``crossarm_length`` (meters)
                - ``"z"``: added to ``conductor_attachment_altitude`` (meters)

        Raises:
            InvalidManipulationIndex: If a support index is out of range.
            InvalidManipulationKeys: If an inner dict contains keys other than ``"y"`` or ``"z"``.

        Examples:
            >>> manip.modify_support({1: {"z": 2.0, "y": -1.0}})
            >>> manip.modify_support({0: {"z": 0.5}, 2: {"y": 3.0}})
        """
        n_supports = len(self._section_array._data)
        allowed_keys = {"y", "z"}

        for idx, offsets in support_modification.items():
            if idx < 0 or idx >= n_supports:
                raise InvalidManipulationIndex(
                    f"Support index {idx} is out of range [0, {n_supports - 1}]"
                )
            invalid_keys = set(offsets.keys()) - allowed_keys
            if invalid_keys:
                raise InvalidManipulationKeys(
                    f"Invalid keys {invalid_keys} for support {idx}. Allowed keys: {allowed_keys}"
                )

        self._support_overlay = support_modification
        logger.debug(f"Support manipulation applied: {support_modification}")

    def reset_support(self) -> None:
        """Remove the support manipulation overlay.

        Does nothing if no manipulation has been applied.

        Examples:
            >>> manip.modify_support({1: {"z": 5.0}})
            >>> manip.reset_support()
        """
        if len(self._support_overlay) == 0:
            logger.debug(
                "reset_support called but no manipulation was applied."
            )
            return

        self._support_overlay = {}
        logger.debug("Support manipulation reset to original values.")

    # ── Rope manipulation ─────────────────────────────────────────────────

    def set_rope_or_chain(
        self,
        rope_or_chain: dict[int, dict],
    ) -> None:
        """Override insulator length and mass for specified supports with rope values.

        The override is applied by [`from_section_array`][mechaphlowers.core.manipulation.Manipulation.from_section_array]; the original ``_data``
        is never modified.
        Use [`reset_rope`][mechaphlowers.core.manipulation.Manipulation.reset_rope] to remove the overlay.

        For each affected support, ``counterweight_mass`` is set to 0 in
        the applied copy. The arm attachment stays fixed: on intermediate
        supports, ``conductor_attachment_altitude`` is shifted by
        ``insulator_length - rope_length``.

        If no mass or lineic_mass is given, and type is rope: using default lineic mass.

        Args:
            rope_or_chain: Dictionary mapping support index (0-based) to
                offsets.  Each value is a dict with optional keys:

                - ``"type"``: `chain` or `rope`. Stored but unused for computation. Used for graphs
                - ``"length"``: added to ``insulator_length`` (meters).
                - ``"mass"``: added to ``mass`` (meters). Will ignore `"lineic_mass"` if given
                - ``"lineic_mass"``: if mass is not set, computes new value to ``mass`` (meters).

        Raises:
            InvalidManipulationIndex: If a support index is out of range.

        Examples:
            >>> manip.set_rope_or_chain({1: {"type": "chain", "length": 5, "mass": 50}})
            >>> manip.set_rope_or_chain(
            ...     {2: {"type": "rope", "length": 5, "lineic_mass": 0.01}}
            ... )
            >>> manip.set_rope_or_chain(
            ...     {2: {"type": "chain", "length": 5, "mass": 50, "lineic_mass": 0.01}}
            ... )  # `mass` will override `lineic_mass`
        """
        n_supports = len(self._section_array._data)
        required_keys = {"type", "length"}

        for support_index, insulator in rope_or_chain.items():
            if support_index < 0 or support_index >= n_supports:
                raise InvalidManipulationIndex(
                    f"Support index {support_index} is out of range [0, {n_supports - 1}]"
                )

            missing_keys = required_keys - set(insulator.keys())
            if missing_keys:
                raise InvalidManipulationKeys(
                    f"Missing keys {missing_keys} for span {support_index}. Required: {required_keys}"
                )
            if "mass" in insulator and "lineic_mass" in insulator:
                warning_message = f"Both mass and lineic_mass were provided for support {support_index}.\nlineic_mass will be ignored."
                logger.warning(warning_message)
                warnings.warn(warning_message, DataWarning)
            if "mass" not in insulator:
                lineic_mass = insulator.get(
                    "lineic_mass", options.data.rope_lineic_mass_default
                )
                insulator["mass"] = lineic_mass * insulator["length"]
        self._rope_or_chain_overlay = rope_or_chain
        logger.debug(f"Rope manipulation applied: {rope_or_chain}")

    def reset_rope(self) -> None:
        """Remove the rope overlay.

        Does nothing if no rope manipulation has been applied.

        Examples:
            >>> manip.set_rope_or_chain({1: {"type": "chain", "length": 5, "mass": 50}})
            >>> manip.reset_rope()
        """
        if len(self._rope_or_chain_overlay) == 0:
            logger.debug(
                "reset_rope called but no rope manipulation was applied."
            )
            return
        self._rope_or_chain_overlay = {}
        logger.debug("Rope manipulation cleared.")

    # ── Virtual support ───────────────────────────────────────────────────

    def set_virtual_support(
        self, virtual_support: dict[int, dict[str, float]]
    ) -> None:
        """Insert virtual supports.

        Each virtual support splits the span containing it.
        The override is applied by [`from_section_array`][mechaphlowers.core.manipulation.Manipulation.from_section_array]; the original ``_data``
        is never modified.
        Use [`reset_virtual_support`][mechaphlowers.core.manipulation.Manipulation.reset_virtual_support] to remove all virtual supports.

        Args:
            virtual_support: Dictionary mapping left-support index (0-based,
                must not be the last support) to a dict with keys:

                - ``"x"``: distance from the left support in meters.
                - ``"y"``: lateral offset in meters.
                - ``"z"``: ``conductor_attachment_altitude`` of the new
                  virtual support in meters.
                - ``"insulator_length"``: insulator length in meters.
                - ``"insulator_mass"``: insulator mass in kg.
                - ``"hanging_cable_point_from_left_support"``: distance from
                  the left support to the cable hanging point in meters.

        Raises:
            InvalidManipulationIndex: If a span index is out of range.
            InvalidManipulationRange: If ``x`` or ``hanging_cable_point_from_left_support`` is
                out of the allowed range.
            InvalidManipulationKeys: If required keys are missing.

        Examples:
            >>> manip.set_virtual_support(
            ...     {
            ...         1: {
            ...             "x": 200.0,
            ...             "y": 0.0,
            ...             "z": 55.0,
            ...             "insulator_length": 3.0,
            ...             "insulator_mass": 500.0,
            ...             "hanging_cable_point_from_left_support": 200.0,
            ...         }
            ...     }
            ... )
        """
        n_supports = len(self._section_array._data)
        required_keys = {
            "x",
            "y",
            "z",
            "insulator_length",
            "insulator_mass",
            "hanging_cable_point_from_left_support",
        }

        for span_idx, vs in virtual_support.items():
            if span_idx < 0 or span_idx >= n_supports - 1:
                raise InvalidManipulationIndex(
                    f"Span index {span_idx} is out of range [0, {n_supports - 2}]"
                )
            missing_keys = required_keys - set(vs.keys())
            if missing_keys:
                raise InvalidManipulationKeys(
                    f"Missing keys {missing_keys} for span {span_idx}. Required: {required_keys}"
                )
            span_length = float(
                self._section_array._data["span_length"].iloc[span_idx]
            )
            crossarm_left = float(
                self._section_array._data["crossarm_length"].iloc[span_idx]
            )
            crossarm_right = float(
                self._section_array._data["crossarm_length"].iloc[span_idx + 1]
            )
            x = vs["x"]
            x_lower = -abs(crossarm_left)
            x_upper = abs(span_length) + abs(crossarm_right)
            if x <= x_lower or x >= x_upper:
                raise InvalidManipulationRange(
                    f"x={x} is out of range ({x_lower}, {x_upper}) for span {span_idx}"
                )
            hcp = vs["hanging_cable_point_from_left_support"]
            if hcp <= x_lower or hcp >= x_upper:
                raise InvalidManipulationRange(
                    f"hanging_cable_point_from_left_support={hcp} is out of range ({x_lower}, {x_upper}) for span {span_idx}"
                )

        self._virtual_supports_overlay = virtual_support
        logger.debug(f"Virtual support overlay updated: {virtual_support}")

    def reset_virtual_support(self) -> None:
        """Remove all virtual supports.

        Does nothing if no virtual supports have been added.

        Examples:
            >>> manip.set_virtual_support({...})
            >>> manip.reset_virtual_support()
        """
        if len(self._virtual_supports_overlay) == 0:
            logger.debug(
                "reset_virtual_support called but no virtual support was added."
            )
            return
        self._virtual_supports_overlay = {}
        logger.debug("Virtual support overlay cleared.")

    def reset_all(self) -> None:
        """Remove all active manipulations.

        Calls [`reset_support`][mechaphlowers.core.manipulation.Manipulation.reset_support],
        [`reset_rope`][mechaphlowers.core.manipulation.Manipulation.reset_rope],
        [`reset_virtual_support`][mechaphlowers.core.manipulation.Manipulation.reset_virtual_support],
        and [`reset_cable`][mechaphlowers.core.manipulation.Manipulation.reset_cable] in sequence.
        Does nothing for each manipulation that was not active.

        Examples:
            >>> manip.modify_support({1: {"z": 2.0}})
            >>> manip.set_rope_or_chain({1: {"type": "chain", "length": 5, "mass": 50}})
            >>> manip.reset_all()  # both overlays cleared
        """
        self.reset_support()
        self.reset_rope()
        self.reset_virtual_support()
        self.reset_cable()
        logger.debug("All manipulations reset.")

    # ── Apply ─────────────────────────────────────────────────────────────

    def from_section_array(self, section_array: SectionArray) -> SectionArray:
        """Create a copy of the section array with all manipulations backed up into ``_data``.

        The original section array is never modified.
        The returned copy has:

        * Support offsets applied to ``conductor_attachment_altitude`` / ``crossarm_length``
        * Rope values replacing ``insulator_length`` / ``insulator_mass``,
          with ``conductor_attachment_altitude`` shifted to keep the arm fixed
        * ``counterweight_mass`` set to 0 for affected supports
        * Virtual support rows inserted

        Args:
            section_array: The original (clean) section array.

        Returns:
            A new [`SectionArray`][mechaphlowers.entities.arrays.SectionArray] whose ``_data`` reflects every
            active overlay.
        """
        original = section_array
        raw_data = original._data.copy()
        input_units = original.input_units

        # Apply support overlay
        if self.has_modified_support:
            for idx, offsets in self._support_overlay.items():
                if "z" in offsets:
                    raw_data.loc[idx, "conductor_attachment_altitude"] = cast(
                        float,
                        raw_data.loc[idx, "conductor_attachment_altitude"],
                    ) + self._to_input(
                        offsets["z"],
                        "conductor_attachment_altitude",
                        input_units,
                    )
                if "y" in offsets:
                    raw_data.loc[idx, "crossarm_length"] = cast(
                        float, raw_data.loc[idx, "crossarm_length"]
                    ) + self._to_input(
                        offsets["y"], "crossarm_length", input_units
                    )

        # Apply rope or chain overlay
        if self.has_rope_or_chain:
            original_insulator_length = original.data["insulator_length"]
            last_idx = len(raw_data) - 1
            for idx, rope_or_chain in self._rope_or_chain_overlay.items():
                # Arm is fixed: the cable attachment absorbs the length change
                # (only on intermediate supports, see get_edge_arm_coords).
                if 0 < idx < last_idx:
                    delta = (
                        float(original_insulator_length.iloc[idx])
                        - rope_or_chain["length"]
                    )
                    raw_data.loc[idx, "conductor_attachment_altitude"] = cast(
                        float,
                        raw_data.loc[idx, "conductor_attachment_altitude"],
                    ) + self._to_input(
                        delta,
                        "conductor_attachment_altitude",
                        input_units,
                    )
                raw_data.loc[idx, "insulator_length"] = self._to_input(
                    rope_or_chain["length"], "insulator_length", input_units
                )
                raw_data.loc[idx, "insulator_mass"] = self._to_input(
                    rope_or_chain["mass"],
                    "insulator_mass",
                    input_units,
                )

        # Counterweight masking for affected supports
        affected: set[int] = set()
        if self.has_modified_support:
            affected |= set(self._support_overlay.keys())
        if self.has_rope_or_chain:
            affected |= set(self._rope_or_chain_overlay.keys())
        if "counterweight_mass" in raw_data.columns and affected:
            for idx in affected:
                raw_data.loc[idx, "counterweight_mass"] = 0.0

        # Virtual support insertion
        if self.has_virtual_support:
            raw_data = self._apply_virtual_supports_overlay(
                raw_data, input_units
            )

        # Create new SectionArray from manipulated data
        sa = SectionArray(
            raw_data,
            bundle_number=original.bundle_number,
        )
        sa.input_units = original.input_units.copy()
        sa._angle_direction = original._angle_direction
        sa.geolocator = copy(original.geolocator)

        applied = []
        if self.has_modified_support:
            applied.append(f"support_overlay={self._support_overlay}")
        if self.has_rope_or_chain:
            applied.append(f"rope_overlay={self._rope_or_chain_overlay}")
        if self.has_virtual_support:
            applied.append(
                f"virtual_supports_overlay={list(self._virtual_supports_overlay.keys())}"
            )
        if self.has_modified_cable:
            applied.append(
                f"cable_shifting={self._shifting_distance_support}, cable_shortening={self._shortening_distance_span}"
            )
        logger.debug(
            "from_section_array applied: %s",
            ", ".join(applied) if applied else "no overlays",
        )
        return sa

    def build_new_span_loads_virtual_support(
        self, span_loads: SpanLoads
    ) -> SpanLoads:
        """Return a span loads object to inject back to BalanceEngine
        If virtual support, will adjust to match the new array lengths
        If no virtual support, will simply return a copy of SpanLoads

        Args:
            span_loads (SpanLoads): SpanLoads object to operate on

        Returns:
            SpanLoads: modified (or not modified) copy of the input
        """
        new_span_loads = deepcopy(span_loads)
        # check if span_loads has the length before manipulation
        # if not: means that span_loads already has the correct length (probably)
        has_default_length = (
            len(span_loads.load_position) == len(self._section_array.data) - 1
        )
        if self._virtual_supports_overlay and has_default_length:
            sorted_span_indices = sorted(self._virtual_supports_overlay.keys())
            for offset, span_idx in enumerate(sorted_span_indices):
                effective_idx = span_idx + offset
                # no load if adding a virtual support in the middle of the span
                new_span_loads.load_position[effective_idx] = 0.0
                new_span_loads.load_mass[effective_idx] = 0.0
                # insert a value into the array for the new virtual support
                new_span_loads.load_position = np.insert(
                    new_span_loads.load_position, effective_idx, 0.0
                )
                new_span_loads.load_mass = np.insert(
                    new_span_loads.load_mass, effective_idx, 0.0
                )
        return new_span_loads

    def span_index_after_virtual_support(self, span_index: int) -> int | None:
        """Map a span index before manipulation to its index in the span loads built by
        [`build_new_span_loads_virtual_support`][mechaphlowers.core.manipulation.Manipulation.build_new_span_loads_virtual_support].

        Args:
            span_index: Span index (0-based) before manipulation.

        Returns:
            The span index after virtual support insertion, or ``None`` if the
            span is split by a virtual support (its load is dropped).

        Raises:
            InvalidManipulationIndex: If ``span_index`` is out of range.
        """
        n_spans = len(self._section_array.data) - 1
        if span_index < 0 or span_index >= n_spans:
            raise InvalidManipulationIndex(
                f"Span index {span_index} is out of range [0, {n_spans - 1}]"
            )
        if len(self._virtual_supports_overlay) == 0:
            return span_index
        if span_index in self._virtual_supports_overlay:
            return None
        n_inserted_before = sum(
            1 for idx in self._virtual_supports_overlay if idx < span_index
        )
        return span_index + n_inserted_before

    def initialize_engine(
        self,
        clean_engine: BalanceEngine,
        section_array: SectionArray,
        initial_L_ref: np.ndarray,
    ) -> BalanceEngine:
        """Build a target [`BalanceEngine`][mechaphlowers.core.models.balance.engine.BalanceEngine] with manipulated geometry.

        The returned engine has ``L_ref`` / ``initial_L_ref`` injected from
        outside and its adjustment is **blocked** — only ``solve_change_state``
        may be called on it.

        Steps performed:

        1. Split ``initial_L_ref`` if virtual supports are present.
        2. Apply cable shifting to the (possibly split) ``L_ref``.
        3. Create a new [`BalanceEngine`][mechaphlowers.core.models.balance.engine.BalanceEngine] from *section_array*
           (the manipulated copy produced by [`from_section_array`][mechaphlowers.core.manipulation.Manipulation.from_section_array]).
        4. Inject ``L_ref`` and block adjustment.

        Args:
            clean_engine: The engine that ran the adjustment on clean geometry.
                Its ``span_model`` is used for virtual-support L_ref splitting.
            section_array: The manipulated section array (output of
                [`from_section_array`][mechaphlowers.core.manipulation.Manipulation.from_section_array]).
            initial_L_ref: ``initial_L_ref`` from the clean adjustment solve.

        Returns:
            A configured [`BalanceEngine`][mechaphlowers.core.models.balance.engine.BalanceEngine] ready for
            ``solve_change_state`` calls.
        """
        from mechaphlowers.core.models.balance.engine import BalanceEngine

        L_ref = initial_L_ref.copy()

        # Virtual-support L_ref splitting (must happen before shifting so
        # that the split uses the clean, unshifted L_ref)
        if self.has_virtual_support:
            L_ref = self.compute_split_L_ref(L_ref, clean_engine.span_model)

        # Cable shifting (applied after split so the shift maps to correct
        # expanded span indices — the shift only affects the left sub-span
        # adjacent to the shifted support)
        if self.has_modified_cable:
            L_ref = self.compute_shifted_L_ref(L_ref, expand=True)

        # Build target engine
        target_engine = BalanceEngine(
            cable_array=clean_engine.cable_array,
            section_array=section_array,
            span_model_type=clean_engine.span_model_type,
            deformation_model_type=clean_engine.deformation_model_type,
            virtual_supports_list=sorted(
                self._virtual_supports_overlay.keys()
            ),
            original_line_angle=clean_engine.section_array.data[
                "line_angle"
            ].to_numpy(),
        )

        # Propagate clean engine's solved node state to the target engine so
        # that span_model effective lengths are consistent with the injected
        # L_ref. Without this, nodes retain default positions (dx=±insulator_length,
        # dz=0 for anchors) which inflate effective spans and can lead to
        # an impossible catenary configuration.
        clean_state = clean_engine.balance_model.state_vector
        expanded_state = self._expand_state_vector_for_virtual_supports(
            clean_state
        )
        target_engine.balance_model.state_vector = expanded_state
        target_engine.balance_model.update()

        # Inject L_ref and block adjustment. The target engine's balance model is already initialized with the manipulated section array
        target_engine.L_ref = L_ref
        target_engine.balance_model.L_ref = L_ref

        return target_engine

    # ── Virtual support L_ref splitting ───────────────────────────────────

    def compute_split_L_ref(
        self,
        initial_L_ref: np.ndarray,
        span_model: ISpan,
    ) -> np.ndarray:
        """Split ``initial_L_ref`` to account for virtual support insertion.

        Each impacted span is split into two semi-spans using the span
        model's ``compute_partial_L`` method.

        Args:
            initial_L_ref: Reference cable lengths from the clean solve
                (span-based, ``n_supports - 1`` elements).
            span_model: The clean engine's span model (must have
                ``compute_partial_L`` and ``span_length``).

        Returns:
            Expanded L_ref array with additional entries for virtual spans.
        """
        if len(self._virtual_supports_overlay) == 0:
            return initial_L_ref

        n_spans = int(initial_L_ref.shape[0])
        hanging_points = np.zeros(n_spans, dtype=np.float64)
        impacted_spans = np.zeros(n_spans, dtype=bool)

        for span_idx in sorted(self._virtual_supports_overlay.keys()):
            if 0 <= span_idx < n_spans:
                hanging_points[span_idx] = float(
                    self._virtual_supports_overlay[span_idx][
                        "hanging_cable_point_from_left_support"
                    ]
                )
                impacted_spans[span_idx] = True

        new_L_ref = initial_L_ref.copy()

        new_L_ref_0 = arr.decr(
            span_model.compute_partial_L(new_a=arr.incr(hanging_points))
        )[impacted_spans]
        new_L_ref_1 = new_L_ref[impacted_spans] - new_L_ref_0

        new_L_ref[impacted_spans] = new_L_ref_1
        new_L_ref = np.insert(
            new_L_ref, np.where(impacted_spans)[0], new_L_ref_0
        )

        return new_L_ref

    def _expand_state_vector_for_virtual_supports(
        self, state_vector: np.ndarray
    ) -> np.ndarray:
        """Expand a state vector to account for virtual support insertions.

        Each virtual support inserts a new suspension node into the section
        array.  This method inserts a ``[0.0, 0.0]`` pair (neutral
        displacement) at the corresponding position in the state vector so
        that it matches the target engine's node count.

        Args:
            state_vector: State vector from the clean engine
                (size ``2 * n_original_nodes``).

        Returns:
            Expanded state vector (size ``2 * (n_original_nodes + n_virtual)``).
        """
        if len(self._virtual_supports_overlay) == 0:
            return state_vector

        result = state_vector.copy()
        for offset, span_idx in enumerate(
            sorted(self._virtual_supports_overlay.keys())
        ):
            # Virtual node is inserted at position span_idx + offset + 1 in
            # the expanded node list (after the left support of that span).
            insert_node_idx = span_idx + offset + 1
            insert_pos = insert_node_idx * 2
            result = np.insert(result, insert_pos, [0.0, 0.0])

        return result

    # ── Private helpers ───────────────────────────────────────────────────

    def _to_input(
        self,
        value: float,
        column: str,
        input_units: dict | None = None,
    ) -> float:
        """Convert *value* from SI (target units) to input units for *column*.

        Args:
            value: Value in SI / target units.
            column: Column name used to look up the target unit.
            input_units: Explicit unit mapping to use.  When ``None`` the
                mapping from ``self._section_array.input_units`` is used as a
                fallback (only correct when operating on the instance's own
                section array).
        """
        target = SectionArray.target_units[column]
        units = (
            input_units
            if input_units is not None
            else self._section_array.input_units
        )
        inp = units.get(column, target)
        if inp == target:
            return value
        return float(Q_(value, target).to(inp).magnitude)

    def _apply_virtual_supports_overlay(
        self,
        raw_data: pd.DataFrame,
        input_units: dict | None = None,
    ) -> pd.DataFrame:
        """Insert virtual support rows into *raw_data* (in input units)."""

        if len(self._virtual_supports_overlay) == 0:
            logger.warning(
                "_apply_virtual_supports_overlay called but no virtual support overlay is set; returning original data."
            )
            return raw_data
        sorted_span_indices = sorted(self._virtual_supports_overlay.keys())
        # should be rad
        for offset, span_idx in enumerate(sorted_span_indices):
            virtual_support = self._virtual_supports_overlay[span_idx]
            effective_idx = span_idx + offset

            x = self._to_input(
                virtual_support["x"], "span_length", input_units
            )
            y = self._to_input(
                virtual_support["y"], "span_length", input_units
            )

            original_span_length = cast(
                float, raw_data.loc[effective_idx, "span_length"]
            )
            # Called l_0 and l_1 in the documentation
            new_span_length_0 = np.sqrt(x**2 + y**2)
            new_span_length_1 = np.sqrt((original_span_length - x) ** 2 + y**2)
            # gamma_0, gamma_1
            line_angle_0, line_angle_1 = raw_data["line_angle"][
                effective_idx : effective_idx + 2
            ]
            # assume target unit for line_angle is still rad
            beta_0 = self._to_input(
                np.arctan2(y, x), "line_angle", input_units
            )
            beta_1 = self._to_input(
                np.arctan2(y, original_span_length - x),
                "line_angle",
                input_units,
            )
            # alpha_0, alpha_1, alpha_2
            new_angle_0 = line_angle_0 + beta_0
            new_angle_1 = -(beta_0 + beta_1)
            new_angle_2 = line_angle_1 + beta_1
            # Modify left support
            raw_data.loc[effective_idx, "span_length"] = new_span_length_0
            raw_data.loc[effective_idx, "line_angle"] = new_angle_0

            # Build virtual row
            virtual_row: dict[str, object] = {
                col: np.nan for col in raw_data.columns
            }
            virtual_row.update(
                {
                    "name": f"virtual_{span_idx}",
                    "suspension": True,
                    "conductor_attachment_altitude": self._to_input(
                        float(virtual_support["z"]),
                        "conductor_attachment_altitude",
                        input_units,
                    ),
                    "crossarm_length": self._to_input(
                        0.0, "crossarm_length", input_units
                    ),
                    "line_angle": new_angle_1,
                    "insulator_length": self._to_input(
                        max(float(virtual_support["insulator_length"]), 0.01),
                        "insulator_length",
                        input_units,
                    ),
                    "span_length": new_span_length_1,
                    "insulator_mass": self._to_input(
                        float(virtual_support["insulator_mass"]),
                        "insulator_mass",
                        input_units,
                    ),
                }
            )
            raw_data.loc[effective_idx + 1, "line_angle"] = new_angle_2

            for optional_col, fill in (
                ("counterweight_mass", 0.0),
                (
                    "sagging_parameter",
                    raw_data.loc[effective_idx, "sagging_parameter"],
                ),
                (
                    "sagging_temperature",
                    raw_data.loc[effective_idx, "sagging_temperature"],
                ),
            ):
                if optional_col in raw_data.columns:
                    virtual_row[optional_col] = fill

            if "ground_altitude" in raw_data.columns:
                virtual_row["ground_altitude"] = (
                    float(virtual_support["z"])
                    - options.ground.default_support_length
                )

            virtual_df = pd.DataFrame([virtual_row])
            top = raw_data.iloc[: effective_idx + 1]
            bottom = raw_data.iloc[effective_idx + 1 :]
            raw_data = pd.concat([top, virtual_df, bottom], ignore_index=True)

        return raw_data
