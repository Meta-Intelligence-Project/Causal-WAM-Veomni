# SPDX-License-Identifier: OpenMDW-1.1
"""EgoSuite hand-pose filtering for frame-based action training and validation."""

from ..readers.lerobot import EmptyTemporalSampleError
from .frame_dataset import ActionFrameDataset


class EgoSuiteFrameDataset(ActionFrameDataset):
    """Reject a window if any observation has a flagged hand pose."""

    bad_frame_column = "annotation.bad_frame.pose_hand"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.bad_frame_column not in self.info["features"]:
            raise ValueError(f"{self.root}: missing EgoSuite feature {self.bad_frame_column}")
        self.label_columns.append(self.bad_frame_column)

    def _check_window_labels(self, labels, window_slice):
        flags = labels[self.bad_frame_column][window_slice]
        if flags.ndim != 1 or flags.dtype.kind != "b":
            raise ValueError(f"{self.root}: expected one boolean per frame for {self.bad_frame_column}")
        if flags.any():
            raise EmptyTemporalSampleError(f"Window contains {self.bad_frame_column}")
