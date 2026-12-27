# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from copy import copy
from pathlib import Path

from ultralytics.models import yolo
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import DEFAULT_CFG, RANK


class SegmentationTrainer(yolo.detect.DetectionTrainer):
    """A class extending the DetectionTrainer class for training based on a segmentation model.

    This trainer specializes in handling segmentation tasks, extending the detection trainer with segmentation-specific
    functionality including model initialization, validation, and visualization.

    Attributes:
        loss_names (tuple[str]): Names of the loss components used during training.

    Examples:
        >>> from ultralytics.models.yolo.segment import SegmentationTrainer
        >>> args = dict(model="yolo11n-seg.pt", data="coco8-seg.yaml", epochs=3)
        >>> trainer = SegmentationTrainer(overrides=args)
        >>> trainer.train()
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict | None = None, _callbacks=None):
        """Initialize a SegmentationTrainer object."""
        if overrides is None:
            overrides = {}
        overrides["task"] = "segment"
        super().__init__(cfg, overrides, _callbacks)
        self._det_teacher = None

    def _setup_det_teacher(self):
        teacher_path = getattr(self.args, "dbm_teacher_det", None)
        if teacher_path and self._det_teacher is None:
            from ultralytics.nn.tasks import load_checkpoint
            from ultralytics.utils.torch_utils import unwrap_model
            teacher, _ = load_checkpoint(teacher_path, device=self.device, inplace=True)
            teacher = teacher.float().eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            if hasattr(teacher.model[-1], "capture_neck_feats"):
                teacher.model[-1].capture_neck_feats = True
            st_head = unwrap_model(self.model).model[-1]
            if hasattr(st_head, "capture_neck_feats"):
                st_head.capture_neck_feats = True
            self._det_teacher = teacher

    def preprocess_batch(self, batch: dict) -> dict:
        batch = super().preprocess_batch(batch)
        if self.model.training and getattr(self.args, "dbm_teacher_det", None):
            self._setup_det_teacher()
            if self._det_teacher is not None:
                import torch
                with torch.no_grad():
                    self._det_teacher(batch["img"])
                feats = getattr(self._det_teacher.model[-1], "_last_neck_feats", None)
                if feats is not None:
                    batch["_det_teacher_feats"] = [f.detach() for f in feats]
                    self._det_teacher.model[-1]._last_neck_feats = None
        return batch

    def get_model(self, cfg: dict | str | None = None, weights: str | Path | None = None, verbose: bool = True):
        """Initialize and return a SegmentationModel with specified configuration and weights.

        Args:
            cfg (dict | str, optional): Model configuration. Can be a dictionary, a path to a YAML file, or None.
            weights (str | Path, optional): Path to pretrained weights file.
            verbose (bool): Whether to display model information during initialization.

        Returns:
            (SegmentationModel): Initialized segmentation model with loaded weights if specified.

        Examples:
            >>> trainer = SegmentationTrainer()
            >>> model = trainer.get_model(cfg="yolo11n-seg.yaml")
            >>> model = trainer.get_model(weights="yolo11n-seg.pt", verbose=False)
        """
        model = SegmentationModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)

        return model

    def get_validator(self):
        """Return an instance of SegmentationValidator for validation of YOLO model."""
        self.loss_names = "box_loss", "seg_loss", "cls_loss", "dfl_loss"
        return yolo.segment.SegmentationValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )
