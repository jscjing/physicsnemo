# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trainer of the flow-map recipes (``training.trainer_class``).

The generic loop supervises every frame of a sample with the position loss. A
flow map (:class:`models.flow_map.GeoTransolverFlowMap`) returns the frames its
training rollout ended segments on, with the node velocity as extra channels;
this trainer pairs them with their labels and measures every channel in its own
error unit. ``training.cases_per_step`` cases share one optimizer step on a GPU.
"""

from __future__ import annotations

import torch
from datapipes.datapipe import SimSample
from metrics.losses import PositionLoss
from torch.amp import autocast
from train import Trainer


class CaseGroup(list):
    """The cases of one optimizer step; moves like a sample."""

    def to(self, device: torch.device) -> "CaseGroup":
        """Move every case of the group to ``device``; returns the group."""
        for sample in self:
            sample.to(device)
        return self


def collate_cases(batch: list[SimSample]) -> list[CaseGroup]:
    """One group per step (the loop takes element 0 of what the loader yields)."""
    return [CaseGroup(batch)]


def flow_map_loss(
    output,
    samples: SimSample | list[SimSample],
    position_loss: PositionLoss,
    units: list[float],
) -> torch.Tensor:
    """Loss of a flow map's training output.

    Positions are measured as the configured position loss measures them
    (millimetres over ``training.loss_scale_mm``), every other channel in its
    unit of ``units`` (the model's ``loss_units``): plastic strain, stress and
    the node velocity, as far as the model predicts them. The result is the
    mean over cases of each case's mean squared error over its supervised
    frames, nodes and channels.
    """
    cases = list(samples) if isinstance(samples, (list, tuple)) else [samples]
    target = torch.cat([case.node_target for case in cases], dim=1)
    target = target.index_select(1, output.target_index.to(target.device))
    target = torch.cat([target, output.velocity_labels.to(target)], dim=-1)
    prediction = output.prediction
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction {tuple(prediction.shape)} and its labels "
            f"{tuple(target.shape)} differ"
        )
    if prediction.shape[-1] != 3 + len(units):
        raise ValueError(
            f"{len(units)} error units for {prediction.shape[-1] - 3} channels "
            "after the positions"
        )
    position = position_loss.scaled_error(prediction[..., :3], target[..., :3])
    fields = (prediction[..., 3:].float() - target[..., 3:].float()) / (
        position.new_tensor(units)
    )
    per_frame = torch.cat([position, fields], dim=-1).square().mean(dim=(0, 2))
    return (per_frame * output.weight.to(per_frame)).mean()


class FlowMapTrainer(Trainer):
    """``Trainer`` for models that return a flow map's training output.

    Options read from ``cfg.training`` beyond the generic ones:
    ``cases_per_step`` (default 1; the cases of a step need the same node
    count). The position loss must be ``loss: mse`` in ``loss_space: physical``.
    """

    def __init__(self, cfg, logger0):
        super().__init__(cfg, logger0)
        if self.position_loss.kind != "mse" or self.position_loss.space != "physical":
            raise ValueError(
                "the flow map is trained in error units: set training.loss=mse and "
                "training.loss_space=physical"
            )
        self.cases_per_step = int(cfg.training.get("cases_per_step", 1))
        if self.cases_per_step < 1:
            raise ValueError("training.cases_per_step must be at least 1")
        if self.cases_per_step > 1:
            self.dataloader = torch.utils.data.DataLoader(
                self.dataloader.dataset,
                batch_size=self.cases_per_step,
                shuffle=False,
                drop_last=True,
                pin_memory=True,
                num_workers=cfg.training.num_dataloader_workers,
                sampler=self.sampler,
                collate_fn=collate_cases,
                generator=self.loader_generators.get("train"),
            )
            logger0.info(
                f"{self.cases_per_step} cases per optimizer step and GPU: "
                f"{len(self.dataloader)} steps per epoch"
            )

    def forward(self, sample):
        """The training loss of one case or of one group of cases."""
        model = getattr(self.model, "module", self.model)
        with autocast(device_type="cuda", enabled=self.amp, dtype=self.amp_dtype):
            output = self.model(sample=sample, data_stats=self.data_stats)
            loss = flow_map_loss(output, sample, self.position_loss, model.loss_units())
        self.last_loss_components = {"trajectory": loss.detach()}
        return loss
