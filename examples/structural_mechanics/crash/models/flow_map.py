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

r"""Flow map on a restartable physical state (:class:`GeoTransolverFlowMap`).

One backbone call advances the state of a case by a step of any length ``h``
(physical time), so a trajectory is covered by a few calls of mixed length and
a rollout can start from any physical state, not only from the initial frame:

.. math::

    s_{t+h} = \Phi_\theta(s_t, h \mid c), \qquad s = (x, v, \alpha, z),

with the node positions ``x``, the node velocities ``v``, the accumulated
effective plastic strain ``alpha`` (optional) and a latent vector ``z`` per
node. ``z`` is not carried in from outside: at the start of every rollout it is
computed from ``(x, v, alpha)`` and the case inputs by a small encoder, which
is what makes the rollout restartable from a physical state.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from datapipes.datapipe import SimSample
from torch.utils.checkpoint import checkpoint as ckpt

from physicsnemo.models.geotransolver import GeoTransolver

EPS = 1e-8  # the datapipe's guard in the global-feature standardization

# A training plan of one case: (start frame, segment lengths in frames, split
# fraction of each segment or None).
Plan = tuple[int, list[int], list[float | None]]


def sample_step_schedule(
    rollout_steps: int,
    multiples: list[int],
    generator: torch.Generator | None = None,
) -> list[int]:
    """Random segment lengths, in saved frames, that cover ``rollout_steps``.

    Each segment is drawn uniformly from the multiples that still fit, until
    none fits; the supervised frames are the partial sums, so every prediction
    lands on a saved frame (with ``1`` among the multiples the last frame is
    always reached).
    """
    ks = sorted({int(k) for k in multiples})
    if not ks or ks[0] < 1:
        raise ValueError(f"step multiples must be positive integers, got {multiples}")
    if ks[0] > rollout_steps:
        raise ValueError(
            f"smallest step multiple {ks[0]} exceeds rollout_steps={rollout_steps}"
        )
    steps, t = [], 0
    while True:
        options = [k for k in ks if t + k <= rollout_steps]
        if not options:
            return steps
        steps.append(options[int(torch.randint(len(options), (), generator=generator))])
        t += steps[-1]


def sample_split_fractions(
    num_segments: int,
    split_prob: float,
    generator: torch.Generator | None = None,
) -> list[float | None]:
    """Per segment: ``None`` (one call) or a fraction ``f`` in (0, 1).

    With probability ``split_prob`` a segment of length ``H`` is advanced in
    two calls, ``f H`` then ``(1 - f) H``, with ``f`` uniform; the state in
    between lies at no saved frame and is not supervised.
    """
    out: list[float | None] = []
    for _ in range(num_segments):
        if float(torch.rand((), generator=generator)) < split_prob:
            f = float(torch.rand((), generator=generator))
            out.append(f if 0.0 < f < 1.0 else 0.5)
        else:
            out.append(None)
    return out


class FlowMapState(NamedTuple):
    """Per-node state of one trajectory (a leading dimension batches rollouts)."""

    x: torch.Tensor  # [N, 3] positions (mm)
    v: torch.Tensor  # [N, 3] velocities (mm/ms)
    alpha: torch.Tensor  # [N, 1] effective plastic strain; [N, 0] without plastic_state
    z: torch.Tensor  # [N, latent_dim] latent vector


class FlowMapCondition(NamedTuple):
    """What is fixed over a trajectory and known before it starts."""

    x_ref: torch.Tensor  # [N, 3] initial positions (mm)
    coords: torch.Tensor  # [N, 3] initial positions, datapipe-normalized
    features: torch.Tensor  # [N, F] static node features, datapipe-normalized
    global_embedding: torch.Tensor | None  # [1, 1, G] standardized global features
    pos_mean: torch.Tensor  # [1, 3] datapipe position mean (mm)
    pos_std: torch.Tensor  # [1, 3] datapipe position std (mm)
    v0: torch.Tensor  # [1, 3] initial velocity of the structure (mm/ms)


class FlowMapOutput(NamedTuple):
    """Training output: predictions at the supervised frames and their labels' place."""

    prediction: torch.Tensor  # [N, K, C + 3]: target channels, then the velocity
    target_index: (
        torch.Tensor
    )  # [K] time index into the targets of the cases, concatenated
    velocity_labels: torch.Tensor  # [N, K, 3] finite-difference velocity labels (mm/ms)
    weight: torch.Tensor  # [K] weights that make the loss a mean over cases


class GeoTransolverFlowMap(GeoTransolver):
    r"""Flow map with a restartable state on a GeoTransolver backbone.

    **Step.** With the backbone outputs ``o`` and the scales of ``scales``:

    .. math::

        x' = x + h\,U o_x, \quad v' = v + h\,A o_v, \quad
        \alpha' = \alpha + h\,R\,\mathrm{softplus}(o_\alpha), \quad
        z' = z + h\,o_z / T,

    and the stress at ``t + h`` is read out as ``S softplus(o_s)``. The plastic
    strain cannot decrease. ``h`` is an input channel in milliseconds over
    ``T``, so one network serves every step length. The backbone sees the
    current positions as geometry.

    **Start and restart.** ``z = E(c, x, v, alpha)`` (:meth:`make_state`), at
    the initial frame and at any later state alike. Nothing of an earlier
    rollout is needed to continue from a physical state.

    **Training** (``forward`` in training mode, one rollout per case). A
    rollout starts at the initial frame or, with probability
    ``train_start.mid_prob``, at a true later frame; it advances in segments
    drawn from ``train_steps.multiples`` (saved frames), each split into two
    calls with probability ``train_steps.split_prob``; the segment ends are
    supervised (:class:`FlowMapOutput`, consumed by
    ``trainers.flow_map_trainer.FlowMapTrainer``). With ``equal_calls`` the
    rollouts of one optimizer step, on every GPU, make the same number of
    backbone calls, drawn so that every plan keeps its probability; no GPU then
    waits for a longer rollout and cases side by side need no padding.

    **Inference** (``forward`` in evaluation mode, :meth:`predict`). Every
    saved frame of the case, from the initial frame or from a given state. With
    ``inference_trunk_frames = K`` the state advances in steps of ``K`` frames
    and the frames in between are read off the same batched call, so a
    trajectory of ``T`` frames takes ``T / K`` sequential calls.
    :meth:`rollout` runs any other schedule.

    Parameters
    ----------
    num_time_steps : int
        Saved frames per case, the initial one included (the longest case).
    frame_dt_ms : float
        Physical time between saved frames in milliseconds.
    latent_dim : int
        Width of ``z``; 0 removes the latent vector and its encoder.
    encoder_hidden : int
        Hidden width of the state encoder.
    num_static_features : int
        Static node feature channels of the datapipe (``features``).
    plastic_state : bool
        Carry and predict the effective plastic strain (the first dynamic target).
    stress_output : bool
        Read out a non-negative stress (the dynamic target after the plastic strain).
    initial_velocity_keys : sequence of (str or None)
        Global feature that holds the initial velocity along x, y and z
        (mm/ms); ``None`` means zero along that axis.
    scales : dict
        ``displacement_mm``, ``velocity_mm_per_ms``, ``time_ms`` (inputs);
        ``position_rate_mm_per_ms``, ``acceleration_mm_per_ms2`` (outputs);
        ``plastic_strain``, ``plastic_strain_rate_per_ms`` with
        ``plastic_state``; ``stress`` with ``stress_output``.
    loss_units : dict
        Error units of the non-position channels in the training loss:
        ``velocity_mm_per_ms``, ``plastic_strain``, ``stress``.
    train_steps : dict
        ``multiples`` (segment lengths in saved frames) and ``split_prob``.
    train_start : dict
        ``mid_prob`` and ``end_margin`` (frames between the last possible start
        and the last frame; default: the longest multiple).
    equal_calls, equal_calls_seed : bool, int
        Shared number of backbone calls per optimizer step; the seed must be
        the same on every GPU.
    checkpoint_steps : bool or int
        ``True`` recomputes every backbone call of a training rollout in the
        backward pass, ``False`` none; an integer ``M`` keeps the activations
        of the first ``M`` calls and recomputes the later ones.
    inference_trunk_frames : int
        ``K`` of the evaluation rollout (1: one-frame steps).
    **kwargs
        GeoTransolver arguments. ``functional_dim`` and ``out_dim`` are checked
        against the channel layout below.

    Channels
    --------
    Input: displacement 3, plastic strain 1 (if on), ``z``, ``h`` 1, velocity 3,
    static features. Output: position rate 3, plastic strain rate 1 (if on),
    ``z`` rate, stress 1 (if on), acceleration 3. Targets: ``[x, y, z]``, then
    the plastic strain and the stress as far as they are switched on.
    """

    input_kind = "points"

    def __init__(
        self,
        *,
        num_time_steps: int,
        frame_dt_ms: float,
        scales: dict,
        loss_units: dict,
        latent_dim: int = 16,
        encoder_hidden: int = 64,
        num_static_features: int = 0,
        plastic_state: bool = True,
        stress_output: bool = True,
        initial_velocity_keys: tuple[str | None, ...] = ("velocity_x", None, None),
        train_steps: dict | None = None,
        train_start: dict | None = None,
        equal_calls: bool = False,
        equal_calls_seed: int = 0,
        checkpoint_steps: bool | int = True,
        inference_trunk_frames: int = 1,
        **kwargs,
    ):
        self.rollout_steps = int(num_time_steps) - 1
        self.frame_dt_ms = float(frame_dt_ms)
        self.latent_dim = int(latent_dim)
        self.num_static_features = int(num_static_features)
        self.plastic_state = bool(plastic_state)
        self.stress_output = bool(stress_output)
        self.initial_velocity_keys = tuple(initial_velocity_keys)
        if self.rollout_steps < 1 or self.frame_dt_ms <= 0:
            raise ValueError(
                "num_time_steps must be at least 2 and frame_dt_ms positive"
            )
        if self.latent_dim < 0:
            raise ValueError("latent_dim cannot be negative")
        if len(self.initial_velocity_keys) != 3:
            raise ValueError("initial_velocity_keys needs one entry per axis (x, y, z)")

        def scale(table: dict, key: str, needed: bool = True) -> float:
            if not needed:
                return 1.0
            if key not in table:
                raise KeyError(
                    f"'{key}' is missing in the flow map's scales or loss_units"
                )
            value = float(table[key])
            if value <= 0:
                raise ValueError(f"'{key}' must be positive, got {value}")
            return value

        scales, loss_units = dict(scales), dict(loss_units)
        self.disp_scale = scale(scales, "displacement_mm")
        self.velocity_scale = scale(scales, "velocity_mm_per_ms")
        self.time_scale = scale(scales, "time_ms")
        self.rate_scale = scale(scales, "position_rate_mm_per_ms")
        self.accel_scale = scale(scales, "acceleration_mm_per_ms2")
        self.alpha_scale = scale(scales, "plastic_strain", self.plastic_state)
        self.alpha_rate_scale = scale(
            scales, "plastic_strain_rate_per_ms", self.plastic_state
        )
        self.stress_scale = scale(scales, "stress", self.stress_output)
        self.loss_velocity = scale(loss_units, "velocity_mm_per_ms")
        self.loss_alpha = scale(loss_units, "plastic_strain", self.plastic_state)
        self.loss_stress = scale(loss_units, "stress", self.stress_output)

        steps = dict(train_steps or {})
        self.train_step_multiples = sorted(
            {int(k) for k in steps.get("multiples", [1])}
        )
        self.train_split_prob = float(steps.get("split_prob", 0.0))
        start = dict(train_start or {})
        self.train_start_mid_prob = float(start.get("mid_prob", 0.0))
        margin = start.get("end_margin")
        sample_step_schedule(self.rollout_steps, self.train_step_multiples)  # validates
        self.train_start_end_margin = (
            max(self.train_step_multiples) if margin is None else int(margin)
        )
        if not 0.0 <= self.train_split_prob <= 1.0:
            raise ValueError("train_steps.split_prob must be in [0, 1]")
        if not 0.0 <= self.train_start_mid_prob <= 1.0:
            raise ValueError("train_start.mid_prob must be in [0, 1]")
        if self.train_start_end_margin < self.train_step_multiples[0]:
            raise ValueError(
                "train_start.end_margin must leave room for the shortest segment"
            )
        if self.train_start_mid_prob > 0 and self.start_last(self.rollout_steps) < 1:
            raise ValueError("train_start.end_margin leaves no frame to start from")

        self.equal_calls = bool(equal_calls)
        self._shared_generator = torch.Generator().manual_seed(int(equal_calls_seed))
        self._remaining_calls: list[list[float]] = [[1.0]]
        self._call_tables: dict[int, tuple] = {}
        self.checkpoint_all = (
            bool(checkpoint_steps) if isinstance(checkpoint_steps, bool) else True
        )
        self.checkpoint_after = (
            0 if isinstance(checkpoint_steps, bool) else int(checkpoint_steps)
        )
        if self.checkpoint_after < 0:
            raise ValueError("checkpoint_steps must be true, false or an integer >= 0")
        self._call_index = 0
        self.inference_trunk_frames = int(inference_trunk_frames)
        if self.inference_trunk_frames < 1:
            raise ValueError("inference_trunk_frames must be at least 1")

        na, ns = int(self.plastic_state), int(self.stress_output)
        expected_in = 7 + na + self.latent_dim + self.num_static_features
        expected_out = 6 + na + ns + self.latent_dim
        if kwargs.get("functional_dim") != expected_in:
            raise ValueError(
                f"functional_dim={kwargs.get('functional_dim')} but the input has "
                f"{expected_in} channels (displacement 3 + plastic strain {na} + "
                f"latent {self.latent_dim} + step 1 + velocity 3 + static features "
                f"{self.num_static_features})"
            )
        if kwargs.get("out_dim") != expected_out:
            raise ValueError(
                f"out_dim={kwargs.get('out_dim')} but the output has {expected_out} "
                f"channels (position rate 3 + plastic strain rate {na} + latent "
                f"{self.latent_dim} + stress {ns} + acceleration 3)"
            )
        global_dim = int(kwargs.get("global_dim") or 0)
        super().__init__(**kwargs)

        self.latent_encoder = None
        if self.latent_dim > 0:
            encoder_in = 3 + self.num_static_features + global_dim + 3 + na + 3
            self.latent_encoder = torch.nn.Sequential(
                torch.nn.Linear(encoder_in, encoder_hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(encoder_hidden, encoder_hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(encoder_hidden, self.latent_dim),
            )

    # ------------------------------------------------------------------
    # Condition and state
    # ------------------------------------------------------------------

    @property
    def output_channels(self) -> tuple[str, ...]:
        """Channels of a predicted frame, in the order of the targets."""
        fields = ("plastic_strain",) * int(self.plastic_state) + ("stress",) * int(
            self.stress_output
        )
        return ("x", "y", "z") + fields

    def sample_steps(self, sample: SimSample) -> int:
        """Rollout frames of one case (a case may be shorter than ``num_time_steps``)."""
        target = getattr(sample, "node_target", None)
        if target is None or target.ndim != 3:
            return self.rollout_steps
        steps = int(target.shape[1])
        if not 1 <= steps <= self.rollout_steps:
            raise ValueError(
                f"sample has {steps} rollout frames, the model at most {self.rollout_steps}"
            )
        if target.shape[-1] != len(self.output_channels):
            raise ValueError(
                f"node_target has {target.shape[-1]} channels, expected "
                f"{len(self.output_channels)} {self.output_channels}"
            )
        return steps

    def condition(self, sample: SimSample, data_stats: dict) -> FlowMapCondition:
        """The fixed inputs of one case."""
        coords = sample.node_features["coords"]
        features = sample.node_features.get(
            "features", coords.new_zeros((coords.shape[0], 0))
        )
        if features.shape[-1] != self.num_static_features:
            raise ValueError(
                f"features have {features.shape[-1]} channels, expected "
                f"num_static_features={self.num_static_features}"
            )
        pos_mean = data_stats["node"]["pos_mean"].to(coords).view(1, 3)
        pos_std = data_stats["node"]["pos_std"].to(coords).view(1, 3)
        global_embedding = None
        values = sample.global_features or {}
        scalars = [v.reshape(()) for v in values.values() if v.numel() == 1]
        if scalars:
            global_embedding = torch.stack(scalars).to(coords).view(1, 1, -1)
        # The datapipe standardizes the global features; the velocity is needed
        # in mm/ms, so its standardization is undone with the same statistics.
        v0 = coords.new_zeros((1, 3))
        stats = data_stats.get("global_features") or {}
        keys = list(stats.get("keys") or [])
        for axis, key in enumerate(self.initial_velocity_keys):
            if key is None:
                continue
            if key not in values or key not in keys:
                raise KeyError(
                    f"the initial velocity needs the global feature '{key}' "
                    "(datapipe.global_features)"
                )
            i = keys.index(key)
            v0[0, axis] = values[key].to(coords).reshape(()) * (
                stats["std"][i].to(coords) + EPS
            ) + stats["mean"][i].to(coords)
        return FlowMapCondition(
            x_ref=coords * pos_std + pos_mean,
            coords=coords,
            features=features,
            global_embedding=global_embedding,
            pos_mean=pos_mean,
            pos_std=pos_std,
            v0=v0,
        )

    def label_frame(
        self, sample: SimSample, cond: FlowMapCondition, frame: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Labels of saved frame ``frame`` (0: initial): positions (mm), plastic strain."""
        if frame == 0:
            return cond.x_ref, cond.x_ref.new_zeros(
                (cond.x_ref.shape[0], int(self.plastic_state))
            )
        row = sample.node_target[:, frame - 1].to(cond.x_ref)
        return (
            row[:, :3] * cond.pos_std + cond.pos_mean,
            row[:, 3 : 3 + int(self.plastic_state)],
        )

    def velocity_labels(
        self, sample: SimSample, cond: FlowMapCondition, frames: list[int]
    ) -> torch.Tensor:
        """Velocity labels ``[N, K, 3]`` at frames ``j >= 1``: ``(x_j - x_{j-1}) / dt``."""
        out = []
        for j in frames:
            x1, _ = self.label_frame(sample, cond, int(j))
            x0, _ = self.label_frame(sample, cond, int(j) - 1)
            out.append((x1 - x0) / self.frame_dt_ms)
        return torch.stack(out, dim=1)

    def encode(
        self,
        cond: FlowMapCondition,
        x: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        """Latent vector ``[..., N, latent_dim]`` of a physical state."""
        lead = tuple(x.shape[:-1])
        if self.latent_encoder is None:
            return x.new_zeros(lead + (0,))
        parts = [cond.coords.expand(*lead, -1), cond.features.expand(*lead, -1)]
        if cond.global_embedding is not None:
            g = cond.global_embedding
            parts.append(
                g.reshape(1, -1).expand(*lead, -1)
                if len(lead) == 1
                else g.expand(*lead, -1)
            )
        parts += [
            (x - cond.x_ref) / self.disp_scale,
            alpha / self.alpha_scale,
            v / self.velocity_scale,
        ]
        return self.latent_encoder(torch.cat(parts, dim=-1))

    def make_state(
        self,
        cond: FlowMapCondition,
        x: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor | None = None,
    ) -> FlowMapState:
        """The state that belongs to a physical state given from outside.

        This is the restart: positions (mm), velocities (mm/ms) and, with
        ``plastic_state``, the plastic strain of any time are enough.
        """
        if alpha is None:
            alpha = x.new_zeros(tuple(x.shape[:-1]) + (int(self.plastic_state),))
        return FlowMapState(x=x, v=v, alpha=alpha, z=self.encode(cond, x, v, alpha))

    def initial_state(
        self, sample: SimSample, cond: FlowMapCondition, start_frame: int = 0
    ) -> FlowMapState:
        """State at saved frame ``start_frame``: the initial frame from the case
        inputs, a later frame from the labels (velocity by finite difference)."""
        k0 = int(start_frame)
        if not 0 <= k0 <= self.sample_steps(sample):
            raise ValueError(f"start_frame {k0} is outside the case")
        if k0 == 0:
            return self.make_state(
                cond, cond.x_ref, cond.v0.expand(cond.x_ref.shape[0], 3)
            )
        x, alpha = self.label_frame(sample, cond, k0)
        return self.make_state(
            cond, x, self.velocity_labels(sample, cond, [k0])[:, 0], alpha
        )

    # ------------------------------------------------------------------
    # One step
    # ------------------------------------------------------------------

    def _backbone(
        self,
        local_embedding: torch.Tensor,
        positions: torch.Tensor,
        global_embedding: torch.Tensor | None,
    ) -> torch.Tensor:
        """The only place that knows the backbone's call signature."""
        batched = local_embedding.dim() == 3
        if not batched:
            local_embedding, positions = local_embedding[None], positions[None]
        if global_embedding is not None:
            global_embedding = global_embedding.expand(local_embedding.shape[0], -1, -1)

        def call(local, geometry, local_positions):
            return GeoTransolver.forward(
                self,
                local_embedding=local,
                geometry=geometry,
                local_positions=local_positions,
                global_embedding=global_embedding,
            )

        index = self._call_index  # calls since the start of the rollout
        self._call_index += 1
        if self.training and self.checkpoint_all and index >= self.checkpoint_after:
            out = ckpt(call, local_embedding, positions, positions, use_reentrant=False)
        else:
            out = call(local_embedding, positions, positions)
        return out if batched else out.squeeze(0)

    def step(
        self,
        state: FlowMapState,
        h_ms: float | torch.Tensor,
        cond: FlowMapCondition,
    ) -> tuple[FlowMapState, torch.Tensor]:
        """Advance ``state`` by ``h_ms`` >= 0 milliseconds.

        Returns the next state and the stress at its time (``[N, 0]`` without
        ``stress_output``). A state with a leading dimension ``R`` takes a
        tensor ``h_ms`` of ``R`` step lengths, one per row; a row with
        ``h = 0`` is left unchanged.
        """
        x, v, alpha, z = state
        lead = tuple(x.shape[:-1])
        if torch.is_tensor(h_ms):
            if x.dim() != 3 or h_ms.shape != (x.shape[0],):
                raise ValueError("a tensor h needs a batched state [R, N, 3] and h [R]")
            if bool((h_ms < 0).any()):
                raise ValueError("the step h must be >= 0")
            h = h_ms.to(x).view(-1, 1, 1)
            h_in = (h / self.time_scale).expand(*lead, 1)
        else:
            h = float(h_ms)
            if h < 0:
                raise ValueError("the step h must be >= 0")
            h_in = x.new_full(lead + (1,), h / self.time_scale)
        local = torch.cat(
            [
                (x - cond.x_ref) / self.disp_scale,
                alpha / self.alpha_scale,
                z,
                h_in,
                v / self.velocity_scale,
                cond.features.expand(*lead, -1),
            ],
            dim=-1,
        )
        out = self._backbone(
            local, (x - cond.pos_mean) / cond.pos_std, cond.global_embedding
        )
        softplus = torch.nn.functional.softplus
        a0 = 3 + int(self.plastic_state)  # first latent channel
        f0 = (
            a0 + self.latent_dim + int(self.stress_output)
        )  # first acceleration channel
        rate = self.rate_scale * out[..., 0:3]
        alpha_rate = self.alpha_rate_scale * softplus(out[..., 3:a0])
        latent_rate = out[..., a0 : a0 + self.latent_dim] / self.time_scale
        stress = self.stress_scale * softplus(out[..., a0 + self.latent_dim : f0])
        acceleration = self.accel_scale * out[..., f0 : f0 + 3]
        new = FlowMapState(
            x=x + h * rate,
            v=v + h * acceleration,
            alpha=alpha + h * alpha_rate,
            z=z + h * latent_rate,
        )
        return new, stress

    def _frame(
        self, state: FlowMapState, stress: torch.Tensor, cond: FlowMapCondition
    ) -> torch.Tensor:
        """A predicted frame in the layout of the targets (positions normalized)."""
        return torch.cat(
            [(state.x - cond.pos_mean) / cond.pos_std, state.alpha, stress], dim=-1
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def forward(self, sample: SimSample | list[SimSample], data_stats: dict):
        """Training: :class:`FlowMapOutput` of one rollout per case (a list of
        cases runs side by side). Evaluation: every frame ``[N, T, C]``."""
        if self.training:
            cases = list(sample) if isinstance(sample, (list, tuple)) else [sample]
            return self.rollout_cases(cases, data_stats)
        if isinstance(sample, (list, tuple)):
            raise ValueError("evaluation takes one case at a time")
        return self.predict(sample, data_stats)

    def predict(
        self,
        sample: SimSample,
        data_stats: dict,
        trunk_frames: int | None = None,
        start_frame: int = 0,
        state: FlowMapState | None = None,
    ) -> torch.Tensor:
        """Every saved frame after ``start_frame``: ``[N, T - start_frame, C]``.

        The rollout starts from ``state`` if given (a physical state of frame
        ``start_frame`` wrapped by :meth:`make_state`), else from the initial
        frame, or from the labels of ``start_frame``. With ``trunk_frames = K``
        (default ``inference_trunk_frames``) the state advances ``K`` frames
        per call and the frames in between are steps of ``1 .. K - 1`` frames
        from the same state, evaluated in the same batched call.
        """
        K = self.inference_trunk_frames if trunk_frames is None else int(trunk_frames)
        if K < 1:
            raise ValueError("trunk_frames must be at least 1")
        cond = self.condition(sample, data_stats)
        steps, t = self.sample_steps(sample), int(start_frame)
        if state is None:
            state = self.initial_state(sample, cond, t)
        self._call_index = 0
        frames = []
        while t < steps:
            k = min(K, steps - t)
            if k == 1:
                state, stress = self.step(state, self.frame_dt_ms, cond)
                frames.append(self._frame(state, stress, cond))
            else:
                rows = FlowMapState(*(part.expand(k, *part.shape) for part in state))
                h = self.frame_dt_ms * torch.arange(
                    1, k + 1, device=state.x.device, dtype=state.x.dtype
                )
                rows, stress = self.step(rows, h, cond)
                frames += list(self._frame(rows, stress, cond))
                state = FlowMapState(*(part[-1] for part in rows))
            t += k
        return torch.stack(frames, dim=1)

    def rollout(
        self,
        sample: SimSample,
        data_stats: dict,
        steps: list[int],
        splits: list[float | None] | None = None,
        start_frame: int = 0,
        state: FlowMapState | None = None,
    ) -> tuple[torch.Tensor, list[int]]:
        """Roll out along a given schedule.

        ``steps`` are segment lengths in saved frames from ``start_frame``;
        ``splits[i]`` (a fraction in (0, 1) or ``None``) advances segment ``i``
        in two calls. Returns the predictions at the segment ends ``[N,
        len(steps), C]`` and their saved frames (1-based).
        """
        k0 = int(start_frame)
        splits = [None] * len(steps) if splits is None else list(splits)
        self._check_plan((k0, list(steps), splits), self.sample_steps(sample))
        cond = self.condition(sample, data_stats)
        if state is None:
            state = self.initial_state(sample, cond, k0)
        self._call_index = 0
        outputs, frames, t = [], [], k0
        for k, f in zip(steps, splits):
            H = int(k) * self.frame_dt_ms
            if f is None:
                state, stress = self.step(state, H, cond)
            else:
                state, _ = self.step(state, f * H, cond)
                state, stress = self.step(state, H - f * H, cond)
            t += int(k)
            frames.append(t)
            outputs.append(self._frame(state, stress, cond))
        return torch.stack(outputs, dim=1), frames

    @staticmethod
    def _check_plan(plan: Plan, steps_in_case: int) -> None:
        """Raise ``ValueError`` for a plan whose steps or splits are not valid."""
        k0, steps, splits = plan
        if any(int(k) < 1 for k in steps) or k0 + sum(steps) > steps_in_case:
            raise ValueError(
                f"steps {steps} from frame {k0} must be positive and end by frame "
                f"{steps_in_case}"
            )
        if len(splits) != len(steps) or any(
            f is not None and not 0.0 < f < 1.0 for f in splits
        ):
            raise ValueError(
                f"splits {splits} need one entry per step, each None or in (0, 1)"
            )

    # ------------------------------------------------------------------
    # Training rollouts
    # ------------------------------------------------------------------

    def rollout_cases(
        self,
        samples: list[SimSample],
        data_stats: dict,
        plans: list[Plan] | None = None,
    ) -> FlowMapOutput:
        """One training rollout per case, the cases side by side in each call.

        The cases of one step need the same node count. Plans are drawn per
        case (:meth:`draw_plan`); with ``equal_calls`` they share their number
        of calls, otherwise shorter rollouts are padded with steps ``h = 0``.
        ``target_index`` refers to the targets of the cases concatenated along
        time; ``weight`` makes the loss the mean over the cases of each case's
        mean over its supervised frames.
        """
        B = len(samples)
        lengths = [self.sample_steps(s) for s in samples]
        if plans is None:
            n = None
            if self.equal_calls:
                if len(set(lengths)) != 1:
                    raise ValueError(
                        "equal_calls needs cases of the same length within a step"
                    )
                n = self.shared_call_count(lengths[0])
            plans = [self.draw_plan(S, n) for S in lengths]
        if len(plans) != B:
            raise ValueError("rollout_cases needs one plan per case")
        conds = [self.condition(s, data_stats) for s in samples]
        calls = []  # per case: (step in ms, supervised frame or None) for every call
        for plan, S in zip(plans, lengths):
            self._check_plan(plan, S)
            t, row = int(plan[0]), []
            for k, f in zip(plan[1], plan[2]):
                H = int(k) * self.frame_dt_ms
                t += int(k)
                row += [(H, t)] if f is None else [(f * H, None), (H - f * H, t)]
            calls.append(row)
        num_calls = max(len(row) for row in calls)
        calls = [row + [(0.0, None)] * (num_calls - len(row)) for row in calls]
        starts = [
            self.initial_state(s, c, plan[0])
            for s, c, plan in zip(samples, conds, plans)
        ]
        state = FlowMapState(
            *(
                torch.stack([getattr(s, name) for s in starts])
                for name in FlowMapState._fields
            )
        )
        cond = self._stack_conditions(conds)
        offsets, total = [], 0
        for s in samples:
            offsets.append(total)
            total += s.node_target.shape[1]
        self._call_index = 0
        outputs, index, case, velocity = [], [], [], []
        for c in range(num_calls):
            h = state.x.new_tensor([calls[b][c][0] for b in range(B)])
            state, stress = self.step(state, h, cond)
            for b in range(B):
                frame = calls[b][c][1]
                if frame is None:
                    continue
                row = FlowMapState(*(part[b] for part in state))
                outputs.append(
                    torch.cat([self._frame(row, stress[b], conds[b]), row.v], dim=-1)
                )
                velocity.append(
                    self.velocity_labels(samples[b], conds[b], [frame])[:, 0]
                )
                index.append(offsets[b] + frame - 1)
                case.append(b)
        prediction = torch.stack(outputs, dim=1)
        per_case = [case.count(b) for b in range(B)]
        weight = prediction.new_tensor([len(case) / (B * per_case[b]) for b in case])
        return FlowMapOutput(
            prediction=prediction,
            target_index=torch.tensor(
                index, device=prediction.device, dtype=torch.long
            ),
            velocity_labels=torch.stack(velocity, dim=1),
            weight=weight,
        )

    @staticmethod
    def _stack_conditions(conds: list[FlowMapCondition]) -> FlowMapCondition:
        """Conditions of several cases with a leading case dimension."""
        g = conds[0].global_embedding
        if g is not None:
            g = torch.cat([c.global_embedding for c in conds], dim=0)  # [B, 1, G]
        return conds[0]._replace(
            x_ref=torch.stack([c.x_ref for c in conds]),
            coords=torch.stack([c.coords for c in conds]),
            features=torch.stack([c.features for c in conds]),
            global_embedding=g,
        )

    def loss_units(self) -> list[float]:
        """Error units of the channels after the positions in a training
        prediction: plastic strain, stress (as far as switched on), velocity."""
        fields = [self.loss_alpha] * int(self.plastic_state) + [self.loss_stress] * int(
            self.stress_output
        )
        return fields + [self.loss_velocity] * 3

    # ------------------------------------------------------------------
    # Training plans
    # ------------------------------------------------------------------

    def start_last(self, steps_in_case: int) -> int:
        """Last saved frame a training rollout of a case may start at."""
        return steps_in_case - self.train_start_end_margin

    def start_distribution(self, steps_in_case: int) -> list[tuple[int, float]]:
        """Start frames of a training rollout with their probabilities."""
        last, q = self.start_last(steps_in_case), self.train_start_mid_prob
        if last < 1:
            return [(0, 1.0)]
        return [(0, 1.0 - q)] + [(j, q / last) for j in range(1, last + 1)]

    def draw_plan(
        self, steps_in_case: int | None = None, calls: int | None = None
    ) -> Plan:
        """One training plan; with ``calls`` given, one that makes exactly that
        many backbone calls (:meth:`draw_plan_with_calls`)."""
        S = self.rollout_steps if steps_in_case is None else int(steps_in_case)
        if calls is not None:
            return self.draw_plan_with_calls(int(calls), S)
        k0, last = 0, self.start_last(S)
        if float(torch.rand(())) < self.train_start_mid_prob and last >= 1:
            k0 = 1 + int(torch.randint(last, ()))
        steps = sample_step_schedule(S - k0, self.train_step_multiples)
        return k0, steps, sample_split_fractions(len(steps), self.train_split_prob)

    def remaining_call_table(self, frames: int) -> list[list[float]]:
        """``g[r][c]``: probability that a rollout with ``r`` saved frames left
        makes exactly ``c`` more backbone calls. A segment takes one call, or
        two with probability ``split_prob``. Extended on demand."""
        g = self._remaining_calls
        ks, ps = self.train_step_multiples, self.train_split_prob
        for r in range(len(g), frames + 1):
            row = [0.0] * (2 * r + 1)
            options = [m for m in ks if m <= r]
            if not options:
                row[0] = 1.0
            for m in options:
                for extra, p_extra in ((0, 1.0 - ps), (1, ps)):
                    if p_extra == 0.0:
                        continue
                    w = p_extra / len(options)
                    for c, p in enumerate(g[r - m]):
                        if p:
                            row[c + 1 + extra] += w * p
            g.append(row)
        return g

    def call_count_pmf(self, steps_in_case: int) -> list[float]:
        """Distribution of the number of backbone calls of a training rollout."""
        g = self.remaining_call_table(steps_in_case)
        pmf = [0.0] * (2 * steps_in_case + 1)
        for k0, p in self.start_distribution(steps_in_case):
            for c, value in enumerate(g[steps_in_case - k0]):
                pmf[c] += p * value
        return pmf

    def _call_table(self, steps_in_case: int) -> tuple:
        """``(f, starts, pmf, cdf)`` with ``f[k][c]``: probability that a rollout
        standing at frame ``k`` makes exactly ``c`` more calls. Cached per length."""
        S = int(steps_in_case)
        if S not in self._call_tables:
            g = self.remaining_call_table(S)
            f = [g[S - k] + [0.0] * (2 * S + 1 - len(g[S - k])) for k in range(S + 1)]
            pmf = self.call_count_pmf(S)
            cdf, acc = [], 0.0
            for p in pmf:
                acc += p
                cdf.append(acc)
            self._call_tables[S] = (f, self.start_distribution(S), pmf, cdf)
        return self._call_tables[S]

    def shared_call_count(self, steps_in_case: int | None = None) -> int:
        """Number of backbone calls of this optimizer step's rollouts
        (``equal_calls``): drawn from its distribution with the generator that
        every GPU seeds alike, so all GPUs draw the same number."""
        S = self.rollout_steps if steps_in_case is None else int(steps_in_case)
        _, _, pmf, cdf = self._call_table(S)
        u = float(torch.rand((), generator=self._shared_generator)) * cdf[-1]
        for c, (p, F) in enumerate(zip(pmf, cdf)):
            if p > 0.0 and F >= u:
                return c
        return max(c for c, p in enumerate(pmf) if p > 0.0)

    def draw_plan_with_calls(
        self, calls: int, steps_in_case: int | None = None
    ) -> Plan:
        """A training plan drawn from the default distribution, given that it
        makes exactly ``calls`` backbone calls: the start frame with
        probability ``P(k0) f[k0][calls]``, then each segment and split with
        its default probability times that of finishing with the calls left.
        Drawing ``calls`` from its distribution and then this plan gives every
        plan its default probability."""
        S = self.rollout_steps if steps_in_case is None else int(steps_in_case)
        f, starts, _, _ = self._call_table(S)
        ks, ps, n = self.train_step_multiples, self.train_split_prob, int(calls)

        def pick(weights):
            u = float(torch.rand(())) * sum(weights)
            acc, last = 0.0, None
            for i, w in enumerate(weights):
                if w > 0.0:
                    acc, last = acc + w, i
                    if u < acc:
                        return i
            return last

        if not 0 <= n < len(f[0]) or sum(p * f[k][n] for k, p in starts) <= 0.0:
            raise ValueError(f"no training plan makes {n} calls")
        k0 = starts[pick([p * f[k][n] for k, p in starts])][0]
        steps, splits, k, c = [], [], k0, n
        while True:
            options = [m for m in ks if k + m <= S]
            if not options:
                break
            candidates = [
                (m, extra, p_extra / len(options) * f[k + m][c - 1 - extra])
                for m in options
                for extra, p_extra in ((0, 1.0 - ps), (1, ps))
                if c - 1 - extra >= 0
            ]
            m, extra, _ = candidates[pick([w for _, _, w in candidates])]
            steps.append(m)
            if extra:
                fraction = float(torch.rand(()))
                splits.append(fraction if 0.0 < fraction < 1.0 else 0.5)
            else:
                splits.append(None)
            k, c = k + m, c - 1 - extra
        if c != 0:
            raise RuntimeError(f"plan from frame {k0} ended with {c} calls left")
        return k0, steps, splits
