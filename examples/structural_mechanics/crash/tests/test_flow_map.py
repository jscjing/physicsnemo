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

"""Tests of the flow map (models.flow_map) and its trainer's loss, with the
GeoTransolver backbone replaced by a small differentiable stand-in."""

import math
import os
import sys

import pytest
import torch

THIS_DIR = os.path.dirname(__file__)
CRASH_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
if CRASH_DIR not in sys.path:
    sys.path.insert(0, CRASH_DIR)

import models.flow_map as flow_map  # noqa: E402
from datapipes.datapipe import SimSample  # noqa: E402
from metrics.losses import PositionLoss  # noqa: E402

DT = 2.0
SCALES = {
    "displacement_mm": 100.0,
    "velocity_mm_per_ms": 5.0,
    "time_ms": 100.0,
    "position_rate_mm_per_ms": 5.0,
    "acceleration_mm_per_ms2": 1.0,
    "plastic_strain": 0.1,
    "plastic_strain_rate_per_ms": 0.002,
    "stress": 0.5,
}
UNITS = {"velocity_mm_per_ms": 1.0, "plastic_strain": 0.05, "stress": 0.1}
GLOBAL_KEYS = ["velocity_x", "thickness_scale"]
GLOBAL_MEAN = torch.tensor([-5.0, 1.0])
GLOBAL_STD = torch.tensor([1.6, 0.25])


@pytest.fixture(autouse=True)
def stub_backbone(monkeypatch):
    """A linear map of (inputs, positions, global features) in place of GeoTransolver."""

    def init(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        generator = torch.Generator().manual_seed(0)
        width = kwargs["functional_dim"] + 3 + int(kwargs.get("global_dim") or 0)
        self.stub = torch.nn.Linear(width, kwargs["out_dim"])
        with torch.no_grad():
            self.stub.weight.copy_(
                0.3 * torch.randn(self.stub.weight.shape, generator=generator)
            )
            self.stub.bias.zero_()

    def forward(
        self,
        local_embedding=None,
        geometry=None,
        local_positions=None,
        global_embedding=None,
    ):
        parts = [local_embedding, geometry]
        if global_embedding is not None:
            parts.append(global_embedding.expand(-1, local_embedding.shape[1], -1))
        return torch.tanh(self.stub(torch.cat(parts, dim=-1)))

    monkeypatch.setattr(flow_map.GeoTransolver, "__init__", init, raising=False)
    monkeypatch.setattr(flow_map.GeoTransolver, "forward", forward, raising=False)


def make_stats():
    return {
        "node": {
            "pos_mean": torch.tensor([10.0, -20.0, 5.0]),
            "pos_std": torch.tensor([100.0, 700.0, 60.0]),
        },
        "global_features": {
            "mean": GLOBAL_MEAN,
            "std": GLOBAL_STD,
            "keys": GLOBAL_KEYS,
        },
    }


def make_sample(N=6, T=13, seed=0, velocity=-7.0, fields=2):
    """A case with T frames: normalized positions, plastic strain, stress."""
    g = torch.Generator().manual_seed(seed)
    coords = torch.randn(N, 3, generator=g)
    positions = coords[:, None] + 0.02 * torch.randn(N, T - 1, 3, generator=g).cumsum(1)
    plastic = 0.01 * torch.rand(N, T - 1, 1, generator=g).cumsum(1)
    stress = torch.rand(N, T - 1, 1, generator=g)
    target = torch.cat([positions, plastic, stress][: 1 + fields], dim=-1)
    raw = torch.tensor([velocity, 1.3])
    standardized = (raw - GLOBAL_MEAN) / (GLOBAL_STD + flow_map.EPS)
    return SimSample(
        node_features={"coords": coords, "features": torch.zeros(N, 0)},
        node_target=target,
        global_features={k: standardized[i] for i, k in enumerate(GLOBAL_KEYS)},
    )


def make_model(T=13, latent_dim=4, plastic_state=True, stress_output=True, **overrides):
    na, ns = int(plastic_state), int(stress_output)
    kwargs = dict(
        num_time_steps=T,
        frame_dt_ms=DT,
        scales=SCALES,
        loss_units=UNITS,
        latent_dim=latent_dim,
        plastic_state=plastic_state,
        stress_output=stress_output,
        functional_dim=7 + na + latent_dim,
        out_dim=6 + na + ns + latent_dim,
        global_dim=2,
        train_steps={"multiples": [1, 2, 5], "split_prob": 0.5},
        train_start={"mid_prob": 0.5},
        checkpoint_steps=False,
    )
    kwargs.update(overrides)
    return flow_map.GeoTransolverFlowMap(**kwargs)


def calls_of(plan):
    return sum(1 if f is None else 2 for f in plan[2])


# ----------------------------------------------------------------------------
# Construction, condition, one step
# ----------------------------------------------------------------------------


def test_channel_counts_and_scales_are_checked():
    with pytest.raises(ValueError, match="functional_dim"):
        make_model(functional_dim=11)
    with pytest.raises(ValueError, match="out_dim"):
        make_model(out_dim=3)
    with pytest.raises(KeyError, match="time_ms"):
        make_model(scales={k: v for k, v in SCALES.items() if k != "time_ms"})
    with pytest.raises(ValueError, match="end_margin"):
        make_model(train_start={"mid_prob": 0.5, "end_margin": 12})
    # scales of a field that is switched off are not required
    scales = {k: v for k, v in SCALES.items() if "plastic" not in k and k != "stress"}
    model = make_model(plastic_state=False, stress_output=False, scales=scales)
    assert model.output_channels == ("x", "y", "z")


def test_condition_recovers_the_initial_velocity_in_physical_units():
    model, stats = make_model(), make_stats()
    cond = model.condition(make_sample(velocity=-7.0), stats)
    assert torch.allclose(cond.v0, torch.tensor([[-7.0, 0.0, 0.0]]), atol=1e-5)
    assert cond.global_embedding.shape == (1, 1, 2)
    assert torch.allclose(
        cond.x_ref, cond.coords * stats["node"]["pos_std"] + stats["node"]["pos_mean"]
    )
    sample = make_sample()
    del sample.global_features["velocity_x"]
    with pytest.raises(KeyError, match="velocity_x"):
        model.condition(sample, stats)


def test_step_follows_the_update_rule():
    model, stats = make_model(), make_stats()
    with torch.no_grad():  # constant backbone output c in every channel
        model.stub.weight.zero_()
        model.stub.bias.fill_(0.4)
    c, sp = math.tanh(0.4), math.log1p(math.exp(math.tanh(0.4)))
    cond = model.condition(make_sample(), stats)
    state = model.initial_state(make_sample(), cond)
    h = 6.0
    new, stress = model.step(state, h, cond)
    assert torch.allclose(new.x, state.x + h * 5.0 * c, atol=1e-4)
    assert torch.allclose(new.v, state.v + h * 1.0 * c, atol=1e-5)
    assert torch.allclose(new.alpha, state.alpha + h * 0.002 * sp, atol=1e-6)
    assert torch.allclose(new.z, state.z + h * c / 100.0, atol=1e-6)
    assert torch.allclose(stress, torch.full_like(stress, 0.5 * sp))
    same, _ = model.step(state, 0.0, cond)
    assert all(torch.equal(a, b) for a, b in zip(same, state))
    with pytest.raises(ValueError, match=">= 0"):
        model.step(state, -1.0, cond)


def test_plastic_strain_cannot_decrease():
    model, stats, sample = make_model(), make_stats(), make_sample()
    model.eval()
    with torch.no_grad():
        frames = model(sample, stats)
    plastic = torch.cat([torch.zeros(frames.shape[0], 1), frames[:, :, 3]], dim=1)
    assert bool((plastic.diff(dim=1) >= 0).all())
    assert bool((frames[:, :, 4] >= 0).all())


def test_batched_step_equals_single_steps():
    model, stats, sample = make_model(), make_stats(), make_sample()
    cond = model.condition(sample, stats)
    state = model.initial_state(sample, cond)
    h = torch.tensor([2.0, 0.0, 7.5])
    rows = flow_map.FlowMapState(*(part.expand(3, *part.shape) for part in state))
    batched, stress = model.step(rows, h, cond)
    for i in range(3):
        single, single_stress = model.step(state, float(h[i]), cond)
        for a, b in zip(batched, single):
            assert torch.allclose(a[i], b, atol=1e-5)
        if h[i] > 0:
            assert torch.allclose(stress[i], single_stress, atol=1e-6)
    assert torch.equal(batched.x[1], state.x)  # h = 0 leaves the row unchanged


# ----------------------------------------------------------------------------
# Inference: every frame, trunk steps, restart
# ----------------------------------------------------------------------------


def test_evaluation_returns_every_frame_from_one_frame_steps():
    model, stats, sample = make_model(), make_stats(), make_sample()
    model.eval()
    with torch.no_grad():
        frames = model(sample, stats)
        chain, saved = model.rollout(sample, stats, [1] * 12)
    assert frames.shape == sample.node_target.shape
    assert saved == list(range(1, 13))
    assert torch.allclose(frames, chain, atol=1e-6)
    with pytest.raises(ValueError, match="one case"):
        model([sample, sample], stats)


def test_trunk_inference_reads_the_frames_between_trunk_states():
    model, stats, sample = make_model(), make_stats(), make_sample()
    model.eval()
    with torch.no_grad():
        frames = model.predict(sample, stats, trunk_frames=5)
        trunk, _ = model.rollout(sample, stats, [5, 5, 2])
        from_start, _ = model.rollout(sample, stats, [3])
        from_second, _ = model.rollout(sample, stats, [5, 5, 1])
    assert frames.shape == sample.node_target.shape
    assert torch.allclose(frames[:, [4, 9, 11]], trunk, atol=1e-5)
    assert torch.allclose(frames[:, 2], from_start[:, 0], atol=1e-5)
    assert torch.allclose(frames[:, 10], from_second[:, 2], atol=1e-5)
    model.inference_trunk_frames = 5
    with torch.no_grad():
        assert torch.equal(model(sample, stats), frames)


def test_restart_needs_only_the_physical_state():
    model, stats, sample = make_model(), make_stats(), make_sample()
    model.eval()
    cond = model.condition(sample, stats)
    k0 = 4
    x, alpha = model.label_frame(sample, cond, k0)
    x_before, _ = model.label_frame(sample, cond, k0 - 1)
    v = (x - x_before) / DT
    given = model.make_state(cond, x, v, alpha)
    from_labels = model.initial_state(sample, cond, k0)
    assert all(torch.equal(a, b) for a, b in zip(given, from_labels))
    with torch.no_grad():
        continued = model.predict(sample, stats, start_frame=k0, state=given)
        restarted = model.predict(sample, stats, start_frame=k0)
    assert continued.shape == (6, 12 - k0, 5)
    assert torch.equal(continued, restarted)
    # the latent vector is a function of the physical state and the case only
    assert torch.equal(given.z, model.encode(cond, x, v, alpha))


def test_fields_and_latent_can_be_switched_off():
    stats = make_stats()
    scales = {k: v for k, v in SCALES.items() if "plastic" not in k and k != "stress"}
    model = make_model(
        latent_dim=0, plastic_state=False, stress_output=False, scales=scales
    )
    assert model.latent_encoder is None and model.loss_units() == [1.0] * 3
    sample = make_sample(fields=0)
    model.eval()
    with torch.no_grad():
        assert model(sample, stats).shape == (6, 12, 3)
    model.train()
    out = model(sample, stats)
    assert out.prediction.shape[-1] == 6 and out.velocity_labels.shape[-1] == 3
    with pytest.raises(ValueError, match="channels"):
        model(make_sample(fields=2), stats)


# ----------------------------------------------------------------------------
# Training rollouts
# ----------------------------------------------------------------------------


def test_training_output_is_supervised_at_the_segment_ends():
    model, stats, sample = make_model(), make_stats(), make_sample()
    plan = (2, [2, 5, 1], [None, 0.3, None])
    out = model.rollout_cases([sample], stats, plans=[plan])
    assert out.target_index.tolist() == [3, 8, 9]  # frames 4, 9, 10
    assert torch.equal(out.weight, torch.ones(3))
    chain, frames = model.rollout(sample, stats, plan[1], plan[2], start_frame=plan[0])
    assert frames == [4, 9, 10]
    assert torch.allclose(out.prediction[..., :5], chain, atol=1e-5)
    cond = model.condition(sample, stats)
    x = [model.label_frame(sample, cond, k)[0] for k in (3, 4)]
    assert torch.allclose(out.velocity_labels[:, 0], (x[1] - x[0]) / DT, atol=1e-5)
    with pytest.raises(ValueError, match="end by frame"):
        model.rollout_cases([sample], stats, plans=[(10, [5], [None])])


def test_cases_side_by_side_equal_single_rollouts():
    model, stats = make_model(), make_stats()
    samples = [make_sample(seed=1, velocity=-3.0), make_sample(seed=2, velocity=-7.0)]
    plans = [(0, [5, 5, 2], [None, 0.6, None]), (3, [2, 1], [None, None])]
    both = model.rollout_cases(samples, stats, plans=plans)
    singles = [
        model.rollout_cases([s], stats, plans=[p]) for s, p in zip(samples, plans)
    ]
    # supervised frames: 3 of the first case, 2 of the second (targets concatenated)
    assert sorted(both.target_index.tolist()) == [4, 9, 11, 12 + 4, 12 + 5]
    first = [i for i, k in enumerate(both.target_index.tolist()) if k < 12]
    second = [i for i, k in enumerate(both.target_index.tolist()) if k >= 12]
    assert torch.allclose(both.prediction[:, first], singles[0].prediction, atol=1e-5)
    assert torch.allclose(both.prediction[:, second], singles[1].prediction, atol=1e-5)
    assert torch.allclose(both.weight[first], torch.full((3,), 5 / (2 * 3)))
    assert torch.allclose(both.weight[second], torch.full((2,), 5 / (2 * 2)))


def test_gradient_is_the_same_with_and_without_recomputation():
    stats, sample = make_stats(), make_sample()
    plan = (0, [2, 5, 2, 1], [0.4, None, None, 0.7])
    gradients = []
    for checkpoint_steps in (False, True, 2):
        torch.manual_seed(0)  # the same encoder weights in the three models
        model = make_model(checkpoint_steps=checkpoint_steps)
        model.train()
        out = model.rollout_cases([sample], stats, plans=[plan])
        out.prediction.square().mean().backward()
        gradients.append(torch.cat([p.grad.reshape(-1) for p in model.parameters()]))
    assert float(gradients[0].abs().max()) > 0
    assert torch.allclose(gradients[0], gradients[1], atol=1e-6)
    assert torch.allclose(gradients[0], gradients[2], atol=1e-6)


# ----------------------------------------------------------------------------
# Training plans
# ----------------------------------------------------------------------------


def test_plans_cover_the_case_with_allowed_segments():
    model = make_model()
    torch.manual_seed(0)
    starts = set()
    for _ in range(300):
        k0, steps, splits = model.draw_plan()
        starts.add(k0)
        assert 0 <= k0 <= 12 - 5 and set(steps) <= {1, 2, 5}
        assert k0 + sum(steps) == 12 and len(splits) == len(steps)
        assert all(f is None or 0.0 < f < 1.0 for f in splits)
    assert starts == set(range(0, 8))  # the initial frame and every allowed later one
    at_start = make_model(train_start={"mid_prob": 0.0})
    assert all(at_start.draw_plan()[0] == 0 for _ in range(50))


def test_call_count_distribution_matches_the_sampler():
    model = make_model()
    pmf = model.call_count_pmf(12)
    assert abs(sum(pmf) - 1.0) < 1e-9
    torch.manual_seed(1)
    draws = 4000
    counts = torch.zeros(len(pmf))
    for _ in range(draws):
        counts[calls_of(model.draw_plan())] += 1
    assert float((counts / draws - torch.tensor(pmf)).abs().max()) < 0.03


def test_a_plan_can_be_drawn_for_a_given_number_of_calls():
    model = make_model()
    pmf = model.call_count_pmf(12)
    torch.manual_seed(2)
    for n, p in enumerate(pmf):
        if p == 0.0:
            with pytest.raises(ValueError, match="no training plan"):
                model.draw_plan_with_calls(n)
            continue
        for _ in range(5):
            k0, steps, splits = model.draw_plan(calls=n)
            assert calls_of((k0, steps, splits)) == n and k0 + sum(steps) == 12


def test_equal_calls_is_shared_between_gpus_and_between_cases():
    stats = make_stats()
    gpus = [make_model(equal_calls=True, equal_calls_seed=7) for _ in range(2)]
    torch.manual_seed(3)  # the GPUs' own generators differ; the shared one does not
    counts = [[gpu.shared_call_count() for _ in range(30)] for gpu in gpus]
    assert counts[0] == counts[1] and len(set(counts[0])) > 3
    model = make_model(equal_calls=True)
    samples = [make_sample(seed=s) for s in range(3)]
    n = model.shared_call_count(12)
    plans = [model.draw_plan(12, n) for _ in samples]
    assert {calls_of(plan) for plan in plans} == {n}
    model.train()
    out = model(
        samples, stats
    )  # no padding: every call supervises or advances every case
    assert out.prediction.shape[1] == out.target_index.numel() == out.weight.numel()
    short = make_sample(T=9)
    with pytest.raises(ValueError, match="same length"):
        model([samples[0], short], stats)


# ----------------------------------------------------------------------------
# Loss of the trainer
# ----------------------------------------------------------------------------


def test_flow_map_loss_measures_every_channel_in_its_unit():
    trainer = pytest.importorskip("trainers.flow_map_trainer")
    model, stats = make_model(), make_stats()
    samples = [make_sample(seed=1), make_sample(seed=2)]
    plans = [(0, [5, 5, 2], [None, None, None]), (3, [2, 1], [None, None])]
    out = model.rollout_cases(samples, stats, plans=plans)
    position_loss = PositionLoss(
        kind="mse", space="physical", scale_mm=10.0, pos_std=stats["node"]["pos_std"]
    )
    loss = trainer.flow_map_loss(out, samples, position_loss, model.loss_units())
    # by hand: per case, the mean over its frames, nodes and channels; then over cases
    units = torch.cat(
        [10.0 / stats["node"]["pos_std"], torch.tensor([0.05, 0.1, 1.0, 1.0, 1.0])]
    )
    expected = []
    for sample, plan in zip(samples, plans):
        single = model.rollout_cases([sample], stats, plans=[plan])
        target = torch.cat(
            [sample.node_target[:, single.target_index], single.velocity_labels], dim=-1
        )
        expected.append(((single.prediction - target) / units).square().mean())
    assert torch.allclose(loss, torch.stack(expected).mean(), rtol=1e-5)
    loss.backward()
    assert any(
        p.grad is not None and bool(p.grad.abs().sum() > 0) for p in model.parameters()
    )
    with pytest.raises(ValueError, match="error units"):
        trainer.flow_map_loss(out, samples, position_loss, [1.0])


def test_case_group_moves_like_a_sample():
    trainer = pytest.importorskip("trainers.flow_map_trainer")
    batch = [make_sample(seed=1), make_sample(seed=2)]
    (group,) = trainer.collate_cases(batch)
    assert isinstance(group, list) and len(group) == 2
    assert group.to(torch.device("cpu")) is group
