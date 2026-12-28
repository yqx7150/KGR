"""Scan-specific fitting. No target other than the measured data and SAKE initialization."""

import math

import numpy as np
import torch

from .atoms import GaussianField, grid_axes

NAMES = ("dc", "low", "mid", "high")
CHUNK = 4096


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


class BandFit:
    """One Adam optimizer and a fixed set of targets and measurement indices."""

    def __init__(self, model, a, y, m, region, params, weight, factored, coords):
        self.model = model
        self.indices = region.nonzero().flatten()
        self.factored = factored
        self.axes = grid_axes(m.shape, m.device)
        self.weight = weight
        measured = region & m.flatten()
        energy = a.flatten(1)[:, measured].abs().square()
        rms = float(energy.mean().sqrt().clamp(min=1e-6)) if energy.numel() else 1.0
        self.scale = rms**2 + 1e-30
        self.n = len(a) * self.indices.numel()
        self.obs = int((region & m.flatten()).sum()) * len(a)
        self.targets = []
        chunks = [self.indices] if factored else self.indices.split(CHUNK)
        for idx in chunks:
            take = m.flatten()[idx].nonzero().flatten()
            self.targets.append(
                (
                    coords[idx],
                    a.flatten(1)[:, idx].contiguous(),
                    take,
                    y.flatten(1)[:, idx][:, take],
                )
            )
        self.steps = params.steps
        lr = params.learning_rate
        self.adam = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        self.scheduler = None
        if params.cosine:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.adam, T_max=self.steps, eta_min=0.01 * lr
            )
        self.graph = None

    def predict(self, xy):
        if self.factored:
            return self.model.grid(self.axes).index_select(1, self.indices)
        return self.model(xy)

    def objective(self, back=True):
        """Fit the initial estimate, with an optional extra loss on the acquired points."""
        self.adam.zero_grad(set_to_none=True)
        values = []
        with torch.set_grad_enabled(back):
            for xy, target, idx, measured in self.targets:
                p = self.predict(xy)
                e = p - target
                value = (e.real.square() + e.imag.square()).sum() / self.n / self.scale
                if self.weight and idx.numel():
                    e = p[:, idx] - measured
                    value = (
                        value
                        + self.weight
                        * ((e.real.square() + e.imag.square()).sum() / self.obs)
                        / self.scale
                    )
                values.append(value.detach())
                if back:
                    value.backward()
            reg = 1.0e-5 * self.model.amplitude_regularization()
            if back:
                reg.backward()
            values.append(reg.detach())
        return torch.stack(values)

    def capture(self):
        """Only loss and backward use a graph. Keep optimizer and selection outside."""
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.objective()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            self.buffer = self.objective()
        self.graph = graph
        self.pointers = [(p.data_ptr(), p.grad) for p in self.model.parameters()]

    def score(self, back):
        if self.graph is not None and back:
            self.graph.replay()
            return self.buffer
        return self.objective(back)

    def advance(self):
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.adam.step()
        self.model.constrain_centers()
        if self.graph is not None and any(
            p.data_ptr() != ptr or p.grad is not g
            for p, (ptr, g) in zip(self.model.parameters(), self.pointers)
        ):
            raise RuntimeError("A captured parameter or gradient changed storage")
        if self.scheduler is not None:
            self.scheduler.step()

    @torch.no_grad()
    def render(self, state):
        self.model.load_state_dict(state)
        return torch.cat([self.predict(xy) for xy, *_ in self.targets], dim=1)


def fit(initial, measured, mask, config, graphs=False):
    """Fit each band to the same initial estimate and return the raw complex prediction."""
    device = initial.device
    rng = np.random.RandomState(config.seed)
    generator = torch.Generator(device=device).manual_seed(config.seed)
    coords = torch.cartesian_prod(*grid_axes(mask.shape, device))
    radius = coords.square().sum(1).sqrt()
    edges = (0, *config.radii, math.inf)
    bands = {}
    for i, (name, params) in enumerate(zip(NAMES, config.bands)):
        inner, outer = edges[i : i + 2]
        region = (radius >= inner) & (radius < outer)
        model = GaussianField(
            mask.shape, len(initial), inner, outer, params, rng, generator, device
        )
        bands[name] = BandFit(
            model,
            initial,
            measured,
            mask,
            region,
            params,
            config.measured_weight,
            name == "high",
            coords,
        )
    if graphs:
        for band in bands.values():
            band.capture()

    # Score before each update and once more at the end. Only updated states
    # are eligible. A tie retains the earliest selected parameters.
    best, chosen, steps = {}, {}, {}
    for step in range(max(b.steps for b in bands.values()) + 1):
        pieces = {n: b.score(step < b.steps) for n, b in bands.items() if step <= b.steps}
        values = torch.cat(list(pieces.values())).cpu().tolist()
        losses = {}
        offset = 0
        for name, buf in pieces.items():
            losses[name] = sum(values[offset : offset + buf.numel()], 0.0)
            offset += buf.numel()
            if not math.isfinite(losses[name]):
                raise FloatingPointError(f"Non-finite {name} loss at step {step}")
        if config.joint_selection:
            total = np.float32(0.0)
            for value in losses.values():
                total += np.float32(value)
            losses = {"all": float(total)}
        for key, value in losses.items():
            if step and value < best.get(key, math.inf):
                best[key] = value
                steps[key] = step
                for name in bands if config.joint_selection else [key]:
                    chosen[name] = snapshot(bands[name].model)
        for band in bands.values():
            if step < band.steps:
                band.advance()

    raw = torch.empty_like(initial, memory_format=torch.contiguous_format)
    for name, band in bands.items():
        raw.flatten(1)[:, band.indices] = band.render(chosen[name])
    return raw, steps
