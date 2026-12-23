"""Few-shot adaptation for sparse-SfM-supervised monocular depth.

Implemented arms
    A  pretrained head, no adaptation, every image of one session
    B  pretrained head, Adam for a chosen number of steps on k support images
    C  Reptile initialisation, then the same adaptation as B

k is the support size. The step count is a separate argument.
Arm A and arm B do not score the same images: B's step 0 is the pretrained
score on that split's query images.

The loss matches the Part 2 trainer (affine-aligned smooth-L1 on sparse inverse
camera-Z; AbsRel/RMSE inside [0.5, 200]). This file does not import src.depth.
No sculpture-session AbsRel or RMSE is produced by importing this module.
The Kaggle notebook runs A and B only. Arm C is meta_train_reptile.
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torch import nn

# --------------------------------------------------------------------------- data

SESSIONS = ("s1023", "s1026a", "s1026b", "tripod", "video")


def session_of(name: str) -> str:
    """Capture session from a view name (matches the v4 manifest sequences)."""
    if name.startswith("VID_"):
        return "video"
    if name.startswith("IMG_20261023_"):
        return "s1023"
    if name.startswith("IMG_20261026_15"):
        return "s1026a"
    if name.startswith("IMG_20261026_18"):
        return "s1026b"
    if name.startswith("IMG_20261027_"):
        return "tripod"
    return "other"


def load_depth_v4(root: str) -> list[dict]:
    """Load every image/sparse-depth pair under root/{train,validation}."""
    records: list[dict] = []
    for split in ("train", "validation"):
        for path in sorted(glob.glob(os.path.join(root, split, "images", "*.png"))):
            stem = os.path.splitext(os.path.basename(path))[0]
            depth_path = os.path.join(root, split, "sparse_depth", stem + ".npy")
            image = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
            depth = np.load(depth_path, allow_pickle=False).astype(np.float32)
            if depth.shape != image.shape[:2]:
                raise ValueError(f"{stem}: depth {depth.shape} != image {image.shape[:2]}")
            records.append(
                {
                    "name": stem,
                    "split": split,
                    "session": session_of(stem),
                    "image": image,
                    "depth": depth,
                }
            )
    if not records:
        raise FileNotFoundError(f"No image/depth pairs found under {root}")
    return records


def indices_of(records: list[dict], session: str) -> list[int]:
    return [i for i, r in enumerate(records) if r["session"] == session]


# --------------------------------------------------------------------------- loss / metrics
# Vendored from the project's depth trainer so the evaluation protocol is identical.


class EmptySparseDepthError(ValueError):
    pass


@dataclass(frozen=True)
class InverseDepthAlignment:
    prediction: torch.Tensor
    aligned_prediction: torch.Tensor
    target_inverse_depth: torch.Tensor
    mask: torch.Tensor
    scale: torch.Tensor
    shift: torch.Tensor


class MaskedSparseInverseDepthLoss(nn.Module):
    """Affine-invariant robust loss against sparse inverse camera-Z."""

    def __init__(self, beta: float = 0.05, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.beta = beta
        self.epsilon = epsilon

    @staticmethod
    def _as_four_dimensions(tensor: torch.Tensor, name: str) -> torch.Tensor:
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(1)
        if tensor.ndim != 4 or tensor.shape[1] != 1:
            raise ValueError(f"{name} must have shape (B, 1, H, W) or (B, H, W).")
        return tensor

    def align(self, predicted_inverse_depth, sparse_depth, valid_mask) -> InverseDepthAlignment:
        prediction = self._as_four_dimensions(predicted_inverse_depth, "predicted_inverse_depth")
        target_depth = self._as_four_dimensions(sparse_depth, "sparse_depth")
        mask = self._as_four_dimensions(valid_mask, "valid_mask").to(dtype=torch.bool)
        if prediction.shape[-2:] != target_depth.shape[-2:]:
            prediction = functional.interpolate(
                prediction, size=target_depth.shape[-2:], mode="bilinear", align_corners=False
            )
        mask = mask & torch.isfinite(target_depth) & (target_depth > 0) & torch.isfinite(prediction)
        if not torch.any(mask):
            raise EmptySparseDepthError("Batch contains no valid sparse depth pixels.")
        target_inverse_depth = torch.where(
            mask, target_depth.clamp_min(self.epsilon).reciprocal(), torch.zeros_like(target_depth)
        )
        scales, shifts = [], []
        for b in range(prediction.shape[0]):
            sample_mask = mask[b]
            if not torch.any(sample_mask):
                raise EmptySparseDepthError(f"Batch sample {b} contains no valid sparse depth pixels.")
            pv = prediction[b][sample_mask]
            tv = target_inverse_depth[b][sample_mask]
            pm, tm = pv.mean(), tv.mean()
            pc, tc = pv - pm, tv - tm
            scale = (pc * tc).sum() / pc.square().sum().clamp_min(self.epsilon)
            shift = tm - scale * pm
            scales.append(scale)
            shifts.append(shift)
        scale_t, shift_t = torch.stack(scales), torch.stack(shifts)
        aligned = prediction * scale_t[:, None, None, None] + shift_t[:, None, None, None]
        return InverseDepthAlignment(prediction, aligned, target_inverse_depth, mask, scale_t, shift_t)

    def forward(self, predicted_inverse_depth, sparse_depth, valid_mask) -> torch.Tensor:
        a = self.align(predicted_inverse_depth, sparse_depth, valid_mask)
        return functional.smooth_l1_loss(
            a.aligned_prediction[a.mask], a.target_inverse_depth[a.mask], beta=self.beta, reduction="mean"
        )


def bounded_depth_metrics(aligned_inverse, target_depth, min_depth=0.5, max_depth=200.0):
    """AbsRel and RMSE of aligned predictions, inside the evaluation depth range."""
    keep = (
        torch.isfinite(aligned_inverse)
        & torch.isfinite(target_depth)
        & (target_depth >= min_depth)
        & (target_depth <= max_depth)
    )
    if not torch.any(keep):
        raise ValueError("No targets fall inside the evaluation depth range.")
    inverse = aligned_inverse[keep].clamp(min=1.0 / max_depth, max=1.0 / min_depth)
    predicted = inverse.reciprocal()
    target = target_depth[keep]
    residual = predicted - target
    abs_rel = float((residual.abs() / target).mean().item())
    rmse = float(residual.square().mean().sqrt().item())
    return abs_rel, rmse


# --------------------------------------------------------------------------- model wrapper


def _pack(obj, dtype):
    if isinstance(obj, torch.Tensor):
        obj = obj.detach()
        return obj.to(dtype) if obj.is_floating_point() else obj
    if isinstance(obj, (list, tuple)):
        return type(obj)(_pack(o, dtype) for o in obj)
    if isinstance(obj, dict):
        return {k: _pack(v, dtype) for k, v in obj.items()}
    return obj


def _unpack(obj):
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.is_floating_point() else obj
    if isinstance(obj, (list, tuple)):
        return type(obj)(_unpack(o) for o in obj)
    if isinstance(obj, dict):
        return {k: _unpack(v) for k, v in obj.items()}
    return obj


class DepthAdapter:
    """A DPT model whose depth head is trainable and whose trunk is frozen.

    mode="head_cache": the frozen trunk runs once per image and the inputs of `model.head`
        are cached, so every adaptation step only touches the head (fast).
    mode="full": every call runs the whole network (slow fallback, same results).
    """

    def __init__(self, model_name=None, device="cpu", mode="head_cache", cache_dtype=torch.float16,
                 model=None, processor=None):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = torch.device(device)
        self.mode = mode
        self.cache_dtype = cache_dtype
        self.notes: list[str] = []
        self.processor = processor or AutoImageProcessor.from_pretrained(model_name)
        self.model = model or AutoModelForDepthEstimation.from_pretrained(model_name)
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.head_params: list[nn.Parameter] = []
        for name, p in self.model.named_parameters():
            if "head" in name.split("."):
                p.requires_grad = True
                self.head_params.append(p)
        if not self.head_params:
            raise RuntimeError("Model exposes no parameters named 'head'.")
        self.pretrained_state = self.get_head_state()

    # -- head weights ------------------------------------------------------------
    def get_head_state(self) -> list[torch.Tensor]:
        return [p.detach().clone() for p in self.head_params]

    @torch.no_grad()
    def set_head_state(self, state: list[torch.Tensor]) -> None:
        for p, s in zip(self.head_params, state):
            p.copy_(s)

    def reset_head(self) -> None:
        self.set_head_state(self.pretrained_state)

    def head_parameter_count(self) -> int:
        return sum(p.numel() for p in self.head_params)

    # -- features -----------------------------------------------------------------
    @torch.no_grad()
    def prepare(self, images: list[np.ndarray]) -> list[dict]:
        """Run the frozen trunk once per image and keep whatever the head needs."""
        prepared = []
        for image in images:
            pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"]
            cfg = self.model.config
            needs_square = not (getattr(cfg, "backbone_config", None) is not None and not getattr(cfg, "is_hybrid", False))
            if needs_square and pixel_values.shape[-1] != pixel_values.shape[-2] and getattr(self.processor, "keep_aspect_ratio", False):
                # ViT/hybrid DPT reshapes tokens to a square grid; force square resizing.
                self.processor.keep_aspect_ratio = False
                self.notes.append("processor.keep_aspect_ratio forced to False (square inputs required)")
                pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"]
            pixel_values = pixel_values.to(self.device)
            if self.mode == "full":
                prepared.append({"pixel_values": pixel_values})
                continue
            captured: dict = {}

            def hook(_module, args, kwargs):
                captured["args"], captured["kwargs"] = args, kwargs

            handle = self.model.head.register_forward_pre_hook(hook, with_kwargs=True)
            try:
                self.model(pixel_values=pixel_values)
            finally:
                handle.remove()
            if "args" not in captured:
                raise RuntimeError("Could not capture head inputs; use mode='full'.")
            args = captured["args"]
            index = getattr(self.model.config, "head_in_index", None)
            if args and isinstance(args[0], (list, tuple)) and index is not None:
                # The head reads only hidden_states[head_in_index]; drop the other pyramid levels.
                keep = index % len(args[0])
                pruned = [t if j == keep else None for j, t in enumerate(args[0])]
                captured["args"] = (pruned,) + tuple(args[1:])
            prepared.append(
                {"args": _pack(captured["args"], self.cache_dtype), "kwargs": _pack(captured["kwargs"], self.cache_dtype)}
            )
        return prepared

    def predict(self, item: dict) -> torch.Tensor:
        """Relative inverse depth of one prepared image, shape (1, 1, H', W')."""
        if self.mode == "full":
            out = self.model(pixel_values=item["pixel_values"]).predicted_depth
        else:
            out = self.model.head(*_unpack(item["args"]), **_unpack(item["kwargs"]))
        return out.reshape(1, 1, out.shape[-2], out.shape[-1])


# --------------------------------------------------------------------------- adaptation


def _targets(record: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    depth = torch.from_numpy(record["depth"]).to(device)[None, None]
    return depth, depth > 0


def support_loss(adapter, loss_fn, records, items, idx) -> torch.Tensor:
    """Valid-pixel-weighted mean of the per-image affine-aligned loss."""
    total, count = 0.0, 0
    for i in idx:
        depth, mask = _targets(records[i], adapter.device)
        n = int(mask.sum().item())
        total = total + loss_fn(adapter.predict(items[i]), depth, mask) * n
        count += n
    return total / count


@torch.no_grad()
def evaluate(adapter, loss_fn, records, items, idx, min_depth=0.5, max_depth=200.0) -> dict:
    """Pooled and per-image AbsRel/RMSE (affine-aligned, as in the project's trainer)."""
    aligned_all, target_all, per_image = [], [], []
    for i in idx:
        depth, mask = _targets(records[i], adapter.device)
        a = loss_fn.align(adapter.predict(items[i]), depth, mask)
        aligned = a.aligned_prediction[a.mask].double()
        target = a.target_inverse_depth[a.mask].reciprocal().double()
        aligned_all.append(aligned)
        target_all.append(target)
        per_image.append(bounded_depth_metrics(aligned, target, min_depth, max_depth)[0])
    abs_rel, rmse = bounded_depth_metrics(torch.cat(aligned_all), torch.cat(target_all), min_depth, max_depth)
    return {
        "abs_rel": abs_rel,
        "rmse": rmse,
        "abs_rel_per_image_mean": float(np.mean(per_image)),
        "n_images": len(idx),
        "n_points": int(sum(len(t) for t in target_all)),
    }


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def adapt_and_eval(adapter, loss_fn, records, items, support_idx, query_idx, lr, eval_steps,
                   start_state=None, grad_clip=1.0) -> dict:
    """Fine-tune the head on the support images; evaluate on the query images at eval_steps.

    start_state: head weights to start from (None = pretrained). Restores nothing afterwards,
    so call reset_head() or set_head_state() before the next run.
    """
    adapter.set_head_state(adapter.pretrained_state if start_state is None else start_state)
    optimizer = torch.optim.Adam(adapter.head_params, lr=lr)
    eval_steps = sorted(set(eval_steps))
    curve: dict[int, dict] = {}
    train_seconds = 0.0
    if 0 in eval_steps:
        curve[0] = {**evaluate(adapter, loss_fn, records, items, query_idx), "train_seconds": 0.0}
    for step in range(1, max(eval_steps) + 1):
        _sync(adapter.device)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = support_loss(adapter, loss_fn, records, items, support_idx)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(adapter.head_params, grad_clip)
        optimizer.step()
        _sync(adapter.device)
        train_seconds += time.perf_counter() - started
        if step in eval_steps:
            curve[step] = {
                **evaluate(adapter, loss_fn, records, items, query_idx),
                "train_seconds": train_seconds,
                "support_loss": float(loss.detach()),
            }
    return curve


def split_task(indices: list[int], k: int, seed: int) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    shuffled = list(indices)
    rng.shuffle(shuffled)
    if not 0 < k < len(shuffled):
        raise ValueError(f"support size {k} must be between 1 and {len(shuffled) - 1}")
    return shuffled[:k], shuffled[k:]


# --------------------------------------------------------------------------- experiments


def run_arm_a(adapter, loss_fn, records, items, session="tripod") -> dict:
    """Arm A: pretrained head, no adaptation, every image of the session.

    Arm B scores only the query images of one support/query split. Step 0 of
    that split is the pretrained number on the same images as the later steps.
    """
    adapter.reset_head()
    return evaluate(adapter, loss_fn, records, items, indices_of(records, session))


def lr_sweep(adapter, loss_fn, records, items, session, lrs, k=4, steps=25, seeds=(0, 1, 2),
             select_step=10) -> dict:
    """Pick B's learning rate on a development session (not the held-out test session)."""
    idx = indices_of(records, session)
    rows = []
    for lr in lrs:
        finals = []
        for seed in seeds:
            support, query = split_task(idx, k, seed)
            curve = adapt_and_eval(adapter, loss_fn, records, items, support, query, lr,
                                   eval_steps=sorted({0, select_step, steps}))
            finals.append(curve[select_step]["abs_rel"])
        rows.append({"lr": lr, "abs_rel_mean": float(np.mean(finals)), "abs_rel_std": float(np.std(finals))})
    best = min(rows, key=lambda r: r["abs_rel_mean"])
    return {"rows": rows, "best_lr": best["lr"], "select_step": select_step, "session": session, "k": k}


def run_arm_b(adapter, loss_fn, records, items, session, lr, ks=(1, 2, 4, 8, 16),
              eval_steps=(0, 1, 2, 5, 10, 25), seeds=(0, 1, 2), start_state=None, arm="B") -> list[dict]:
    """Few-shot curves. ks are support sizes, not step counts.

    start_state=None is arm B (pretrained head). A Reptile head state with
    arm="C" is arm C. Each seed draws a disjoint support/query split.
    """
    idx = indices_of(records, session)
    rows = []
    for k in ks:
        for seed in seeds:
            support, query = split_task(idx, k, seed)
            curve = adapt_and_eval(adapter, loss_fn, records, items, support, query, lr, eval_steps,
                                   start_state=start_state)
            for step, metrics in curve.items():
                rows.append({"arm": arm, "session": session, "k": k, "seed": seed, "step": step, "lr": lr, **metrics})
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Mean/std over seeds for each (arm, k, step)."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["arm"], r["k"], r["step"]), []).append(r)
    out = []
    for (arm, k, step), g in sorted(groups.items()):
        out.append(
            {
                "arm": arm, "k": k, "step": step, "n_seeds": len(g),
                "abs_rel_mean": float(np.mean([x["abs_rel"] for x in g])),
                "abs_rel_std": float(np.std([x["abs_rel"] for x in g])),
                "rmse_mean": float(np.mean([x["rmse"] for x in g])),
                "rmse_std": float(np.std([x["rmse"] for x in g])),
                "train_seconds_mean": float(np.mean([x["train_seconds"] for x in g])),
            }
        )
    return out


def steps_to_target(rows: list[dict], target_abs_rel: float) -> list[dict]:
    """First evaluated step at which mean AbsRel <= target, per (arm, k)."""
    out = []
    summary = summarize(rows)
    for arm, k in sorted({(s["arm"], s["k"]) for s in summary}):
        hit = [s for s in summary if s["arm"] == arm and s["k"] == k and s["abs_rel_mean"] <= target_abs_rel]
        first = min(hit, key=lambda s: s["step"]) if hit else None
        out.append({"arm": arm, "k": k, "target": target_abs_rel,
                    "steps": None if first is None else first["step"],
                    "train_seconds": None if first is None else first["train_seconds_mean"]})
    return out

# --------------------------------------------------------------------------- arm C: Reptile meta-initialisation


def meta_train_reptile(adapter, loss_fn, records, items, train_sessions, iters=300, inner_steps=5, inner_lr=3e-4,
                       ks=(1, 2, 4, 8), eps0=0.5, dev_session="s1026b", dev_k=4, dev_steps=10, dev_seeds=(0, 1, 2),
                       eval_every=25, seed=0, log=print) -> dict:
    """First-order Reptile on the depth head.

    One task = one capture session + a random support set of k images. The inner loop adapts the head
    for `inner_steps` Adam steps (fresh optimizer per task, as at test time); the meta-weights then move a
    fraction eps towards the adapted weights. The dev session is used only to pick the best checkpoint.
    """
    rng = random.Random(seed)
    theta = adapter.get_head_state()
    pools = {s: indices_of(records, s) for s in train_sessions}
    started = time.perf_counter()
    history, best = [], {"abs_rel": float("inf"), "state": [t.clone() for t in theta], "iter": 0}

    def dev_score(state):
        idx = indices_of(records, dev_session)
        vals = []
        for sd in dev_seeds:
            sup, qry = split_task(idx, dev_k, sd)
            vals.append(adapt_and_eval(adapter, loss_fn, records, items, sup, qry, inner_lr, [dev_steps],
                                       start_state=state)[dev_steps]["abs_rel"])
        return float(np.mean(vals))

    base = dev_score(theta)
    best.update(abs_rel=base, iter=0)
    history.append({"iter": 0, "dev_abs_rel": base, "meta_seconds": 0.0})
    log(f"iter 0 dev AbsRel {base:.4f}")
    for it in range(1, iters + 1):
        session = rng.choice(list(pools))
        pool = pools[session]
        k = min(rng.choice(ks), len(pool))
        support = rng.sample(pool, k)
        adapter.set_head_state(theta)
        optimizer = torch.optim.Adam(adapter.head_params, lr=inner_lr)
        for _ in range(inner_steps):
            optimizer.zero_grad(set_to_none=True)
            support_loss(adapter, loss_fn, records, items, support).backward()
            nn.utils.clip_grad_norm_(adapter.head_params, 1.0)
            optimizer.step()
        eps = eps0 * (1 - (it - 1) / iters)
        with torch.no_grad():
            adapted = adapter.get_head_state()
            theta = [t + eps * (a - t) for t, a in zip(theta, adapted)]
        if it % eval_every == 0 or it == iters:
            score = dev_score(theta)
            history.append({"iter": it, "dev_abs_rel": score, "meta_seconds": time.perf_counter() - started})
            log(f"iter {it} dev AbsRel {score:.4f} (best {min(best['abs_rel'], score):.4f})")
            if score < best["abs_rel"]:
                best = {"abs_rel": score, "state": [t.clone() for t in theta], "iter": it}
    adapter.reset_head()
    return {"state": best["state"], "best_iter": best["iter"], "best_dev_abs_rel": best["abs_rel"],
            "history": history, "meta_seconds": time.perf_counter() - started, "train_sessions": list(train_sessions),
            "config": {"iters": iters, "inner_steps": inner_steps, "inner_lr": inner_lr, "ks": list(ks), "eps0": eps0}}


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2)
