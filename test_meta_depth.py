"""CPU smoke test: tiny random DPT models and a synthetic depth_v4 folder.

This checks the implementation. It does not load sculpture images, pretrained
weights, or produce a reportable AbsRel.
"""
import os, sys, tempfile
import numpy as np, torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import meta_depth as md
from transformers import DPTConfig, DPTForDepthEstimation, DPTImageProcessor

torch.manual_seed(0)
rng = np.random.default_rng(0)


def make_dataset(root):
    names = (
        [f"IMG_20261023_18{i:04d}" for i in range(9)]
        + [f"IMG_20261026_15{i:04d}" for i in range(9)]
        + [f"IMG_20261026_18{i:04d}" for i in range(9)]
        + [f"IMG_20261027_15{i:04d}" for i in range(12)]
        + [f"VID_20261023_182643338_f{i:05d}" for i in range(5)]
    )
    for n_i, name in enumerate(names):
        split = "validation" if n_i % 7 == 0 else "train"
        for sub in ("images", "sparse_depth"):
            os.makedirs(f"{root}/{split}/{sub}", exist_ok=True)
        h, w = (96, 128) if n_i % 2 == 0 else (128, 96)
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.stack([(xx * 2) % 255, (yy * 2) % 255, ((xx + yy)) % 255], -1).astype(np.uint8)
        img = np.clip(img + rng.integers(0, 20, img.shape), 0, 255).astype(np.uint8)
        Image.fromarray(img).save(f"{root}/{split}/images/{name}.png")
        depth = np.zeros((h, w), np.float32)
        ys, xs = rng.integers(0, h, 300), rng.integers(0, w, 300)
        depth[ys, xs] = 10 + 40 * (xs / w) + 15 * (ys / h)
        np.save(f"{root}/{split}/sparse_depth/{name}.npy", depth)
    return names


def tiny_model(projection: bool):
    cfg = DPTConfig(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64, image_size=64,
        patch_size=16, backbone_out_indices=[0, 1, 2, 3], neck_hidden_sizes=[8, 16, 32, 32],
        fusion_hidden_size=256 if projection else 16, add_projection=projection, readout_type="project",
    )
    return DPTForDepthEstimation(cfg)


def processor():
    return DPTImageProcessor(size={"height": 64, "width": 64}, keep_aspect_ratio=False, ensure_multiple_of=16)


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        sys.exit(1)


with tempfile.TemporaryDirectory() as tmp:
    names = make_dataset(tmp)
    records = md.load_depth_v4(tmp)
    check(len(records) == len(names), f"loaded {len(records)} records")
    check({r["session"] for r in records} == set(md.SESSIONS), "all five sessions detected")
    check(len(md.indices_of(records, "tripod")) == 12, "tripod session has 12 views")
    loss_fn = md.MaskedSparseInverseDepthLoss()

    for projection in (False, True):
        tag = "projection head" if projection else "plain head"
        model = tiny_model(projection)
        full = md.DepthAdapter(device="cpu", mode="full", model=model, processor=processor())
        cache = md.DepthAdapter(device="cpu", mode="head_cache", cache_dtype=torch.float32, model=model, processor=processor())
        trip = md.indices_of(records, "tripod")
        imgs = [records[i]["image"] for i in trip]
        items_full, items_cache = full.prepare(imgs), cache.prepare(imgs)
        diffs = [(full.predict(a) - cache.predict(b)).abs().max().item() for a, b in zip(items_full, items_cache)]
        check(max(diffs) < 1e-4, f"[{tag}] cached-head prediction == full forward (max diff {max(diffs):.2e})")
        check(all(p.requires_grad for p in cache.head_params) and cache.head_parameter_count() > 0,
              f"[{tag}] head trainable ({cache.head_parameter_count()} params)")
        trunk_frozen = all(not p.requires_grad for n, p in model.named_parameters() if "head" not in n.split("."))
        check(trunk_frozen, f"[{tag}] trunk frozen")
        pruned = items_cache[0]["args"][0]
        check(sum(t is not None for t in pruned) == 1, f"[{tag}] cache keeps only the level the head reads")

        guard = md.DepthAdapter(device="cpu", mode="full", model=model,
                                processor=DPTImageProcessor(size={"height": 64, "width": 64}, keep_aspect_ratio=True, ensure_multiple_of=16))
        guard.prepare(imgs[:2])
        check(len(guard.notes) == 1, f"[{tag}] non-square processor is switched to square automatically")
        pre = md.run_arm_a(cache, loss_fn, records, items_cache_all := cache.prepare([r["image"] for r in records]), "tripod")
        check(np.isfinite(pre["abs_rel"]) and pre["n_images"] == 12, f"[{tag}] arm A abs_rel={pre['abs_rel']:.3f}")

        support, query = md.split_task(trip, 3, seed=0)
        check(not set(support) & set(query) and len(support) + len(query) == 12, f"[{tag}] support/query disjoint")
        curve = md.adapt_and_eval(cache, loss_fn, records, items_cache_all, support, query, lr=1e-3, eval_steps=[0, 1, 5, 25])
        check(curve[25]["support_loss"] < curve[1]["support_loss"], f"[{tag}] support loss falls {curve[1]['support_loss']:.4f} -> {curve[25]['support_loss']:.4f}")
        check(all(p.grad is None or torch.isfinite(p.grad).all() for p in cache.head_params), f"[{tag}] finite grads")
        check(all(p.grad is None for n, p in model.named_parameters() if "head" not in n.split(".")), f"[{tag}] no grads in trunk")
        cache.reset_head()
        again = md.evaluate(cache, loss_fn, records, items_cache_all, query)
        check(abs(again["abs_rel"] - curve[0]["abs_rel"]) < 1e-9, f"[{tag}] reset_head restores pretrained weights")

        sweep = md.lr_sweep(cache, loss_fn, records, items_cache_all, "s1026b", lrs=[1e-4, 1e-3], k=2, steps=10, seeds=(0, 1), select_step=5)
        check(sweep["best_lr"] in (1e-4, 1e-3), f"[{tag}] lr sweep ran, best lr {sweep['best_lr']}")
        rows = md.run_arm_b(cache, loss_fn, records, items_cache_all, "tripod", sweep["best_lr"], ks=(1, 3), eval_steps=(0, 1, 5), seeds=(0, 1))
        summ = md.summarize(rows)
        check(len(rows) == 2 * 2 * 3 and len(summ) == 2 * 3, f"[{tag}] arm B rows={len(rows)}, summary={len(summ)}")
        check(len(md.steps_to_target(rows, 10.0)) == 2, f"[{tag}] steps_to_target ran")
        meta = md.meta_train_reptile(cache, loss_fn, records, items_cache_all, ("s1023", "s1026a", "video"), iters=6, inner_steps=2,
                                     inner_lr=1e-3, ks=(1, 2), eval_every=3, dev_k=2, dev_steps=3, dev_seeds=(0,), log=lambda *_: None)
        check(len(meta["state"]) == len(cache.head_params) and len(meta["history"]) == 3, f"[{tag}] reptile ran, best dev {meta['best_dev_abs_rel']:.3f}")
        check(any(not torch.equal(a, b) for a, b in zip(meta["state"], cache.pretrained_state)) or meta["best_iter"] == 0, f"[{tag}] meta weights moved (or kept init)")
        check(all(torch.equal(p, q) for p, q in zip(cache.get_head_state(), cache.pretrained_state)), f"[{tag}] head reset after meta-training")
        rowsC = md.run_arm_b(cache, loss_fn, records, items_cache_all, "tripod", 1e-3, ks=(1, 3), eval_steps=(0, 1, 5), seeds=(0,), start_state=meta["state"], arm="C")
        check(all(r["arm"] == "C" for r in rowsC), f"[{tag}] arm C rows={len(rowsC)}")
        md.save_json({"summary": summ}, f"{tmp}/out/r.json")
print("ALL TESTS PASSED")
