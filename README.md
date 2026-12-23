# Reptile Meta-Learning for Few-Shot Depth Adaptation

My part of a three-person group project for **AI6121 Computer Vision** at Nanyang Technological University (NTU), Singapore, 2026.

The group reconstructed a bronze sculpture on the NTU campus from smartphone photos and video in three parts:

1. A classical Structure-from-Motion (SfM) pipeline written from scratch (teammate).
2. Fine-tuning a pretrained DPT depth model with the sparse SfM depth as labels (teammate).
3. **A meta-learning study (my part):** can a Reptile-trained starting point help the depth model adapt faster to a new capture session from only a few images?

This repository holds my code and results for part 3.

## The question

Each capture session (a different day, a tripod set, a video) is treated as a separate task. With only *k* labelled images from a new session, does starting from a Reptile initialisation give better depth than ordinary fine-tuning from the pretrained model?

## Method

- **Model:** `Intel/dpt-hybrid-midas`. Only the depth head is trained; the backbone's features are cached in fp16 so that many short runs fit on one Kaggle T4.
- **Loss:** affine-aligned smooth-L1 on sparse inverse depth from SfM, the same as the part 2 trainer.
- **Metrics:** AbsRel and RMSE on held-out query images, with depth limited to [0.5, 200] SfM units.
- **Three arms**
  - **A:** pretrained head, no adaptation
  - **B:** pretrained head, then Adam on *k* support images (learning rate 3e-4, chosen by a sweep on a development session)
  - **C:** Reptile initialisation, then the same adaptation as B
- **Reptile:** first-order Reptile meta-trained on three sessions, with a development session for model selection and a separate tripod session for testing (5 inner steps, outer step 0.5, 300 iterations).
- *k* = 1, 2, 4, 8 and 16 support images, 3 seeds each.

## Results (tripod test session)

AbsRel, lower is better. Mean of 3 seeds.

| Support images *k* | B: plain adaptation, 5 steps | C: Reptile, then 5 steps | Change |
|---|---|---|---|
| 1 | 0.1016 | 0.0989 | −2.6% |
| 2 | 0.1067 | 0.1062 | −0.5% |
| 4 | 0.0912 | 0.0879 | −3.6% |
| 8 | 0.0840 | 0.0818 | −2.6% |
| 16 | 0.0852 | 0.0816 | **−4.3%** |

- The pretrained head (arm A) scores 0.0949 on this session.
- Meta-training lowered development-session AbsRel from 0.1201 to 0.1172 (2.4%), best at iteration 25 of 300.
- Before any adaptation, the Reptile head is *worse* than the pretrained head (about 0.101 to 0.104 against 0.095), and the gap to plain adaptation shrinks after more steps.
- **Conclusion:** after 5 adaptation steps, Reptile is slightly better at every *k* (0.5% to 4.3%), but the gain is too small to matter in practice for this single-scene dataset.

## Files

| File | What it is |
|---|---|
| `meta_depth.py` | Data loading by capture session, loss and metrics, the depth adapter, arms A/B/C, learning-rate sweep and Reptile meta-training |
| `test_meta_depth.py` | CPU smoke test with tiny random DPT models and a synthetic dataset; checks the adaptation and Reptile steps |
| `arms_AB_kaggle.ipynb` | Kaggle notebook that runs arms A and B |
| `results/arms_AB_results.json` | Arm A, the learning-rate sweep and arm B from the Kaggle run |
| `results/arm_C_results.json` | Reptile meta-training history and arm C from the Kaggle run |

## How to run it

```bash
pip install numpy torch transformers pillow
python test_meta_depth.py      # quick check on CPU, no data needed
```

The real runs need a GPU and the group's exported sparse-depth dataset (images plus SfM depth per capture session), which is not included here.

## Team

AI6121 project group: Siya Bansal · Madhumitha Balaji · Gantasala Janardhanarao Harinath Umesh

## Reference

A. Nichol, J. Achiam, J. Schulman. *On First-Order Meta-Learning Algorithms.* arXiv:1803.02999, 2018.
