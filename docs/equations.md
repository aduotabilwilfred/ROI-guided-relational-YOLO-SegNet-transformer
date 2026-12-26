# Requirements: ROI-guided Relational YOLO-SegNet (Natarajan et al., Sci Rep 2026, 16:14603)

Tags: [P] stated in the paper, [S] from a source paper or library, [A] our assumption.

## 1. Pipeline
OSGDF denoising -> YOLOv8 detection -> ROI-guided relational segmentation -> image-level normal/tumour classification. FHEO tunes hyperparameters offline. [P]

## 2. Equations

### 2.1 OSGDF
- SG polynomial (Eq. 2-3): z(j) = sum_{p=0..P} b_p j^p, |j| <= n, window c = 2n+1, P < c. [P]
- SNR (Eq. 1, printed): 10 log10( Std(S_nf) / Std(S_nf - S_sg) ). A std ratio needs 20 log10, and maximising it favours no filtering.
- Fitness used [A]: 20 log10(noise_in / noise_out), only if edge preservation >= 0.90. A weighted penalty (lambda = 10) was tested on synthetic images and still favoured the heaviest smoothing.
- Tunicate Swarm Algorithm [S, Kaur 2020]: A = G/M; G = c2 + c3 - F; F = 2 c1; M = floor(Pmin + c1 (Pmax - Pmin)), Pmin=1, Pmax=4;
  PD = |FS - r P(x)|; P(x) = FS + A PD if r >= 0.5 else FS - A PD; swarm: P(x+1) = (P(x) + P(x+1)) / (2 + c1).

### 2.2 Detector [S, Ultralytics YOLOv8]
- CBS = Conv -> BatchNorm -> SiLU. C2f: 1x1 conv, split, n bottlenecks, concat, 1x1 conv.
- Standard loss: 7.5 CIoU + 0.5 BCE + 1.5 DFL.
- CIoU loss = 1 - IoU + rho^2/c^2 + alpha v; v = (4/pi^2)(atan(wg/hg) - atan(w/h))^2; alpha = v / (1 - IoU + v).

### 2.3 Bi-level routing attention (Eq. 4-6) [S, Zhu 2023]
- S x S regions; q = Y^r W_q, k = Y^r W_k, v = Y^r W_v.
- Affinity A = q_r k_r^T on region means; J = topk(A); kg = gather(k, J), vg = gather(v, J).
- O = softmax(q kg^T / sqrt(d)) vg + LCE(v), LCE = 5x5 depthwise conv.

### 2.4 SegFormer parts (Eq. 7-14) [S, Xie 2021]
- Attention = softmax(Q K^T / sqrt(d_head)) V.
- Sequence reduction: K' = Reshape(N/R, C R)(K); K = Linear(C R, C)(K').
- Mix-FFN: out = MLP(GELU(Conv3x3(MLP(x)))) + x.
- All-MLP decoder: F_i' = Linear(C_i, C); upsample to H/4 x W/4; F = Linear(4C, C)(concat); M = Linear(C, ncls)(F).

### 2.5 RTrB (Eq. 15-20) [P; matches RTNet, Huang et al., arXiv 2201.11037]
- F_SA = K_SA(f_m)^T Q_SA(f_m); F_CA = K_CA(f_w)^T Q_CA(f_m)   (f_m tumour, f_w surrounding bone)
- G_SA = V_SA(f_m) softmax(F_SA); G_CA = V_CA(f_w) softmax(F_CA)
- f_k = W_k G_k + f_m (element-wise add, W_k 1x1 conv), k in {SA, CA}
- f_out = [f_SA ; f_CA] -> 2C channels; reduce to C with a 1x1 conv [A].

### 2.6 FHEO (Eq. 21-26)
Not used for the reported results. The code is in `archive/experiments/code/fheo.py`.

Fire Hawk [S, Azizi 2023]
- Init: x = x_min + rand (x_max - x_min)   (paper's Eq. 21 drops the "+")
- D = Euclidean distance between hawk and prey.
- Hawk: FH' = FH + (r1 GB - r2 FH_near)
- Prey inside territory: PR' = PR + (r3 FH - r4 SP_territory); outside: PR' = PR + (r5 FH_other - r6 SP_all)
Election Optimizer [S, Zhou 2024]
- X3 = X_best + r (X_best - TF X_rival); X4 = X_best + (X_mean - X_best) SF r
Paper's forms (Eq. 23-25) [P]
- X' = X + r (X_best - X) + r (X_k - X); X' = X + r (X_safe - X)
- X' = X + r (X_opp - X) + a (X_best - X), a in [0,2]; X' = X + r (X_mean - X)
- beta = 1 - (t/T)^2 (Eq. 26, defined but never used). Hybrid rule [A]: use EO with probability 1 - beta, else Fire Hawk.
Search [P]: lr 1e-5..1e-2, batch 8-32, dropout 0.1-0.5, embedding 128-512; population 20, 50 iterations, fitness = validation Dice.

### 2.7 Metrics (Eq. 27-32), tumour = positive
- Acc = (TP+TN)/N; Precision = TP/(TP+FP); Recall = TP/(TP+FN); Specificity = TN/(TN+FP)
- F1 = 2PR/(P+R)   (the printed formula is wrong)
- Dice = 2|A and B|/(|A|+|B|); Jaccard = |A and B|/|A or B|; J = D/(2-D) per image.

## 3. Size and cost
Targets [P]: 12.3M parameters, 18.6 GFLOPs, input 512x512, 48 ms on RTX 3090, < 2.1 GB.

Measured with `python -m kokorantumi.cli budget` (FLOPs = 2 x multiply-adds):

| Part | Value |
|---|---|
| Detector with BiFormer | 11,410,419 parameters, 18.35 GFLOPs |
| Relational decoder | 750,209 parameters, 0.93 GFLOPs per region |
| Classifier | 131,585 parameters |
| Total | 12,292,213 parameters (-0.06%), 19.29 GFLOPs with one region (+3.7%) |

Latency and memory have not been measured.

## 4. Training [P unless tagged]
50 epochs, batch 16, AdamW, lr 1e-4, cosine schedule; Dice loss (segmentation) + BCE (classification).
Augment: flip, rotation, zoom, contrast; apply geometry to image and mask together.
Ours [A]: 100 detector warm-up epochs, then 50 joint with averaged weights (decay 0.998). Total loss = detection + 0.5 image BCE + mask (BCE + Dice), mask loss on tumour regions only.

## 5. Data and evaluation
- BTXRD with polygon masks [A], split 70/15/15 with near-identical X-rays kept together. BTXRD has no patient ID.
- Per-image Dice on tumour images (a miss scores 0), false masks on normal images, and classification metrics, averaged over two seeds.
- An earlier five-fold run is described in `archive/README.md`.

## 6. Sources
- Paper: https://doi.org/10.1038/s41598-026-44297-8
- Dataset publisher's card (box annotations): https://huggingface.co/datasets/VibhuRaj01/Bone_Tumor
- BTXRD: https://huggingface.co/datasets/MedOtter/BTXRD
- RTNet: https://arxiv.org/pdf/2201.11037
- BiFormer: https://arxiv.org/pdf/2303.08810
- SegFormer: https://arxiv.org/pdf/2105.15203
- YOLOv8 config: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/v8/yolov8.yaml
- Fire Hawk Optimizer: https://link.springer.com/article/10.1007/s10462-022-10173-w
- Election Optimizer: https://mdpi.com/2227-7390/12/10/1513
