# Supervised Crack Segmentation

In this project we address the **weakly-supervised semantic segmentation** problem for detecting road cracks using only **image-level labels**. The final goal is to localize cracks in images without training a fully supervised segmentation model.

The dataset used in this project is the Crack Segmentation Dataset from Kaggle:  
https://www.kaggle.com/datasets/lakshaymiddha/crack-segmentation-dataset

---

## Our Idea

Instead of directly training a segmentation network, we formulate the problem as a **binary image classification task** (crack / no crack) and then extract **spatial localization cues** from the trained classifier.

We explored two main model families:

- A **CNN-based classifier**
- A **Vision Transformer (ViT)-based classifier**

For both approaches, segmentation masks are obtained by exploiting **internal feature representations or attention maps**, making the method weakly supervised.

---

## CNN-based Approach

Our initial approach was based on a convolutional neural network trained for binary classification. The CNN operates on relatively high-resolution images (448×448) to preserve fine crack details.

Once the classifier is trained, feature activations from the final convolutional layers can be interpreted as **coarse localization maps** highlighting regions that contribute most to the crack prediction.

However, we observed that CNN activations often focus on **broader contextual regions** rather than thin crack structures, which limits their segmentation quality.

![Base CNN](images/base_cnn.png)
---

## Vision Transformer (ViT) Approach

To improve localization, we implemented a **custom Vision Transformer (ViT)** classifier.

### Motivation

Unlike CNNs, ViTs operate on **patch-level representations** and rely on **self-attention**, which allows the model to explicitly learn **long-range dependencies** and focus on small but discriminative regions such as cracks.

### Model Overview

- Images are split into non-overlapping patches
- A custom convolutional patch embedding layer is used
- A class token is added
- Multiple Transformer encoder blocks are applied
- Final classification is performed using the class token

The model is trained purely for **image-level classification**, without any pixel-level supervision.

---

## Attention Rollout for Segmentation

To obtain segmentation masks from the ViT, we apply **attention rollout**:

- Attention matrices from all Transformer layers are collected
- Attention is recursively propagated through the network
- The final attention map represents how much each image patch contributes to the classification decision

This attention map is then reshaped and upsampled to image resolution, producing a **coarse crack segmentation mask**.

![Base ViT](images/base_vit.png)

---

## Training Details

### Data Splitting
- Training and validation split: **80% / 20%**
- Separate Kaggle test set used for final evaluation

### Data Augmentation
We applied several augmentations to improve generalization:

- Random horizontal flips
- Random rotations (0°, 90°, 180°, 270°)
- Color jitter (brightness, contrast, saturation, hue)
- Random resized crops

CutMix and MixUp were tested but abandoned, as they degraded performance due to the **high class imbalance** and thin crack structures.

### Optimization
- Loss function: **Weighted Cross-Entropy Loss**
- Optimizer: **AdamW**
- Learning rate: `1e-4`
- Batch size: `8`
- Number of epochs: `50`

---

## Classification Performance

The trained ViT classifier achieves strong performance on the validation set despite using only image-level labels.


| Epoch | Loss | Accuracy | Precision | Recall | F1-score |
|-------|------|----------|-----------|--------|----------|
| 1     |0.4316| 0.9245   | 0.9334    | 0.9846 | 0.9583   |
| 10    |0.2131| 0.9146   | 0.9910    | 0.9114 | 0.9495   |
| 20    |0.1785| 0.9396   | 0.9913    | 0.9398 | 0.9648   |
| 30    |0.1804| 0.9385   | 0.9925    | 0.9374 | 0.9642   |
| 40    |0.2052| 0.9214   | 0.9936    | 0.9167 | 0.9536   |
| 50    |0.3314| 0.9057   | 0.9667    | 0.9250 | 0.9454   |


---

## Post-processing

The raw attention rollout maps are noisy and low-resolution. To improve segmentation quality, we apply several post-processing steps:

- Min–max normalization
- Upsampling to original image size
- Thresholding to obtain binary masks

These steps significantly reduce background noise and improve crack continuity.

![Comparison](images/comparison.png)

---

## Final Results

The final pipeline produces reasonable crack localization results without any pixel-level supervision. While the masks are coarse, they successfully highlight crack regions and demonstrate the effectiveness of attention-based weak supervision.

![Example1](images/example1.png)
![Example2](images/example2.png)
![Example3](images/example3.png)

---

## Conclusion

In this project we demonstrated that:

- Weakly supervised crack segmentation is feasible using image-level labels
- Vision Transformers provide better localization than CNNs in this setting
- Attention rollout is an effective tool for extracting segmentation cues
- Careful augmentation and loss weighting are crucial due to class imbalance

Future work could include:
- Refining attention maps with CRFs or morphological operations
- Combining CNN and ViT features
- Training with pseudo-label refinement

---

