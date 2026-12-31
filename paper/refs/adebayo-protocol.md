# Adebayo et al. (2018), "Sanity Checks for Saliency Maps": test protocol

**Citation.** Julius Adebayo, Justin Gilmer, Michael Muelly, Ian Goodfellow, Moritz Hardt, Been Kim. Sanity Checks for Saliency Maps. In *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*, pp. 9505–9515, 2018.
- Proceedings: https://papers.nips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html (PDF: https://proceedings.neurips.cc/paper_files/paper/2018/file/294a8ed24b1ad22ec2e7efea049b8737-Paper.pdf)
- arXiv: https://arxiv.org/abs/1810.03292 (v3, 6 Nov 2020)

**What was read.** arXiv v3 read in full (main text, references, Appendices A–C, all figure captions). The NeurIPS 2018 proceedings PDF (main text only, 11 pages, no appendix) was also read for Sections 1–5 and compared with v3. Section numbers below are the same in both versions. Where the two versions differ, both are quoted.

---

## 1. The general idea (my summary)

Both tests are randomisation tests. You compare the explanation from the real setting with the explanation from a setting where you deliberately broke something the explanation is meant to depend on. If the explanation barely changes, the method does not depend on that thing, so it cannot be used for tasks that need it.

> "Our methodology derives from the idea of a statistical randomization test, comparing the natural experiment with an artificially randomized experiment. We focus on two instantiations of our general framework: a model parameter randomization test, and a data randomization test." (Section 1)

## 2. Model parameter randomization test

### 2.1 Definition

> "The model parameter randomization test compares the output of a saliency method on a trained model with the output of the saliency method on a randomly initialized untrained network of the same architecture. If the saliency method depends on the learned parameters of the model, we should expect its output to differ substantially between the two cases. Should the outputs be similar, however, we can infer that the saliency map is insensitive to properties of the model, in this case, the model parameters. In particular, the output of the saliency map would not be helpful for tasks such as model debugging that inevitably depend on the model." (Section 1)

> "Our proposed model parameter randomization test assesses an explanation method's sensitivity to model parameters. We conduct two kinds of randomization. First we randomly re-initialize all weights of the model both completely and in a cascading fashion. Second, we independently randomize a single layer at a time while keeping all others fixed. In both cases, we compare the resulting explanation from a network with random weights to the one obtained with the model's original weights." (Section 3)

### 2.2 Cascading randomization (top layer first)

In my words: start from the trained model. Re-initialise the output (logits) layer, compute the explanation and compare it with the original. Then also re-initialise the next layer down, and so on, keeping every layer above already randomised, until the whole network is random. Each step gives one similarity value, so the result is a curve of similarity against "randomised down to layer k".

> "Overview. In the cascading randomization, we randomize the weights of a model starting from the top layer, successively, all the way to the bottom layer. This procedure destroys the learned weights from the top layers to the bottom ones." (Section 3.1)

> "Progression from left to right indicates complete randomization of network weights (and other trainable variables) up to that 'block' inclusive. We show images for 17 blocks of randomization. Coordinate (Gradient, mixed_7b) shows the gradient explanation for the network in which the top layers starting from Logits up to mixed_7b have been reinitialized. The last column corresponds to a network with completely reinitialized weights." (Figure 2 caption)

> "In all plots, y axis is the rank correlation between original explanation and the randomized explanation derived for randomization up to that layer/block, while the x axis corresponds to the layers/blocks of the DNN starting from the output layer. The black dashed line indicates where successive randomization of the network begins, which is at the top layer." (Figure 4 caption, arXiv v3; Figure 3 in the NeurIPS version)

### 2.3 Independent (layer-by-layer) randomization

In my words: for each layer separately, randomise only that layer and keep every other layer at its trained weights. This isolates which layers the explanation depends on.

> "As a different form of the model parameter randomization test, we now conduct an independent layer-by-layer randomization with the goal of isolating the dependence of the explanations by layer. This approach allows us to exhaustively assess the dependence of saliency masks on lower versus higher layer weights. More concretely, for each layer, we fix the weights of other layers to their original values, and randomize one layer at a time." (Section 3.2, arXiv v3; the last sentence is not in the NeurIPS 2018 version, which says the same thing in Section 3: "we independently randomize a single layer at a time while keeping all others fixed")

> "each 'layer'/'block' is randomized independently, i.e., the rest of the weights are kept at the pre-trained values, while only each layer/block is randomized." (Figure 3 caption, arXiv v3)

### 2.4 How the weights are re-initialised

> "For the model parameter randomization tests, we re-initialized the parameters of each of the models with a truncated normal distribution. We replicated these randomization for a uniform distribution and obtain identical results." (Appendix B, "Randomization Tests")

> "For the randomization tests, we re-initialized on a per-block basis. As noted in [43], each inception block consists of multiple filters of different sizes. In this case, we randomize all the the filter weights, biases, and batch-norm variables for each inception block. In total, this randomization occurs in 17 phases." (Appendix B, Inception v3)

> "The weight initialiazation scheme followed was a truncated normal distribution (mean: 0, std: 0.01). We also tried a uniform distribution as well, and found that our results still hold." (Appendix B, CNN on MNIST and Fashion MNIST)

Models: Inception v3 on ImageNet, a CNN and an MLP on MNIST and Fashion MNIST, and an Inception v4 on skeletal radiograms (Appendix B).

## 3. Data randomization test

In my words: train a second copy of the same architecture on the same training inputs but with the labels randomly permuted, until it fits the random labels (above 95% training accuracy). Then compute explanations from both models on the same test inputs and compare them.

> "The data randomization test compares a given saliency method applied to a model trained on a labeled data set with the method applied to the same model architecture but trained on a copy of the data set in which we randomly permuted all labels. If a saliency method depends on the labeling of the data, we should again expect its outputs to differ significantly in the two cases. An insensitivity to the permuted labels, however, reveals that the method does not depend on the relationship between instances (e.g. images) and labels that exists in the original data." (Section 1)

> "In our data randomization test, we permute the training labels and train a model on the randomized training data. A model achieving high training accuracy on the randomized training data is forced to memorize the randomized labels without being able to exploit the original structure in the data." (Section 4)

> "In our experiments, we permute the training labels for each model and data set pair, and train the model to greater than 95% training set accuracy. Note that the test accuracy is never better than randomly guessing a label (up to sampling error). For each resulting model, we then compute explanations on the same test bed of inputs for a model trained with true labels and the corresponding model trained on randomly permuted labels." (Section 4)

> "For the random labels test, we randomize, completely, the training labels for a each-model dataset pair (MNIST and Fashion MNIST) and then train the model to greater than 95 percent training set accuracy. As expected the performance of these models on the tests set is random." (Appendix B)

The data randomization test was run on MNIST and Fashion MNIST only (CNN and MLP), not on ImageNet (Appendix B; Figures 6, 22–25).

## 4. Similarity metrics

Four metrics, all comparing the original explanation with the randomised one:

> "Similarity Metrics. For quantitative comparison, we rely on the following metrics: Spearman rank correlation with absolute value (absolute value), Spearman rank correlation without absolute value (diverging), the structural similarity index (SSIM), and the Pearson correlation of the histogram of gradients (HOGs) derived from two maps. We compute the SSIM and HOGs similarity metric on ImageNet examples without absolute values." (Section 2.2)

> "The SSIM and HOGs metrics are computed for ImageNet explanation masks. We do this because these metrics are suited to natural images, and to avoid the somewhat artificial structure of Fashion MNIST and MNIST images." (Appendix B, "Calibration for Similarity Metrics")

Implementation details:

> "We use the skimage HOG function with a (16, 16) pixels per cell. Note that the input to the HOG function is 299 by 229 with the values normalized to [-1, +1]. We also used the skimage SSIM function with a window size of 5." (Appendix B)

Normalisation (NeurIPS 2018 version only, footnote 4 to Section 2.2):

> "We normalize the maps to the range [−1.0, 1.0]. Normalizing in this manner potentially ignores peculiar characteristics of some saliency methods."

Visualisation modes (Section 2.2): "absolute-value (ABS), we take absolute values of a normalized map" and "diverging visualization, we leave the map as is, and use different colors to show positive and negative importance."

**Why both Spearman variants matter.** The paper shows the two can disagree: with absolute values, Gradient⊙Input and Integrated Gradients still look similar after randomisation, but without absolute values the correlation falls to about zero because the sign flips.

> "This visual similarity is reflected in the SSIM comparison (Figure 5), and the rank correlation with absolute value (Figure 4-Top). However, re-initialization disrupts the sign of the map, so that the spearman rank correlation without absolute values goes to zero (Figure 4-Bottom) almost as soon as the top layers are randomized." (Section 3.1, arXiv v3)

### Calibration (what "low similarity" looks like)

> "First we measure, for each metric, the similarity between an explanation mask and a randomly sampled (Uniform or Gaussian) mask. Second, we measure, for each metric, the similarity between two randomly sampled explanation masks (Uniform or Gaussian). Together, these two tasks allow us to see if high values for a particular metric indeed correspond to meaningfully high values." (Appendix B)

Reported calibration for 50 ImageNet validation images, as (Spearman no-ABS, Spearman ABS, HOGs, SSIM): gradient vs random Gaussian mask (−0.00049, 0.00032, −0.0016, 0.00027); two random uniform masks (0.00016, −0.0015, 0.078, 0.00076) (Appendix B). So values near 0 are the chance floor.

## 5. What counts as passing and failing

The paper gives **no numeric threshold** and no statistical test for passing. The criterion is qualitative: a method passes if its explanation changes substantially when the model parameters (or labels) are randomised, and fails if the explanation stays similar, judged from the similarity curves, the bar charts and visual inspection.

> "If the saliency method depends on the learned parameters of the model, we should expect its output to differ substantially between the two cases. Should the outputs be similar, however, we can infer that the saliency map is insensitive to properties of the model" (Section 1)

> "If we discover an invariance that is incompatible with the requirements of the task at hand, we can safely reject the method. As such, our tests can be thought of as sanity checks to perform before deploying a method in practice." (Section 1)

The verdict as stated in each version:

- arXiv v3: "3. Of the methods tested, Gradients & GradCAM pass the sanity checks, while Guided BackProp & Guided GradCAM are invariant to higher layer parameters; hence, fail." (Section 1, contributions)
- NeurIPS 2018: "3. Of the methods we tested, Gradients & GradCAM pass the sanity checks, while Guided BackProp & Guided GradCAM fail. In the other cases, we observe a visual perception versus ranking dichotomy, which we describe in our results." (Section 1, contributions)

Methods that "fail" are judged unsuitable for model- or data-dependent tasks:

> "4. Consequently, our findings imply that the saliency methods that fail our proposed tests are incapable of supporting tasks that require explanations that are faithful to the model or the data generating process." (Section 1)

The paper also warns against judging by eye:

> "The observed visual perception versus ranking dichotomy indicates that naive visual inspection of the masks, in this setting, does not distinguish networks of similar structure but widely differing parameters." (Section 3.1, arXiv v3)

## 6. Discrepancy between the NeurIPS 2018 and arXiv v3 versions

The two versions disagree on how strongly Guided Backprop fails. If you cite the NeurIPS 2018 version for Guided Backprop, use the corrected wording from v3.

- NeurIPS 2018, Section 3.1: "On the other hand, across all architectures and datasets, Guided BackProp and Guided GradCAM show no change regardless of model degradation."
- NeurIPS 2018, Section 3.2: "Guided Backprop and Guided GradCAM masks remain almost unchanged regardless of the layer that is independently randomized across all networks."
- arXiv v3, Section 3.1: "However, Guided Backprop (along with Guided GradCAM) is invariant to higher layer weights." and "Masks derived from Guided Backprop remain visually and quantitatively similar to masks of a trained model until lower layer weights (those closest to the input) are randomized."
- arXiv v3, footnote 5: "A previous version of this work noted that Guided Backprop was entirely invariant; however, this is not this case."
- arXiv v3 comment on the arXiv record: "Updating Guided Backprop experiments due to bug. The results and conclusions remain the same".

The test protocol itself (cascading from the top, independent per layer, the four metrics, label permutation to above 95% training accuracy) is the same in both versions.

## 7. Notes for using this protocol on a speech or language model (my inference, not from the paper)

- The paper randomises "weights, biases, and batch-norm variables" per block; for a Transformer the natural unit is one block (attention, MLP and norm parameters), going from the last block down to the embeddings.
- The paper's pass criterion is relative and qualitative. If you want a numeric pass rule (for example, Spearman without absolute value below some value), you are adding it yourself and should say so; it is not in Adebayo et al.
- The paper's chance floor for all four metrics is about 0 (Appendix B). Reporting your own random-attribution baseline is the analogue of their calibration step.
