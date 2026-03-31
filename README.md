# SALA_NLP
## AG_NEWS Experiment Setup

We additionally evaluate SALA on the **AG_NEWS** text classification task with an **LSTM-base** backbone. The training setup is fixed for reproducibility: **300 epochs**, **batch size 64**, **learning rate 5e-4** and a **multi-step LR scheduler** with milestones at **50%** and **80%** of total epochs and decay factor **0.2**. We use **SAM** with perturbation radius **\(\rho=0.01\)** and **Lookahead** with **\(k=5\)**. Random seeds are fixed in Python, NumPy, and PyTorch. 

## Main Finding

As \(\alpha\) increases, SALA converges faster and reaches lower training loss, while the **generalization gap** also becomes larger. The **test accuracy** curves show that larger \(\alpha\) usually reaches strong performance earlier, whereas smaller \(\alpha\) tends to maintain a smaller generalization gap, which is more favorable for preserving the final test accuracy. Overall, the AG_NEWS results are consistent with our theory: larger \(\alpha\) favors optimization, while smaller \(\alpha\) is relatively better for controlling the generalization gap.
## Generalization Gap Curve
![generalization](./Gen_lstm_sam_1.png)

## Accuracy Curve
![accuracy curve](./acc_2.png)

## Training Curve
![training curve](./tra_sam_resnet_2.png)


