<picture>
<source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="assets/still/envelope-dark.svg">
<source media="(prefers-reduced-motion: reduce)" srcset="assets/still/envelope-light.svg">
<source media="(prefers-color-scheme: dark)" srcset="assets/envelope-dark.svg">
<img src="assets/envelope-light.svg" width="100%" alt="Phishing Email Detection, written on an airmail envelope. On the stamp, a fish looks at an envelope on a hook.">
</picture>

A classifier that tells phishing emails from safe ones. It gets **98.46%** right on 16,415 emails it had never seen.

Then one friendly email started shouting.

### The email that shouted

<picture>
<source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="assets/still/letter-dark.svg">
<source media="(prefers-reduced-motion: reduce)" srcset="assets/still/letter-light.svg">
<source media="(prefers-color-scheme: dark)" srcset="assets/letter-dark.svg">
<img src="assets/letter-light.svg" width="100%" alt="A letter to Sarah about a project roadmap has a phishing risk of 0.46%. The same letter in capitals has a risk of 100%.">
</picture>

Same words, same Sarah. Only the capital letters changed.

### What happened

The model reads the words of an email plus seven warning signs. But the dataset had already lost its punctuation and its capital letters. So most of the signs had little or nothing to show:

<picture>
<source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: reduce)" srcset="assets/still/customs-dark.svg">
<source media="(prefers-reduced-motion: reduce)" srcset="assets/still/customs-light.svg">
<source media="(prefers-color-scheme: dark)" srcset="assets/customs-dark.svg">
<img src="assets/customs-light.svg" width="100%" alt="The seven warning signs and how many of the 65,658 training emails had them. Links 0, links to an IP address 0, exclamation marks 0, capital letters 3, urgent words 27,084, length 65,658, word count 65,658.">
</picture>

Each number is how many of the 65,658 training emails had that sign.

The model had almost never seen a capital letter, so it panicked when it met a whole email of them. When I put all 16,415 test emails in capitals, accuracy fell from 98.46% to 52.21%.

**The fix:** [predict.py](predict.py) now cleans a new email the same way the training emails were cleaned. Both versions of Sarah's email score **0.21%**.

### Results

82,073 emails from Kaggle: 65,658 to learn from, 16,415 kept aside for the test. The split came first, so nothing from the test emails leaked into training.

| Model | Accuracy | Precision | Recall | F1 | Training time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Neural network** (saved model) | **98.46%** | 98.37% | 98.69% | 98.53% | 5.79 s |
| Logistic regression | 98.42% | 98.15% | 98.83% | 98.49% | 0.30 s |
| Linear classifier (SGD) | 98.36% | 98.00% | 98.87% | 98.43% | 0.29 s |
| Random forest | 95.55% | 93.38% | 98.45% | 95.85% | 2.01 s |
| Naive Bayes | 95.05% | 98.41% | 91.99% | 95.10% | 0.01 s |

The saved model made 252 mistakes: 112 phishing emails got through, and 140 safe ones were blocked. Trained again on the words alone, without the seven signs, the same network scores 98.43%. The words do nearly all the work.

<details>
<summary><b>See the charts</b></summary>
<br>

![Scores and ROC curves for the five models](model_comparison_real_data.png)
![Confusion matrices for the five models](confusion_matrices_real_data.png)
![The features that matter most](feature_importance_real_data.png)

The charts call the SGD model "Linear Support Vector Classifier". It was trained with log loss, so it is really a second logistic regression.

</details>

### Try to fool it

```bash
git clone https://github.com/reshmanth-sai/AI-Driven-Phishing-Email-Detection-NLP.git
cd AI-Driven-Phishing-Email-Detection-NLP
pip install -r requirements.txt
python predict.py "Your account has been suspended. Click here to verify your password."
```

```
PHISHING  risk 99.63%
```

The trained model is included. `python test_predict.py` checks that shouting no longer changes the answer.

### Where it still fails

- **Everyday notices.** "Your order has shipped and will arrive on Tuesday. Track your parcel in the app." scores 95% risk.
- **Quiet scams.** A polite message from "Daniel in finance" asking for gift card codes scores 13% and gets through.
- **Other people's mailboxes.** Some of its strongest signs of a safe email are names from the old mailboxes in the data, such as "enron" and "vince". Your inbox looks different.

It is a study project, not a spam filter. To make the missing signs useful, it needs raw emails with their links and punctuation still in place.

### What is inside

| File | What it is |
| :--- | :--- |
| [Notebook](<Phising Email Detection.ipynb>) | The full work, from data to results. The dataset is not included. |
| [predict.py](predict.py) | Scores one email |
| [test_predict.py](test_predict.py) | Checks the shouting fix |
| `phishing_detector_pipeline.pkl` | The trained model |
| [comparative_analysis_real_data.csv](comparative_analysis_real_data.csv) | The scores above, unrounded |
| [Project report](AI-Driven-Phishing-Email-Detection-Using-NLP-Report.pdf) | The internship report |

---

Built by [Naidu Reshmanth Sai](https://github.com/reshmanth-sai) during the 2026 summer internship at the Indian Institute of Computing and Technology.

Next story: [the alien test](https://github.com/reshmanth-sai/AI-Powered-Fake-News-Detection).
