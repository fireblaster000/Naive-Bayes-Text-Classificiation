# Text Classification & Generation in Urdu

This repository contains two main projects:

- **Text Classification using Naive Bayes** (`TextClassification_NaiveBayes.ipynb`)
- **Text Generation using Shannon Visualization Method** (`TextGen_ShanonVisMthod.ipynb`)

---

## 1. Text Classification using Naive Bayes

### Overview

Implements a Naive Bayes classifier from scratch and compares it with scikit-learn's implementation for emotion classification on the [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) dataset. The dataset contains sentences labeled with six emotions: joy, sadness, anger, fear, love, and surprise.

### Main Steps

- **Data Loading:** Uses HuggingFace `datasets` to load the emotion dataset.
- **Preprocessing:** Cleans text by lowercasing, removing punctuation, numbers, URLs, extra whitespace, and stopwords.
- **Vectorization:** Implements a custom Bag of Words model and uses scikit-learn's `CountVectorizer`.
- **Model Implementation:**
  - Custom Naive Bayes classifier (`NaiveBayes` class).
  - scikit-learn's `MultinomialNB` for comparison.
- **Evaluation:** Prints classification report and confusion matrix using `sklearn.metrics`.

### How to Run

Open [TextClassification_NaiveBayes.ipynb](TextClassification_NaiveBayes.ipynb) in Jupyter or VS Code and run all cells.

---

## 2. Text Generation using Shannon Visualization Method

### Overview

Implements n-gram language modeling for Urdu text generation using the Shannon Visualization Method. Uses a corpus of Urdu short stories by Patras Bukhari.

### Main Steps

- **Data Loading:** Extracts and reads all stories from a zip archive.
- **Preprocessing:** Uses `urduhack` for normalization, punctuation removal, and tokenization.
- **Unigram & Bigram Creation:**
  - Calculates unigram and bigram frequencies and probabilities.
  - Displays top n unigrams/bigrams with pandas styling.
- **Text Generation:**
  - Generates sentences by probabilistically chaining bigrams.
  - Ensures sentences are of reasonable length.
- **Sentence Probability Calculation:**
  - Computes the probability of generated sentences using unigram probabilities.

### How to Run

Open [TextGen_ShanonVisMthod.ipynb](TextGen_ShanonVisMthod.ipynb) in Jupyter or VS Code and run all cells. Make sure the Urdu stories zip file path is correct.

---

## Requirements

- Python 3.7+
- Jupyter Notebook or VS Code
- Libraries:
  - numpy
  - pandas
  - scikit-learn
  - matplotlib
  - seaborn
  - nltk
  - urduhack
  - datasets (HuggingFace)

Install dependencies with:

```sh
pip install numpy pandas scikit-learn matplotlib seaborn nltk urduhack datasets
```

For Urdu text processing, download required resources:

```python
import urduhack
urduhack.download()

import nltk
nltk.download('punkt')
```

---

## File Structure

- `TextClassification_NaiveBayes.ipynb` — Naive Bayes text classification notebook.
- `TextGen_ShanonVisMthod.ipynb` — Urdu text generation notebook.
- `README.md` — This documentation file.

---

## Notes

- Ensure the Urdu stories dataset is available and the path is correctly set in the notebook.
- The notebooks are self-contained and include code, explanations, and output visualizations.
- For best results, run in an environment with Jupyter or VS Code's notebook support.

---

## License

This project is for educational purposes only. Contact at ibrahimfarrukh000@gmail.com for any help/guidance.
