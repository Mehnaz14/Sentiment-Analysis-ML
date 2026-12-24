# Sentiment Analysis Using Machine Learning

Classifies tweets as **negative**, **neutral** or **positive** using TF-IDF features and classical machine learning models.

## Dataset
[TweetEval](https://github.com/cardiffnlp/tweeteval) sentiment benchmark, with its standard splits: 45,615 training, 2,000 validation and 12,284 test tweets. The notebook downloads the data automatically.

## Method
1. Exploratory data analysis
2. Text cleaning (links and mentions removed; negation words kept)
3. Word and character TF-IDF, fitted on training data only
4. Comparison of four models on the validation set
5. One final evaluation of the chosen model on the test set

## Validation results
| Model | Accuracy | Macro F1 |
|---|---|---|
| Linear SVM | 70.7% | 0.683 |
| Logistic Regression | 70.1% | 0.680 |
| Naive Bayes | 64.9% | 0.598 |
| Random Forest | 61.4% | 0.592 |

![Validation results](images/validation_results.png)

## Test results (Linear SVM)
| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.62 | 0.62 | 0.62 |
| Neutral | 0.66 | 0.63 | 0.64 |
| Positive | 0.58 | 0.64 | 0.61 |

**Accuracy: 62.9% | Macro F1: 0.624**

![Confusion matrix](images/confusion_matrix.png)

## Analysis
- Always predicting "neutral" would give about 48% accuracy, so the model learns a useful signal.
- Linear SVM and Logistic Regression perform almost equally and beat Naive Bayes and Random Forest.
- Scores are lower on the test set than on validation, so the model generalises less well to the test tweets.
- Positive has the lowest precision. Some neutral sentences are also predicted as positive.

## Limitations and next steps
TF-IDF does not understand context or sarcasm well. A next step is to fine-tune a BERT-based model and compare it with this baseline.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook Sentiment_Analysis.ipynb
```
