# Sentiment Analysis Using Machine Learning

In this project, I classify tweets as **negative**, **neutral** or **positive** using TF-IDF and a few machine learning models.

## Dataset
I used the [TweetEval](https://github.com/cardiffnlp/tweeteval) sentiment dataset. It has 45,615 tweets for training, 2,000 for validation and 12,284 for testing. The notebook downloads it, so there is nothing to add manually.

## Steps
1. Explored the data
2. Removed links and mentions, but kept words like "not" because they change the meaning
3. Turned the text into numbers with word and character TF-IDF, fitted only on training data
4. Compared four models on the validation set
5. Tested the chosen model once on the test set

## Comparing the models
| Model | Accuracy | Macro F1 |
|---|---|---|
| Linear SVM | 70.7% | 0.683 |
| Logistic Regression | 70.1% | 0.680 |
| Naive Bayes | 64.9% | 0.598 |
| Random Forest | 61.4% | 0.592 |

![Validation results](images/validation_results.png)

## Final test results
I chose Linear SVM. It got **62.9% accuracy** and **0.624 macro F1** on the test set.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.62 | 0.62 | 0.62 |
| Neutral | 0.66 | 0.63 | 0.64 |
| Positive | 0.58 | 0.64 | 0.61 |

![Confusion matrix](images/confusion_matrix.png)

## What I noticed
- Always guessing "neutral" would give about 48%, so the model is learning something useful.
- Linear SVM and Logistic Regression were very close.
- The test scores are lower than the validation scores.
- Some neutral sentences get predicted as positive.

## What could be better
TF-IDF doesn't really understand context or sarcasm. Next, I want to try a BERT model and compare it with this one.

## How to run
    pip install -r requirements.txt
    jupyter notebook Sentiment_Analysis.ipynb
