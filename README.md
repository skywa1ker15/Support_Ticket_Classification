# Support ticket classifier

Reads a customer's message and works out which of 77 support topics it is about. When it isn't sure, it passes the ticket to a person instead of guessing.

## Results

Measured on 3,080 tickets the model never saw in training. `python train.py` reproduces every number.

| | |
|---|---|
| Accuracy across 77 topics | **91.6%** |
| Always guessing one topic | 1.3% |
| Accuracy with a typo in every ticket | 86.0% |
| Tickets handled without a person | 94.3% |
| Accuracy on those tickets | 94.6% |

The hardest topics are ones that overlap, such as a failed transfer and a pending one. The five weakest are listed in [reports/metrics.json](reports/metrics.json).

## Why I changed the dataset

The first version used a public set of 8,469 support tickets. I compared its model with simply guessing, and guessing won:

| Original data | Guessing | Trained model |
|---|---|---|
| Ticket type | 20.7% | 19.1% |
| Priority | 25.9% | 25.1% |

The labels in that file have no link to the text, so no model could learn from it. I moved to [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets), which has real questions with checked labels. I also removed priority prediction, because I have no trustworthy priority labels to train on. `python audit_original_data.py` repeats the check.

## Run it

```bash
pip install -r requirements.txt
python train.py          # trains, tests and saves the model
streamlit run app.py     # opens the demo
```

Run the tests with `pip install pytest && pytest`.

## How it works

- **Text features:** TF-IDF on words and word pairs, plus short runs of letters so a misspelled word still counts.
- **Model:** logistic regression, which gives a confidence for each topic.
- **Review rule:** tickets under 40% confidence go to a person. I chose that cut-off on validation data, not on the test set.
- **Clean test:** six questions appeared in both the training and test files, so I removed them from training.

## Limits

It only knows banking topics and only reads English. Using it for an IT helpdesk would need a few thousand labelled helpdesk tickets.

## Data

Banking77 by PolyAI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), 2020.
