# Data Directory

Place the Jigsaw Toxic Comment Classification Challenge files here:

- `train.csv` — labeled training data (id, comment_text, toxic,
  severe_toxic, obscene, threat, insult, identity_hate)
- `test.csv` — unlabeled test data (id, comment_text)

Source: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data

These files are intentionally excluded from version control (see
`.gitignore`) because of their size (~60–70 MB each). The project was
developed and validated against the full 159,571-row `train.csv`.
