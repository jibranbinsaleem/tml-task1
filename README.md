# Reproducing Leaderboard Results

This repository contains the code required to recreate our best-performing Membership Inference Attack. 

### Instructions

To reproduce the exact results submitted to the leaderboard, execute the following commands in order:

**1. Generate Predictions**
Run the main extraction and classification script. This will automatically load the target model, extract the features, train the Random Forest meta-classifier, and output the final scores to `submission.csv`.

```bash
python3 task.py
```

**2. Submit to Leaderboard**
Once the `submission.csv` file has been generated in the directory, run the submission script to upload the results to the evaluation server.

```bash
python3 submit.py
```
