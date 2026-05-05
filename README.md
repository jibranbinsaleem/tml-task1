# Reproducing Leaderboard Results

This repository contains the code required to recreate our best-performing Membership Inference Attack. 

## Instructions

To reproduce the exact results submitted to the leaderboard, execute the following steps in order:

### 1. Set the API Key
Create a `.env` file in the root directory of the project. Add API key for leaderboard submission in the following format:
```env
API_KEY=your_team_key_here
```

### 2. Generate Predictions
Run the main extraction and classification script. This will automatically load the target model, extract the features, train the Random Forest classifier, and output the final scores to a new `submission.csv` file.
```bash
python3 task.py
```

### 3. Submit to Leaderboard
Once the `submission.csv` file has been generated in the directory, run the submission script to upload your results to the evaluation server.
```bash
python3 submit.py
```

---

> **Note:** Alternatively, the generation and submission scripts have been combined into `task_template.py`. However, this script has not been fully tested. The step-by-step method outlined above is verified and was the exact method used for our official submission.
