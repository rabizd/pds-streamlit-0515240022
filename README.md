# 🎬 Hit or Flop? Predicting Box Office Success

**Name:** Rabia Zeynep Doğan
**Student number:** 0515240022
**Course:** Programming for Data Science - Term Project

**Live app:** (https://pds-app-0515240022.streamlit.app/)

## Project description
This Streamlit app predicts whether a movie will be a **Hit** (gross ≥ 2 × budget) or a **Flop** at the box office, using only information known before the release: budget, runtime, year, genre, age rating and country. The app walks through the full data science workflow in six tabs: data overview, visualization, pre-processing, feature importance, a Random Forest classification model and a prediction interface.

## Dataset
- **Name:** Movie Industry
- **Creator:** Daniel Grijalvas (data scraped from IMDb)
- **Source:** https://www.kaggle.com/datasets/danielgrijalvas/movies
- **Size:** 7,668 movies (1980-2020), 15 columns. 5,436 movies remain after removing movies with missing budget or gross.
- **Target:** `success` (Hit / Flop), created from `gross` and `budget`.
- **Predictors:** `budget`, `runtime`, `year`, `genre`, `rating`, `country`.

## How to run the app locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Repository structure
```
app.py             # Streamlit application
requirements.txt   # Python packages
data/movies.csv    # Dataset
README.md          # This file
```

## References
- Grijalvas, D. *Movie Industry* dataset. Kaggle. https://www.kaggle.com/datasets/danielgrijalvas/movies
- Streamlit documentation: https://docs.streamlit.io
- scikit-learn documentation (Pipeline, ColumnTransformer, SimpleImputer, OneHotEncoder, RandomForestClassifier): https://scikit-learn.org/stable/
- seaborn documentation: https://seaborn.pydata.org
- Course material: Programming for Data Science

## AI Use Statement
I used **Claude (Anthropic)** in this project. [BU KISMI KENDİ SÖZLERİNLE, DÜRÜSTÇE DÜZENLE]
- **Which parts:** Claude helped me choose the dataset and the problem, and generated most of the code in `app.py` (all six tabs), `requirements.txt` and this README template. It also explained the code to me step by step.
- **How I checked the output:** I ran the app locally, went through every tab, read the code line by line and asked Claude to explain the parts I did not understand (Pipeline, data leakage, Random Forest importance). I checked that the accuracy shown in the app is the real test-set result and I edited the explanation texts.
