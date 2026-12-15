import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------------------------------------------------------------
# Page settings
# ---------------------------------------------------------------
st.set_page_config(page_title="Hit or Flop?", page_icon="🎬", layout="wide")

NUM_COLS = ["budget", "runtime", "year"]
CAT_COLS = ["genre", "rating", "country"]
FEATURES = NUM_COLS + CAT_COLS

# Fixed, domain-based groups for rare categories (no statistics learned from the data)
MAIN_GENRES = ["Comedy", "Action", "Drama", "Crime", "Adventure",
               "Biography", "Animation", "Horror"]
MAIN_RATINGS = ["R", "PG-13", "PG", "G"]
MAIN_COUNTRIES = ["United States", "United Kingdom", "Canada", "France", "Germany"]


# ---------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------
@st.cache_data
def load_raw():
    return pd.read_csv("data/movies.csv")


def make_target(raw):
    """Keep movies with known budget and gross, then create the target."""
    df = raw.dropna(subset=["budget", "gross"]).copy()
    df["success"] = np.where(df["gross"] >= 2 * df["budget"], "Hit", "Flop")
    return df


def group_rare(df):
    """Put rare categories into 'Other' using fixed lists (missing values stay missing)."""
    df = df.copy()
    df["genre"] = df["genre"].where(df["genre"].isin(MAIN_GENRES), "Other")
    df["rating"] = df["rating"].where(
        df["rating"].isin(MAIN_RATINGS) | df["rating"].isna(), "Other/Unrated")
    df["country"] = df["country"].where(
        df["country"].isin(MAIN_COUNTRIES) | df["country"].isna(), "Other")
    return df


raw_df = load_raw()
df = make_target(raw_df)
model_df = group_rare(df)


# ---------------------------------------------------------------
# Model (trained once and cached)
# ---------------------------------------------------------------
@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data["success"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # Every step below is fitted on the TRAINING set only (inside the Pipeline)
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), CAT_COLS),
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=42)),
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    cm = confusion_matrix(y_test, y_pred, labels=["Flop", "Hit"])
    return model, X_train, X_test, y_train, y_test, acc, train_acc, cm


model, X_train, X_test, y_train, y_test, accuracy, train_accuracy, cm = train_model(model_df)
error_rate = 1 - accuracy

# ---------------------------------------------------------------
# Sidebar: model performance is always visible
# ---------------------------------------------------------------
st.sidebar.header("📊 Model performance")
st.sidebar.write("**Model:** Random Forest")
st.sidebar.metric("Accuracy (test set)", f"{accuracy:.1%}")
st.sidebar.metric("Error rate (1 - accuracy)", f"{error_rate:.1%}")
st.sidebar.caption(
    f"Trained on {len(X_train)} movies, tested on {len(X_test)} movies (80/20 split).")

# ---------------------------------------------------------------
# Title and tabs
# ---------------------------------------------------------------
st.title("🎬 Hit or Flop? Predicting Box Office Success")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1. Data Overview", "2. Visualization", "3. Pre-processing",
    "4. Feature Importance", "5. Model", "6. Prediction"])

# ================================================================
# TAB 1 - DATA OVERVIEW
# ================================================================
with tab1:
    st.header("Data Overview")

    st.subheader("The problem and why it matters")
    st.write(
        "Making a movie costs millions of dollars, and many movies lose money. "
        "Since the pandemic and the rise of streaming platforms, studios have to be "
        "even more careful about which projects they finance. This app tries to "
        "predict, **before a movie is released**, whether it will be a **Hit** or a "
        "**Flop** at the box office, using only information that is known in advance "
        "(budget, genre, runtime, age rating, country, year). Producers, investors and "
        "cinema chains could use such a classifier as a first risk check.")

    st.subheader("Dataset")
    st.markdown(
        "**Movie Industry** by Daniel Grijalvas (data scraped from IMDb) - "
        "[Kaggle link](https://www.kaggle.com/datasets/danielgrijalvas/movies)")
    st.write(
        f"**Each row is one movie** released between {df['year'].min()} and "
        f"{df['year'].max()}. The original file has **{raw_df.shape[0]} movies**. "
        "Movies with a missing budget or gross were removed, because their success "
        f"cannot be calculated. **{df.shape[0]} movies** remain.")

    st.subheader("Data preview")
    st.dataframe(df.head(10))

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Shape (rows, columns):**", df.shape)
        st.write("**Data types:**")
        st.dataframe(df.dtypes.astype(str).rename("type"))
    with col2:
        st.write("**Summary statistics:**")
        st.dataframe(df.describe().round(2))

    st.subheader("Target and predictive variables")
    st.markdown(
        "- **Target:** `success` → **Hit** if gross ≥ 2 × budget, otherwise **Flop**. "
        "A movie usually needs about twice its budget to also cover marketing costs "
        "and the cinemas' share of ticket sales.\n"
        "- **Predictive variables (6):** numeric → `budget`, `runtime`, `year`; "
        "categorical → `genre`, `rating` (age rating), `country`.\n"
        "- **Not used as predictors:** `gross`, `score` and `votes` are only known "
        "**after** the release (using them would be data leakage; `gross` is also used "
        "to build the target). `name`, `released`, `director`, `writer`, `star` and "
        "`company` have too many unique values to learn general rules from.\n"
        "- Note: `budget` appears in the target formula, but it is known before the "
        "release, while `gross` is not. The model must learn which budgets lead to "
        "high earnings - the target cannot be calculated from the predictors alone.")

    st.subheader("Class distribution of the target")
    counts = df["success"].value_counts()
    col3, col4 = st.columns(2)
    with col3:
        st.dataframe(counts)
    with col4:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(counts.index, counts.values, color=["#d9534f", "#5cb85c"])
        ax.set_title("Number of Hit and Flop movies")
        ax.set_xlabel("Class")
        ax.set_ylabel("Number of movies")
        st.pyplot(fig)
    st.write(
        f"Flop: {counts['Flop']} movies ({counts['Flop'] / len(df):.0%}), "
        f"Hit: {counts['Hit']} movies ({counts['Hit'] / len(df):.0%}). "
        "The classes are almost balanced, so accuracy is a meaningful measure here.")

# ================================================================
# TAB 2 - VISUALIZATION
# ================================================================
with tab2:
    st.header("Data Visualization")
    palette = {"Flop": "#d9534f", "Hit": "#5cb85c"}

    # ---- Chart 1: Histogram ----
    st.subheader("1. Histogram - distribution of a numeric variable")
    col1, col2 = st.columns([2, 1])
    with col1:
        hist_var = st.selectbox("Choose a variable:", NUM_COLS, key="hist")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(data=df, x=hist_var, hue="success", bins=40,
                     palette=palette, ax=ax)
        ax.set_title(f"Distribution of {hist_var} by class")
        ax.set_xlabel(hist_var)
        ax.set_ylabel("Number of movies")
        st.pyplot(fig)
    with col2:
        st.markdown("**What does it show?**")
        st.write(
            "**budget** is strongly right-skewed: most movies cost less than "
            "50 million dollars, a few blockbusters cost over 200 million. "
            "**runtime** is centred around 105 minutes with a long tail of very long "
            "movies. **year** shows that more recent movies are more often Hit. "
            "The Hit and Flop distributions overlap a lot, so no single variable "
            "can separate the classes alone.")

    # ---- Chart 2: Box plot ----
    st.subheader("2. Box plot - budget compared across the classes")
    col1, col2 = st.columns([2, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x="success", y="budget", hue="success",
                    palette=palette, order=["Flop", "Hit"], legend=False, ax=ax)
        ax.set_yscale("log")
        ax.set_title("Budget of Flop and Hit movies (log scale)")
        ax.set_xlabel("Class")
        ax.set_ylabel("Budget in USD (log scale)")
        st.pyplot(fig)
    with col2:
        st.markdown("**What does it show?**")
        st.write(
            "A log scale is used because budgets range from a few thousand to "
            "hundreds of millions of dollars. Hit movies have a slightly higher "
            "median budget (23M vs 20M USD). Both classes contain many outliers "
            "(very cheap and very expensive movies). A big budget helps a little, "
            "but it does not guarantee success.")

    # ---- Chart 3: Scatter plot ----
    st.subheader("3. Scatter plot - budget vs. runtime coloured by class")
    col1, col2 = st.columns([2, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(data=df, x="budget", y="runtime", hue="success",
                        palette=palette, alpha=0.4, s=15, ax=ax)
        ax.set_xscale("log")
        ax.set_title("Budget vs. runtime")
        ax.set_xlabel("Budget in USD (log scale)")
        ax.set_ylabel("Runtime (minutes)")
        st.pyplot(fig)
    with col2:
        st.markdown("**What does it show?**")
        st.write(
            "Movies with higher budgets tend to be longer (correlation ≈ 0.32). "
            "Hit and Flop points are mixed everywhere, which means the problem is "
            "hard and we should not expect a very high accuracy. The model has to "
            "combine several variables to find patterns.")

    # ---- Chart 4: Hit rate by genre ----
    st.subheader("4. Bar chart - share of Hit movies by genre")
    col1, col2 = st.columns([2, 1])
    with col1:
        hit_rate = (model_df.groupby("genre")["success"]
                    .apply(lambda s: (s == "Hit").mean()).sort_values())
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(hit_rate.index, hit_rate.values, color="#5b8def")
        ax.axvline(0.5, color="grey", linestyle="--")
        ax.set_title("Share of Hit movies by genre")
        ax.set_xlabel("Share of Hit movies")
        ax.set_ylabel("Genre")
        st.pyplot(fig)
    with col2:
        st.markdown("**What does it show?**")
        st.write(
            "Genre clearly matters: about two thirds of **Horror** and **Animation** "
            "movies are Hits (horror movies are cheap to make, animation reaches "
            "families). **Crime** and **Biography** movies are Flops more often. "
            "So genre should be a useful predictor.")

# ================================================================
# TAB 3 - PRE-PROCESSING
# ================================================================
with tab3:
    st.header("Data Pre-processing")
    st.info(
        "The techniques are **demonstrated on the whole dataset** here to explain the "
        "data. For the model (Tab 5), imputation and encoding are fitted on the "
        "**training set only** inside a scikit-learn Pipeline to avoid data leakage.")

    # ---- Technique 1: Missing values ----
    st.subheader("Technique 1 - Missing value detection and imputation")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Before:** missing values per predictor")
        missing_before = df[FEATURES].isna().sum().rename("missing")
        st.dataframe(missing_before)
    with col2:
        demo = df[FEATURES].copy()
        for c in NUM_COLS:
            demo[c] = demo[c].fillna(demo[c].median())
        for c in CAT_COLS:
            demo[c] = demo[c].fillna(demo[c].mode()[0])
        st.write("**After:** missing values per predictor")
        st.dataframe(demo.isna().sum().rename("missing"))
    st.write(
        "Only a few values are missing (age rating, runtime, country). Numeric "
        "columns are filled with the **median** because budget and runtime are skewed "
        "and the median is not affected by outliers. Categorical columns are filled "
        "with the **most frequent value (mode)**. In the model this is done with "
        "`SimpleImputer`, which learns the median/mode from the training set only.")

    # ---- Technique 2: Grouping rare categories ----
    st.subheader("Technique 2 - Grouping rare categories")
    choice = st.selectbox("Choose a categorical variable:", CAT_COLS)
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Before:** {df[choice].nunique()} categories")
        st.dataframe(df[choice].value_counts(dropna=False))
    with col2:
        st.write(f"**After:** {model_df[choice].nunique()} categories")
        st.dataframe(model_df[choice].value_counts(dropna=False))
    st.write(
        "Some categories have only 1-20 movies (e.g. Western, Musical, TV-MA, small "
        "countries). The model cannot learn reliable rules from so few examples, so "
        "they are put into an **'Other'** group. 'Not Rated', 'Unrated', 'NC-17' and "
        "similar rare age ratings become 'Other/Unrated'. The groups are **fixed lists "
        "chosen in advance**, so no statistics are learned from the test set.")

    # ---- Technique 3: Encoding ----
    st.subheader("Technique 3 - One-hot encoding of categorical variables")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Before:** text categories")
        st.dataframe(model_df[["name", "genre"]].head(5))
    with col2:
        st.write("**After:** one 0/1 column per genre")
        encoded = pd.get_dummies(model_df["genre"], prefix="genre", dtype=int)
        st.dataframe(pd.concat([model_df["name"], encoded], axis=1).head(5))
    st.write(
        "Machine learning models need numbers, not text. One-hot encoding creates a "
        "0/1 column for each category. In the model, `OneHotEncoder` learns the list "
        "of categories from the training set, and `handle_unknown='ignore'` prevents "
        "errors for categories it has never seen.")

    # ---- Technique 4: Correlation ----
    st.subheader("Technique 4 - Correlation analysis (heatmap)")
    col1, col2 = st.columns([2, 1])
    with col1:
        corr = df[["budget", "runtime", "year", "score", "votes", "gross"]].corr()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    vmin=-1, vmax=1, ax=ax)
        ax.set_title("Correlation between numeric variables")
        st.pyplot(fig)
    with col2:
        st.write(
            "The strongest pair is **budget–gross (0.74)**: expensive movies earn more "
            "in absolute terms, but they also need to earn more to be a Hit. "
            "**votes** is strongly related to gross (0.61) and score, which confirms "
            "that these are after-release variables and must not be used. "
            "Among our predictors, the correlations are weak to moderate "
            "(budget–runtime 0.32, budget–year 0.33), so there are **no redundant "
            "predictors** and all three numeric variables are kept.")

    # ---- Scale check ----
    st.subheader("Scale check - is normalization needed?")
    st.dataframe(df[NUM_COLS].describe().loc[["min", "max", "mean", "std"]].round(1))
    st.write(
        "The scales are very different: budget goes from thousands to hundreds of "
        "millions, runtime from 63 to 271 minutes and year from 1980 to 2020. "
        "This would be a problem for **kNN**, because it is based on distances and "
        "budget would dominate. However, I use **Random Forest**, which splits on one "
        "variable at a time with thresholds, so the scale does not matter. "
        "**Decision: no normalization is applied.**")

# ================================================================
# TAB 4 - FEATURE IMPORTANCE
# ================================================================
with tab4:
    st.header("Feature Importance & Selection")
    st.write(
        "Two techniques are used, both computed on the **training set only**: "
        "(1) **Random Forest feature importance**, because it works with both numeric "
        "and (encoded) categorical variables, and (2) **correlation coefficient "
        "analysis** for the numeric predictors.")

    # ---- Random Forest importance ----
    st.subheader("1. Random Forest feature importance")
    rf = model.named_steps["classifier"]
    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    imp = pd.Series(rf.feature_importances_, index=feature_names)

    # Sum the one-hot columns back to their original variable
    def original_name(name):
        name = name.split("__", 1)[1]
        for c in CAT_COLS:
            if name.startswith(c + "_"):
                return c
        return name

    imp_grouped = imp.groupby(original_name).sum().sort_values(ascending=False)
    imp_table = imp_grouped.rename("importance").to_frame()
    imp_table["importance"] = imp_table["importance"].round(3)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.dataframe(imp_table)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.barh(imp_grouped.index[::-1], imp_grouped.values[::-1], color="#5b8def")
        ax.set_title("Random Forest importance (per variable)")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Variable")
        st.pyplot(fig)

    with st.expander("Show importance of every one-hot column"):
        st.dataframe(imp.sort_values(ascending=False).round(3).rename("importance"))

    # ---- Correlation with the target ----
    st.subheader("2. Correlation of numeric predictors with the target")
    train_data = X_train[NUM_COLS].copy()
    train_data["is_hit"] = (y_train == "Hit").astype(int)
    corr_target = (train_data.corr()["is_hit"].drop("is_hit")
                   .sort_values(key=abs, ascending=False))
    col1, col2 = st.columns([1, 2])
    with col1:
        st.dataframe(corr_target.round(3).rename("correlation with Hit"))
    with col2:
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.barh(corr_target.index[::-1], corr_target.values[::-1], color="#f0ad4e")
        ax.set_title("Correlation with the target (1 = Hit, 0 = Flop)")
        ax.set_xlabel("Correlation coefficient")
        st.pyplot(fig)

    st.subheader("Interpretation")
    st.write(
        f"According to Random Forest, **{imp_grouped.index[0]}** and "
        f"**{imp_grouped.index[1]}** are the most important variables, and "
        f"**{imp_grouped.index[-1]}** is the least important. "
        "This makes sense: the box plot showed that Hit movies have somewhat higher "
        "budgets, and the histogram showed that newer movies are Hits more often. "
        "Genre has a clear effect too (Horror and Animation are often Hits). "
        "The correlation analysis agrees: budget and year have a small positive "
        "relationship with being a Hit, runtime almost none. **Comparison:** runtime "
        "still gets a medium Random Forest importance, because Random Forest can use "
        "non-linear effects (e.g. very short or very long movies), and this type of "
        "importance tends to favour numeric variables with many different values. "
        "Age rating and country are the least useful. All correlations are "
        "weak, which explains why the model accuracy is moderate - box office success "
        "also depends on things not in the data (story, marketing, competition).")

# ================================================================
# TAB 5 - CLASSIFICATION MODEL
# ================================================================
with tab5:
    st.header("Classification Model")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("How the model was built")
        st.markdown(
            "1. **Train/test split:** 80% training, 20% test, `random_state=42`, "
            "`stratify=y` (both sets keep the same Hit/Flop ratio).\n"
            "2. **Pipeline (no data leakage):** all steps are fitted on the training "
            "set only and then applied unchanged to the test set and to the user's "
            "input in Tab 6:\n"
            "   - numeric columns → `SimpleImputer(median)`\n"
            "   - categorical columns → `SimpleImputer(most_frequent)` + "
            "`OneHotEncoder(handle_unknown='ignore')`\n"
            "   - **no scaling** (see the scale check in Tab 3)\n"
            "3. **Classifier:** `RandomForestClassifier(n_estimators=300, "
            "max_depth=10, min_samples_leaf=5, random_state=42)`")

        st.subheader("Why Random Forest?")
        st.write(
            "The data contains both numeric and categorical variables with very "
            "different scales and many outliers. Random Forest handles this well "
            "without normalization, it can capture non-linear relationships "
            "(e.g. a genre that works well only with low budgets), and it provides "
            "feature importances (Tab 4). `max_depth` and `min_samples_leaf` limit "
            "the tree size so that the model does not memorize the training data.")

        st.subheader("Confusion matrix (test set)")
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Flop", "Hit"], yticklabels=["Flop", "Hit"], ax=ax)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title("Confusion matrix")
        st.pyplot(fig)

    with col2:
        st.subheader("Results")
        st.metric("Accuracy (test set)", f"{accuracy:.1%}")
        st.metric("Error rate", f"{error_rate:.1%}")
        st.metric("Accuracy (training set)", f"{train_accuracy:.1%}")
        st.write(
            "The model is clearly better than guessing (always predicting 'Flop' "
            f"would give {(y_test == 'Flop').mean():.1%}). The training accuracy is "
            "a bit higher than the test accuracy, which shows some overfitting, but "
            "it is limited. The moderate accuracy is honest: predicting box office "
            "success before release is a hard problem.")

# ================================================================
# TAB 6 - PREDICTION
# ================================================================
with tab6:
    st.header("Make a Prediction")
    col1, col2 = st.columns([2, 1])
    with col1:
        with st.form("prediction_form"):
            st.write("Enter the details of a movie that has not been released yet:")
            budget = st.number_input("Budget (USD)", min_value=10_000,
                                     max_value=400_000_000, value=20_000_000,
                                     step=1_000_000)
            runtime = st.slider("Runtime (minutes)", 60, 240, 105)
            year = st.slider("Release year", 1980, 2030, 2025)
            genre = st.selectbox("Genre", MAIN_GENRES + ["Other"])
            rating = st.selectbox("Age rating", MAIN_RATINGS + ["Other/Unrated"])
            country = st.selectbox("Country", MAIN_COUNTRIES + ["Other"])
            submitted = st.form_submit_button("Predict 🎬")

        if submitted:
            user_input = pd.DataFrame([{
                "budget": budget, "runtime": runtime, "year": year,
                "genre": genre, "rating": rating, "country": country}])
            # Same Pipeline -> the input is processed exactly like the training data
            prediction = model.predict(user_input)[0]
            probs = model.predict_proba(user_input)[0]
            prob_table = pd.Series(probs, index=model.classes_)

            if prediction == "Hit":
                st.success(f"Prediction: **HIT** 🎉 (probability {prob_table['Hit']:.0%})")
            else:
                st.error(f"Prediction: **FLOP** 📉 (probability {prob_table['Flop']:.0%})")

            fig, ax = plt.subplots(figsize=(5, 2))
            ax.barh(prob_table.index, prob_table.values,
                    color=["#d9534f", "#5cb85c"])
            ax.set_xlim(0, 1)
            ax.set_title("Class probabilities")
            ax.set_xlabel("Probability")
            st.pyplot(fig)
            if year > 2020:
                st.caption("Note: the training data ends in 2020, so predictions "
                           "for later years are an extrapolation.")
    with col2:
        st.subheader("How reliable is it?")
        st.metric("Model accuracy", f"{accuracy:.1%}")
        st.metric("Error rate", f"{error_rate:.1%}")
        st.write(
            f"About {error_rate:.0%} of the test movies were classified wrongly, "
            "so the prediction should be seen as a first risk estimate, not a "
            "guarantee.")
