import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, make_scorer
import re

# Set random seed for reproducibility
np.random.seed(42)

# --- FEATURE ENGINEERING FUNCTIONS ---
def views_to_float(views_str):
    """Converts view string (e.g., '213M') to a float (213.0)."""
    if isinstance(views_str, str):
        views_str = views_str.upper().replace(',', '')
        if 'M' in views_str:
            return float(views_str.replace('M', ''))
        elif 'K' in views_str:
            return float(views_str.replace('K', '')) / 1000.0
    try:
        return float(views_str)
    except ValueError:
        return 0.0

def duration_to_min(time_str):
    """Converts MM:SS string (e.g., '36:50') to total minutes (36.83)."""
    try:
        parts = time_str.split(':')
        if len(parts) == 2:
            minutes = int(parts[0])
            seconds = int(parts[1])
            return minutes + seconds / 60.0
        elif len(parts) == 3: # HH:MM:SS
            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = int(parts[2])
            return hours * 60 + minutes + seconds / 60.0
        return 0.0
    except:
        return 0.0

def analyze_title(title):
    """Extracts features from the video title."""
    title_length = len(title)
    # Checks for large numbers or dollar amounts, indicating a high-stakes challenge
    has_num_hook = 1 if re.search(r'(\$\d{3,}|[1-9]\d{2,}\s|\d{3,}[,\.])', title, re.IGNORECASE) else 0
    caps_word_count = sum(1 for word in title.split() if len(word) > 2 and word.isupper())
    return title_length, has_num_hook, caps_word_count

# --- 1. REAL DATA COLLECTION (41 Samples) ---
raw_data = {
    'Video_Title': [
        'Lose 100 LBS, Win $250,000!', '$1 vs $500,000 Date', 'Beat Neymar, Win $500,000', 'I Survived 100 Hours In An Ancient Temple',
        'Would You Risk Drowning for $500,000?', 'I Survived The 5 Deadliest Places On Earth', 'Last to Leave Their Circle Wins $500,000',
        'I Spent 100 Hours Inside The Pyramids!', 'Every Minute One Person is Eliminated', '2,000 People Fight For $5,000,000',
        'Beat Ronaldo, Win $1,000,000', '$1 vs $500,000 Experiences!', '7 Days Exploring An Underground City', '100 Identical Twins Fight For $250,000',
        'Men Vs Women Survive In The Wilderness', '7 Days Stranded In A Cave', 'Survive 100 Days In Nuclear Bunker, Win $500,000', '50 YouTubers Fight For $1,000,000',
        'World\'s Deadliest Obstacle Course!', '$10,000 Every Day You Survive In The Wilderness', 'Protect The Yacht, Keep It!',
        'World\'s Fastest Man vs Robot!', '100 People Vs World\'s Biggest Trap!', '100 Kids Vs World\'s Strongest Man!',
        'Hi Me in 10 Years', 'Would You Risk Dying For $500,000', 'Survive 30 Days Chained To Your Ex, Win $250,000', '$1 vs $1,000,000,000 Nuclear Bunker!',
        'Survive 100 Days in Prison, Win $500,000', 'Survive 100 Days Trapped In A Private Jet, Keep It', 'World\'s Fastest Car vs Cheetah!',
        'I Survived 7 Days In An Abandoned City', 'Face Your Biggest Fear To Win $800,000', '$1 vs $250,000,000 Private Island!', 'Protect $500,000 Keep It!',
        'I Spent 7 Days In Solitary Confinement', 'Survive 100 Days Trapped, Win $500,000', '$10,000 Every Day You Survive In A Grocery Store',
        '$1 vs $10,000,000 Job!', 'I Spent 7 Days Buried Alive', '10 People Vs World\'s Deadliest Laser Maze For $250,000'
    ],
    'Views_Str': [
        '213M', '151M', '154M', '122M', '194M', '162M', '191M', '222M', '148M', '246M',
        '335M', '266M', '168M', '184M', '212M', '165M', '335M', '350M',
        '387M', '223M', '165M', '84M', '80M', '12M',
        '50M', '102M', '174M', '129M', '129M', '135M', '203M',
        '322M', '358M', '361M', '186M', '268M', '429M', '478M',
        '294M', '285M', '292M'
    ],
    'Duration_Str': [
        '36:50', '17:22', '27:00', '15:46',
        '25:46', '13:23', '38:38', '21:43',
        '34:46', '24:45', '22:45', '17:40', '20:35', '35:40',
        '31:48', '17:59', '32:21', '41:27', '28:25', '26:10', '15:08',
        '18:24', '30:43', '27:26', '3:14', '25:26', '27:38', '20:37',
        '39:36', '39:24', '20:37', '17:24', '22:03', '16:59', '15:34',
        '20:16', '27:39', '21:32', '15:39', '18:34', '25:59'
    ],
    'Time_Since_Upload_Days': [
        153, 153, 184, 184, 214, 245, 275, 275, 306, 
        347, 366, 394, 415, 429, 450, 471, 485, 536, 520, 535, 560, 
        9, 21, 12, 30, 30, 61, 
        93, 107, 135, 149, 
        640, 651, 674, 688, 702, 716, 730, 
        737, 744, 765
    ]
}

df = pd.DataFrame(raw_data)

# --- 2. FEATURE ENGINEERING & TRANSFORMATION ---
df['Views_Million'] = df['Views_Str'].apply(views_to_float)
df['Duration_Min'] = df['Duration_Str'].apply(duration_to_min)
title_features = df['Video_Title'].apply(lambda x: pd.Series(analyze_title(x), index=['Title_Length', 'Has_Num_Hook', 'Caps_Word_Count']))
df = pd.concat([df, title_features], axis=1)
df['Days_Since_Upload'] = df['Time_Since_Upload_Days']

# CRITICAL: Log Transform the Target Variable (y) for stability
df['Views_Log'] = np.log1p(df['Views_Million'])

# Define Features (X): Reverting to the set that generated the highest Max R2
X = df[['Duration_Min', 'Title_Length', 'Has_Num_Hook', 'Caps_Word_Count', 'Days_Since_Upload']]
y_log = df['Views_Log']


# --- 3. REVERTED & OPTIMIZED MODEL TRAINING & CROSS-VALIDATION ---

# Reverting Model to Random Forest for robustness
# Tweak: Increased min_samples_split to 7 to force simplicity (prevent overfitting)
optimized_model = RandomForestRegressor(
    n_estimators=100, 
    max_depth=5, 
    min_samples_split=7, # The key stability tweak
    random_state=42
)

# K-Fold Cross-Validation (5 Folds)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Calculate R2
r2_scores = cross_val_score(optimized_model, X, y_log, cv=kf, scoring='r2')

# Custom Scorer to calculate MAE in Millions of Views (reverses log transform)
def mean_absolute_error_exp(y_true_log, y_pred_log):
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    return mean_absolute_error(y_true, y_pred)

mae_scorer = make_scorer(mean_absolute_error_exp, greater_is_better=False)
mae_scores = cross_val_score(optimized_model, X, y_log, cv=kf, scoring=mae_scorer)


# --- 4. TRAIN FINAL MODEL FOR FEATURE IMPORTANCE ---
optimized_model.fit(X, y_log)
feature_importances = pd.Series(optimized_model.feature_importances_, index=X.columns).sort_values(ascending=False)


# --- 5. DESCRIPTIVE ANALYSES (VPD and Interaction Analysis - Unchanged Logic) ---

def get_duration_bucket(duration):
    if duration < 15:
        return 'Short (< 15 min)'
    elif 15 <= duration <= 30:
        return 'Medium (15 - 30 min)'
    else:
        return 'Long (> 30 min)'

df['Duration_Bucket'] = df['Duration_Min'].apply(get_duration_bucket)
df['Views_Per_Day'] = df.apply(
    lambda row: row['Views_Million'] / row['Days_Since_Upload'] if row['Days_Since_Upload'] > 0 else 0,
    axis=1
)

duration_performance = df.groupby('Duration_Bucket')['Views_Per_Day'].mean().sort_values(ascending=False).reset_index()
duration_performance.columns = ['Duration_Category', 'Average_VPD']

interaction_performance = df.groupby(['Duration_Bucket', 'Has_Num_Hook'])['Views_Million'].mean().reset_index()
interaction_performance.columns = ['Duration_Category', 'Has_Num_Hook', 'Average_Views_Million']
interaction_performance['Has_Num_Hook'] = interaction_performance['Has_Num_Hook'].map({1: 'Yes', 0: 'No'})


# --- 6. FORMATTED OUTPUT ---
print("--- FINAL ROBUST MODEL PERFORMANCE SUMMARY (Random Forest + Stability Tweaks) ---")
print("We reverted to the more stable Random Forest and simplified the features.")
print(f"Average R-Squared (R2) Score: {np.mean(r2_scores):.4f} (Max: {np.max(r2_scores):.4f})")
print(f"Average Mean Absolute Error (MAE): {-np.mean(mae_scores):.2f} Million Views")

print("\n--- FEATURE IMPORTANCE RANKING (Robust Random Forest Model) ---")
print(feature_importances.to_markdown(floatfmt=".4f"))

print("\n--- OPTIMAL DURATION ANALYSIS (Views Per Day) ---")
print(duration_performance.to_markdown(index=False, floatfmt=".4f"))

print("\n--- INTERACTION EFFECT ANALYSIS (Hook vs. Duration) ---")
print(interaction_performance.to_markdown(index=False, floatfmt=".2f"))