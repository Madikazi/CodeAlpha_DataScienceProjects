"""
╔══════════════════════════════════════════════════════════════╗
║       CodeAlpha Data Science Internship — Tasks 1, 2 & 4    ║
╚══════════════════════════════════════════════════════════════╝

TASK 1: Iris Flower Classification
TASK 2: Unemployment Analysis with Python
TASK 4: Sales Prediction using Python

Author : CodeAlpha Intern
Dataset: Iris.csv | Unemployment_in_India.csv | Advertising.csv
"""

# ──────────────────────────────────────────────────────────────
# IMPORTS
# ──────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, mean_absolute_error,
                             mean_squared_error, r2_score)

# ══════════════════════════════════════════════════════════════
# TASK 1: IRIS FLOWER CLASSIFICATION
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("TASK 1: IRIS FLOWER CLASSIFICATION")
print("="*60)

df_iris = pd.read_csv('Iris.csv')
df_iris.drop(columns=['Id'], inplace=True)
features_iris = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
palette = {'Iris-setosa': '#4C72B0', 'Iris-versicolor': '#55A868', 'Iris-virginica': '#C44E52'}

print(f"Dataset: {df_iris.shape[0]} samples, {df_iris['Species'].nunique()} classes")
print(df_iris['Species'].value_counts().to_string())
print(f"\nNull values: {df_iris.isnull().sum().sum()}")
print("\nBasic statistics:")
print(df_iris.describe().round(2))

# — EDA Plot —
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle('Task 1 – Iris EDA', fontsize=16, fontweight='bold')
combos = [('SepalLengthCm','SepalWidthCm'),('PetalLengthCm','PetalWidthCm'),('SepalLengthCm','PetalLengthCm')]
for ax, (x, y) in zip(axes[0], combos):
    for sp, col in palette.items():
        sub = df_iris[df_iris['Species'] == sp]
        ax.scatter(sub[x], sub[y], c=col, label=sp.replace('Iris-',''), alpha=0.7, edgecolors='white', s=50)
    ax.set_xlabel(x.replace('Cm',''));  ax.set_ylabel(y.replace('Cm',''));  ax.legend(fontsize=8)
for ax, feat in zip(axes[1], features_iris[:3]):
    for sp, col in palette.items():
        df_iris[df_iris['Species']==sp][feat].hist(ax=ax, alpha=0.6, color=col, label=sp.replace('Iris-',''), bins=15)
    ax.set_title(feat.replace('Cm','')); ax.legend(fontsize=8)
ax_hm = axes[1][2]
corr = df_iris[features_iris].corr()
im = ax_hm.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
labels = [f.replace('Cm','') for f in features_iris]
ax_hm.set_xticks(range(4)); ax_hm.set_yticks(range(4))
ax_hm.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
ax_hm.set_yticklabels(labels, fontsize=8)
for i in range(4):
    for j in range(4):
        ax_hm.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', va='center', fontsize=8)
plt.colorbar(im, ax=ax_hm, shrink=0.8); ax_hm.set_title('Feature Correlation')
plt.tight_layout(); plt.savefig('task1_iris_eda.png', dpi=150, bbox_inches='tight'); plt.close()

# — Modelling —
X_i = df_iris[features_iris]
le  = LabelEncoder()
y_i = le.fit_transform(df_iris['Species'])
X_tr, X_te, y_tr, y_te = train_test_split(X_i, y_i, test_size=0.2, random_state=42, stratify=y_i)
sc_i = StandardScaler()
X_tr_s = sc_i.fit_transform(X_tr); X_te_s = sc_i.transform(X_te)

models_iris = {
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Random Forest':        RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM (RBF kernel)':     SVC(kernel='rbf', C=10, gamma=0.1, random_state=42),
}
results_iris = {}
for name, mdl in models_iris.items():
    mdl.fit(X_tr_s, y_tr); p = mdl.predict(X_te_s)
    results_iris[name] = {'model': mdl, 'preds': p, 'acc': accuracy_score(y_te, p)}

best_i = max(results_iris, key=lambda k: results_iris[k]['acc'])
print(f"\nModel Accuracy:")
for n, r in results_iris.items(): print(f"  {n:<28}: {r['acc']*100:.2f}%")
print(f"\nBest: {best_i}")
print("\nClassification Report:")
print(classification_report(y_te, results_iris[best_i]['preds'], target_names=le.classes_))

# — Results plot —
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Task 1 – Model Evaluation', fontsize=15, fontweight='bold')
names_i = list(results_iris.keys())
bars = axes[0].bar([n.replace(' ','\n') for n in names_i],
                   [results_iris[n]['acc']*100 for n in names_i],
                   color=['#4C72B0','#55A868','#C44E52'], edgecolor='white')
for bar in bars: axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
                               f'{bar.get_height():.1f}%', ha='center', fontweight='bold')
axes[0].set_ylim(85, 105); axes[0].set_ylabel('Accuracy (%)'); axes[0].set_title('Model Accuracy')
cm_i = confusion_matrix(y_te, results_iris[best_i]['preds'])
sns.heatmap(cm_i, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=le.classes_, yticklabels=le.classes_)
axes[1].set_xlabel('Predicted'); axes[1].set_ylabel('Actual')
axes[1].set_title(f'Confusion Matrix ({best_i})')
axes[1].tick_params(axis='x', rotation=30)
rf_i = results_iris['Random Forest']['model']
axes[2].barh([f.replace('Cm','') for f in features_iris], rf_i.feature_importances_,
             color=['#4C72B0','#55A868','#C44E52','#8172B2'])
axes[2].set_xlabel('Importance'); axes[2].set_title('Feature Importance (RF)')
plt.tight_layout(); plt.savefig('task1_iris_results.png', dpi=150, bbox_inches='tight'); plt.close()
print("✅ Task 1 charts saved.")

# ══════════════════════════════════════════════════════════════
# TASK 2: UNEMPLOYMENT ANALYSIS
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("TASK 2: UNEMPLOYMENT ANALYSIS WITH PYTHON")
print("="*60)

df_unemp = pd.read_csv('Unemployment_in_India.csv')
df_unemp.columns = df_unemp.columns.str.strip()
df_unemp['Date'] = pd.to_datetime(df_unemp['Date'], dayfirst=True)
df_unemp.rename(columns={
    'Estimated Unemployment Rate (%)':       'Unemployment_Rate',
    'Estimated Employed':                    'Employed',
    'Estimated Labour Participation Rate (%)':'Labour_Participation'
}, inplace=True)
df_unemp.dropna(inplace=True)
covid_start = pd.Timestamp('2020-04-01')
df_unemp['Period'] = df_unemp['Date'].apply(
    lambda d: 'During/Post-COVID' if d >= covid_start else 'Pre-COVID')
df_unemp['Month'] = df_unemp['Date'].dt.month
df_unemp['Month_Year'] = df_unemp['Date'].dt.to_period('M')

print(f"Dataset: {len(df_unemp)} records | {df_unemp['Region'].nunique()} regions")
print(f"Period : {df_unemp['Date'].min().strftime('%b %Y')} → {df_unemp['Date'].max().strftime('%b %Y')}")
pre  = df_unemp[df_unemp['Period']=='Pre-COVID']['Unemployment_Rate'].mean()
post = df_unemp[df_unemp['Period']=='During/Post-COVID']['Unemployment_Rate'].mean()
print(f"\nPre-COVID avg unemployment   : {pre:.2f}%")
print(f"During/Post-COVID avg        : {post:.2f}%")
print(f"Increase                     : +{post-pre:.2f} pp ({(post-pre)/pre*100:.1f}%)")

national = df_unemp.groupby('Date')['Unemployment_Rate'].mean().reset_index()

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Task 2 – Unemployment Analysis in India', fontsize=16, fontweight='bold')

ax = axes[0, 0]
ax.plot(national['Date'], national['Unemployment_Rate'], color='#2166ac', linewidth=2)
ax.axvline(covid_start, color='red', linestyle='--', linewidth=1.5, label='COVID-19 (Apr 2020)')
ax.fill_between(national['Date'], national['Unemployment_Rate'],
                where=national['Date'] >= covid_start, alpha=0.15, color='red')
ax.set_title('National Average Unemployment Rate'); ax.set_ylabel('Rate (%)'); ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.tick_params(axis='x', rotation=45); ax.grid(alpha=0.3)

ax = axes[0, 1]
colors_unemp = {'Pre-COVID': '#4393c3', 'During/Post-COVID': '#d6604d'}
for i, (period, col) in enumerate(colors_unemp.items()):
    sub = df_unemp[df_unemp['Period'] == period]['Unemployment_Rate']
    ax.boxplot(sub, positions=[i], widths=0.4, patch_artist=True,
               boxprops=dict(facecolor=col, alpha=0.7),
               medianprops=dict(color='black', linewidth=2))
ax.set_xticks([0,1]); ax.set_xticklabels(['Pre-COVID','During/Post-COVID'])
ax.set_ylabel('Unemployment Rate (%)'); ax.set_title('Pre-COVID vs During/Post-COVID')
ax.grid(alpha=0.3, axis='y')

ax = axes[1, 0]
region_avg = df_unemp.groupby('Region')['Unemployment_Rate'].mean().sort_values(ascending=False).head(10)
region_avg.plot(kind='barh', ax=ax, color='#4393c3', edgecolor='white')
ax.axvline(df_unemp['Unemployment_Rate'].mean(), color='red', linestyle='--', label='National Avg')
ax.set_title('Top 10 Regions by Avg Unemployment'); ax.set_xlabel('Rate (%)'); ax.legend(); ax.grid(alpha=0.3, axis='x')

ax = axes[1, 1]
monthly = df_unemp.groupby('Month')['Unemployment_Rate'].mean()
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
ax.bar(month_names, monthly.values, color=plt.cm.RdYlGn_r(monthly.values / monthly.max()))
ax.axhline(monthly.mean(), color='navy', linestyle='--', label='Annual Avg')
ax.set_title('Monthly Seasonality'); ax.set_ylabel('Rate (%)'); ax.legend(); ax.grid(alpha=0.3, axis='y')

plt.tight_layout(); plt.savefig('task2_unemployment_analysis.png', dpi=150, bbox_inches='tight'); plt.close()

fig, ax = plt.subplots(figsize=(16, 8))
pivot = df_unemp.pivot_table(index='Region', columns='Month_Year',
                              values='Unemployment_Rate', aggfunc='mean')
pivot = pivot.reindex(pivot.mean(axis=1).sort_values(ascending=False).index).head(20)
sns.heatmap(pivot, cmap='RdYlGn_r', ax=ax, linewidths=0.3, cbar_kws={'label': 'Rate (%)'})
ax.set_title('Regional Unemployment Heatmap (Top 20 Regions)', fontsize=14, fontweight='bold')
ax.tick_params(axis='x', rotation=70, labelsize=7)
plt.tight_layout(); plt.savefig('task2_unemployment_heatmap.png', dpi=150, bbox_inches='tight'); plt.close()
print("✅ Task 2 charts saved.")

# ══════════════════════════════════════════════════════════════
# TASK 4: SALES PREDICTION
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("TASK 4: SALES PREDICTION USING PYTHON")
print("="*60)

df_sales = pd.read_csv('Advertising.csv')
df_sales.drop(columns=['Unnamed: 0'], inplace=True, errors='ignore')
features_s = ['TV', 'Radio', 'Newspaper']
print(f"Dataset: {df_sales.shape[0]} rows")
print(df_sales.describe().round(2))

X_s = df_sales[features_s]; y_s = df_sales['Sales']
X_str, X_ste, y_str, y_ste = train_test_split(X_s, y_s, test_size=0.2, random_state=42)
sc_s = StandardScaler()
X_str_s = sc_s.fit_transform(X_str); X_ste_s = sc_s.transform(X_ste)

models_sales = {
    'Linear Regression':  LinearRegression(),
    'Ridge Regression':   Ridge(alpha=1.0),
    'Random Forest':      RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting':  GradientBoostingRegressor(n_estimators=100, random_state=42),
}
results_sales = {}
for name, mdl in models_sales.items():
    mdl.fit(X_str_s, y_str); p = mdl.predict(X_ste_s)
    results_sales[name] = {'model': mdl, 'preds': p,
        'MAE': mean_absolute_error(y_ste, p),
        'RMSE': np.sqrt(mean_squared_error(y_ste, p)),
        'R2':  r2_score(y_ste, p)}

print(f"\n{'Model':<25} {'R²':>6}  {'MAE':>6}  {'RMSE':>6}")
print("-"*50)
for name, res in results_sales.items():
    print(f"{name:<25} {res['R2']:.4f}  {res['MAE']:.3f}   {res['RMSE']:.3f}")

best_s = max(results_sales, key=lambda k: results_sales[k]['R2'])
print(f"\nBest model: {best_s}  (R²={results_sales[best_s]['R2']:.4f})")

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle('Task 4 – Sales Prediction EDA', fontsize=16, fontweight='bold')
s_colors = ['#4C72B0','#55A868','#C44E52']
for ax, feat, col in zip(axes[0], features_s, s_colors):
    ax.scatter(df_sales[feat], df_sales['Sales'], alpha=0.5, color=col, edgecolors='white', s=40)
    m, b = np.polyfit(df_sales[feat], df_sales['Sales'], 1)
    xr = np.linspace(df_sales[feat].min(), df_sales[feat].max(), 100)
    ax.plot(xr, m*xr+b, 'k--', linewidth=1.5)
    r = df_sales[feat].corr(df_sales['Sales'])
    ax.set_xlabel(f'{feat} Budget'); ax.set_ylabel('Sales'); ax.set_title(f'{feat} vs Sales  r={r:.2f}'); ax.grid(alpha=0.3)
sns.heatmap(df_sales.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1][0], square=True)
axes[1][0].set_title('Correlation Matrix')
axes[1][1].hist(df_sales['Sales'], bins=25, color='#4C72B0', edgecolor='white', alpha=0.8)
axes[1][1].axvline(df_sales['Sales'].mean(), color='red', linestyle='--', label=f"Mean: {df_sales['Sales'].mean():.1f}")
axes[1][1].set_title('Sales Distribution'); axes[1][1].legend()
axes[1][2].pie(df_sales[features_s].sum(), labels=features_s, autopct='%1.1f%%',
               colors=s_colors, startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2))
axes[1][2].set_title('Budget Distribution')
plt.tight_layout(); plt.savefig('task4_sales_eda.png', dpi=150, bbox_inches='tight'); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Task 4 – Sales Model Evaluation', fontsize=15, fontweight='bold')
names_s = list(results_sales.keys())
bars = axes[0].bar([n.replace(' ','\n') for n in names_s],
                   [results_sales[n]['R2']*100 for n in names_s],
                   color=['#4C72B0','#55A868','#C44E52','#8172B2'], edgecolor='white')
for bar in bars: axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                               f'{bar.get_height():.1f}%', ha='center', fontsize=9, fontweight='bold')
axes[0].set_ylim(80, 103); axes[0].set_ylabel('R² (%)'); axes[0].set_title('R² Score Comparison')
best_res = results_sales[best_s]
axes[1].scatter(y_ste, best_res['preds'], alpha=0.6, color='#4C72B0', edgecolors='white')
mn, mx = min(y_ste.min(), best_res['preds'].min()), max(y_ste.max(), best_res['preds'].max())
axes[1].plot([mn,mx],[mn,mx],'r--', linewidth=1.5, label='Perfect')
axes[1].set_xlabel('Actual'); axes[1].set_ylabel('Predicted')
axes[1].set_title(f'Actual vs Predicted\n{best_s}'); axes[1].legend(); axes[1].grid(alpha=0.3)
residuals = y_ste - best_res['preds']
axes[2].scatter(best_res['preds'], residuals, alpha=0.6, color='#55A868', edgecolors='white')
axes[2].axhline(0, color='red', linestyle='--'); axes[2].set_xlabel('Predicted')
axes[2].set_ylabel('Residual'); axes[2].set_title('Residual Plot'); axes[2].grid(alpha=0.3)
plt.tight_layout(); plt.savefig('task4_sales_results.png', dpi=150, bbox_inches='tight'); plt.close()
print("✅ Task 4 charts saved.")

print("\n" + "="*60)
print("ALL TASKS COMPLETE")
print("="*60)
