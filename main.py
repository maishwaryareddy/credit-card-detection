import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("creditcard.csv")
X = data.drop('Class', axis=1)
y = data['Class']
X[['Time', 'Amount']] = StandardScaler().fit_transform(X[['Time', 'Amount']])
pca = PCA()
X_pca = pca.fit_transform(X)
explained_variance = pca.explained_variance_ratio_.cumsum()
plt.plot(range(1, len(explained_variance) + 1), explained_variance)
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Scree Plot")
plt.grid(True)
plt.show()
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X)
df_2d = pd.DataFrame(X_2d, columns=['PC1', 'PC2'])
df_2d['Class'] = y.values
sns.scatterplot(x='PC1', y='PC2', hue='Class', data=df_2d, alpha=0.5, palette=['blue','red'])
plt.title('2D PCA Projection (PC1 vs PC2)')
plt.show()
pca_3d = PCA(n_components=3)
X_3d = pca_3d.fit_transform(X)
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_3d[:,0], X_3d[:,1], X_3d[:,2], c=y, alpha=0.5, cmap='coolwarm')
plt.title('3D PCA Projection of Transactions')
plt.show()
n_components = 10
pca_reduced = PCA(n_components=n_components)
X_reduced = pca_reduced.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_reduced, y, test_size=0.2, random_state=42, stratify=y)
clf = LogisticRegression(class_weight='balanced', max_iter=500)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:,1]
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
