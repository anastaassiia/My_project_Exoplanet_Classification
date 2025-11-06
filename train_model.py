import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

print("Загрузка данных...")
df = pd.read_csv('ML_ready.csv')

# Анализ распределения классов
print("Распределение классов:")
class_distribution = df['label'].value_counts().sort_index()
print(class_distribution)

# Визуализация распределения классов
plt.figure(figsize=(10, 6))
class_distribution.plot(kind='bar')
plt.title('Распределение классов экзопланет')
plt.xlabel('Класс')
plt.ylabel('Количество')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('class_distribution.png')
plt.show()

# Разделение на признаки и целевую переменную
X = df.drop('label', axis=1)
y = df['label']

print(f"\nПризнаки: {X.shape}")
print(f"Целевая переменная: {y.shape}")

# Вычисление весов классов для борьбы с несбалансированностью
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y),
    y=y
)
class_weight_dict = dict(zip(np.unique(y), class_weights))
print(f"\nВеса классов: {class_weight_dict}")

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nОбучающая выборка: {X_train.shape}")
print(f"Тестовая выборка: {X_test.shape}")

# Создание и обучение модели Random Forest с учетом весов классов
print("\nОбучение Random Forest модели...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=15,
    class_weight=class_weight_dict,  # Учитываем несбалансированность
    min_samples_split=5,
    min_samples_leaf=2
)

model.fit(X_train, y_train)

# Предсказания
y_pred = model.predict(X_test)

# Оценка модели
accuracy = accuracy_score(y_test, y_pred)
print(f"\nТочность модели: {accuracy:.4f}")

print("\nОтчет классификации:")
print(classification_report(y_test, y_pred))

# Матрица ошибок
print("\nМатрица ошибок:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Визуализация матрицы ошибок
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Матрица ошибок')
plt.ylabel('Истинные значения')
plt.xlabel('Предсказанные значения')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

# Визуализация важности признаков
plt.figure(figsize=(12, 8))
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

sns.barplot(data=feature_importance, x='importance', y='feature')
plt.title('Важность признаков в модели Random Forest')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()

# Сохранение модели
joblib.dump(model, 'exoplanet_model.pkl')

# Сохранение списка признаков для использования в Streamlit
feature_names = list(X.columns)
joblib.dump(feature_names, 'feature_names.pkl')
