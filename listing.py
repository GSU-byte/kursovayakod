import pandas as pd
import re
import pymorphy2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 1. Загрузка большого набора текстовых данных из файла
# Датасет содержит отзывы пользователей и бинарные метки классов (0 - негатив, 1 - позитив)
try:
    df = pd.read_csv('kinopoisk_reviews_dataset.csv', encoding='utf-8')
    # Удаление пустых значений, если они присутствуют в сырых данных
    df = df.dropna(subset=['text', 'label'])
except FileNotFoundError:
    print("Ошибка: Файл с датасетом не найден в директории скрипта.")
    exit()

# 2. Инициализация морфологического анализатора для русского языка
morph = pymorphy2.MorphAnalyzer()

# Список базовых стоп-слов для фильтрации шума
stop_words =['и', 'в', 'на', 'что', 'с', 'по', 'как', 'это', 'я', 'за', 'но', 'к', 'о', 'же']

# 3. Функция предварительной лингвистической обработки текста
def preprocess_text(text):
    # Удаление пунктуации, цифр и спецсимволов, приведение к нижнему регистру
    text = re.sub(r'[^\w\s]', '', str(text)).lower()
    
    # Токенизация (разбиение строки на отдельные слова)
    tokens = text.split()
    
    # Лемматизация и фильтрация стоп-слов
    lemmatized_tokens =[]
    for token in tokens:
        if token not in stop_words:
            # Получение нормальной (словарной) формы слова
            lemma = morph.parse(token)[0].normal_form
            lemmatized_tokens.append(lemma)
            
    # Сборка очищенных лемм обратно в единую строку
    return ' '.join(lemmatized_tokens)

# Применение функции предобработки ко всему корпусу текстов
print("Начат процесс очистки и лемматизации текстов...")
df['clean_text'] = df['text'].apply(preprocess_text)

# 4. Векторизация текста с применением статистической меры TF-IDF
print("Выполняется векторизация TF-IDF...")
vectorizer = TfidfVectorizer(max_features=10000) # Ограничение словаря самыми важными словами
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

# Разделение на обучающую (80%) и тестовую (20%) выборки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Инициализация и обучение математической модели логистической регрессии
print("Идет обучение модели...")
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

# Получение вероятностных предсказаний на тестовой выборке
y_pred = model.predict(X_test)

# 6. Расчет статистических метрик и оценка качества модели
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n=== Результаты оценки качества алгоритма ===")
print(f"Accuracy (Общая точность): {accuracy:.4f}")
print(f"Precision (Точность распознавания позитива): {precision:.4f}")
print(f"Recall (Полнота распознавания позитива): {recall:.4f}")
print(f"F1-Score (Гармоническое среднее): {f1:.4f}")

# Вычисление и вывод матрицы ошибок
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nМатрица ошибок (Confusion Matrix):")
print(conf_matrix)
