import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from keras.models import Sequential
from keras.layers import Input, SimpleRNN, LSTM, Dense, Bidirectional
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import csv

print("=" * 60)
print("ЗАДАНИЕ 1. Базовая реализация SimpleRNN")
print("=" * 60)

# Функция генерации синтетического временного ряда
def generate_time_series(n_steps):
    """Генерирует один временной ряд как сумму двух синусоид."""
    freq1, freq2, offset1, offset2 = np.random.rand(4)  # случайные параметры
    time = np.linspace(0, 1, n_steps, endpoint=False)   # временная ось от 0 до 1
    series = (0.5 * np.sin((time - offset1) * (freq1 * 10)) +
              0.3 * np.sin((time - offset2) * (freq2 * 10)))
    return series

# Параметры модели
n_steps = 20      # количество временных шагов во входной последовательности
n_neurons = 50    # количество нейронов в рекуррентном слое
epochs = 20       # количество эпох обучения
n_samples = 1000  # количество временных рядов для обучения

# Генерируем набор данных: каждый ряд длиной n_steps + 1
raw_series = np.array([generate_time_series(n_steps + 1) for _ in range(n_samples)])

# Нормализация данных в диапазон [0, 1]
scaler_task1 = MinMaxScaler()
raw_series_scaled = scaler_task1.fit_transform(raw_series.reshape(-1, 1)).reshape(n_samples, -1)

# Формируем входные (X) и целевые (y) данные
# X — первые n_steps значений, y — следующий шаг (предсказываемое значение)
X_task1 = raw_series_scaled[:, :n_steps].reshape(n_samples, n_steps, 1)
y_task1 = raw_series_scaled[:, n_steps].reshape(-1, 1)

# Строим модель SimpleRNN
# Функция активации изменена с relu на tanh
model_task1 = Sequential([
    Input(shape=(n_steps, 1)),                                  # входной слой задаёт форму данных
    SimpleRNN(units=n_neurons, activation='tanh'),              # рекуррентный слой
    Dense(1)                                                    # выходной слой — предсказывает одно значение
])

# Компиляция модели: оптимизатор Adam, функция потерь MSE
model_task1.compile(optimizer='adam', loss='mse')

print(f"\nПараметры: n_steps={n_steps}, n_neurons={n_neurons}, epochs={epochs}")
print("Обучение модели SimpleRNN (активация: tanh)...")

# Обучение модели
model_task1.fit(X_task1, y_task1, epochs=epochs, batch_size=32, verbose=0)

# Предсказание на одном тестовом ряде
test_X_task1 = raw_series_scaled[0, :n_steps].reshape(1, n_steps, 1)
y_pred_task1 = model_task1.predict(test_X_task1, verbose=0)

# Обратная трансформация для получения значения в исходном масштабе
y_pred_original = scaler_task1.inverse_transform(y_pred_task1.reshape(-1, 1))
y_true_original = scaler_task1.inverse_transform([[raw_series_scaled[0, n_steps]]])

print(f"Предсказанное следующее значение: {y_pred_original[0, 0]:.4f}")
print(f"Истинное следующее значение:      {y_true_original[0, 0]:.4f}")

print("\n" + "=" * 60)
print("ЗАДАНИЕ 2. Улучшение модели — SimpleRNN заменяем на LSTM")
print("=" * 60)

# Используем те же данные
# Строим модель с LSTM вместо SimpleRNN
# Также добавлен дополнительный Dense слой перед выходным
model_task2 = Sequential([
    Input(shape=(n_steps, 1)),                         # входной слой задаёт форму данных
    LSTM(units=n_neurons, activation='tanh'),          # LSTM слой
    Dense(32, activation='relu'),                      # дополнительный Dense слой для улучшения
    Dense(1)                                           # выходной слой
])

model_task2.compile(optimizer='adam', loss='mse')

print("Обучение модели LSTM + дополнительный Dense слой...")
model_task2.fit(X_task1, y_task1, epochs=epochs, batch_size=32, verbose=0)

# Предсказание на том же тестовом примере
y_pred_task2 = model_task2.predict(test_X_task1, verbose=0)
y_pred_task2_original = scaler_task1.inverse_transform(y_pred_task2.reshape(-1, 1))

print(f"Предсказанное следующее значение (LSTM): {y_pred_task2_original[0, 0]:.4f}")
print(f"Истинное следующее значение:             {y_true_original[0, 0]:.4f}")

print("\n" + "=" * 60)
print("ЗАДАНИЕ 3. Работа с реальными данными (CSV)")
print("=" * 60)

# --- Создаём CSV файл с синтетическими данными временного ряда ---
# Имитируем «реальные» данные: температура по дням с шумом

csv_filename = "time_series_data.csv"

# Генерируем данные: 200 точек — синусоида + случайный шум
n_csv_points = 200
time_axis = np.linspace(0, 4 * np.pi, n_csv_points)
temperature = 20 + 10 * np.sin(time_axis) + np.random.randn(n_csv_points) * 1.5

# Записываем в CSV
with open(csv_filename, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['day', 'temperature'])  # заголовок
    for i, temp in enumerate(temperature):
        writer.writerow([i + 1, round(temp, 2)])

print(f"CSV файл '{csv_filename}' создан ({n_csv_points} строк).")

# --- Загружаем и нормализуем данные из CSV ---
values = []
with open(csv_filename, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        values.append(float(row['temperature']))

values = np.array(values).reshape(-1, 1)

# Нормализация
scaler_task3 = MinMaxScaler()
values_scaled = scaler_task3.fit_transform(values)

# --- Формируем последовательности для обучения ---
n_steps_csv = 10  # длина входной последовательности

X_csv, y_csv = [], []
for i in range(len(values_scaled) - n_steps_csv):
    X_csv.append(values_scaled[i:i + n_steps_csv, 0])
    y_csv.append(values_scaled[i + n_steps_csv, 0])

X_csv = np.array(X_csv).reshape(-1, n_steps_csv, 1)
y_csv = np.array(y_csv)

# Разбиваем на обучающую и тестовую выборки (80% / 20%)
split = int(len(X_csv) * 0.8)
X_train_csv, X_test_csv = X_csv[:split], X_csv[split:]
y_train_csv, y_test_csv = y_csv[:split], y_csv[split:]

print(f"Обучающая выборка: {len(X_train_csv)} образцов")
print(f"Тестовая выборка:  {len(X_test_csv)} образцов")

# --- Строим и обучаем модель RNN на реальных данных ---
# Используем LSTM как более мощную модель
model_task3 = Sequential([
    Input(shape=(n_steps_csv, 1)),          # входной слой задаёт форму данных
    LSTM(units=32, activation='tanh'),
    Dense(1)
])

model_task3.compile(optimizer='adam', loss='mse')

print("Обучение LSTM на данных из CSV...")
model_task3.fit(X_train_csv, y_train_csv, epochs=30, batch_size=16, verbose=0)

# --- Оцениваем качество модели (MSE, MAE, RMSE) ---
y_pred_csv_scaled = model_task3.predict(X_test_csv, verbose=0)

# Обратная трансформация предсказаний и истинных значений
y_pred_csv = scaler_task3.inverse_transform(y_pred_csv_scaled.reshape(-1, 1)).flatten()
y_true_csv = scaler_task3.inverse_transform(y_test_csv.reshape(-1, 1)).flatten()

mse  = mean_squared_error(y_true_csv, y_pred_csv)
mae  = mean_absolute_error(y_true_csv, y_pred_csv)
rmse = np.sqrt(mse)

print(f"\nМетрики качества на тестовой выборке:")
print(f"  MSE  = {mse:.4f}")
print(f"  MAE  = {mae:.4f}")
print(f"  RMSE = {rmse:.4f}")

# Выводим несколько предсказаний vs истинных значений
print("\nПример предсказаний (первые 5):")
print(f"  {'Истинное':>10}  {'Предсказано':>12}")
for i in range(5):
    print(f"  {y_true_csv[i]:>10.2f}  {y_pred_csv[i]:>12.2f}")

print("\n" + "=" * 60)
print("ЗАДАНИЕ 4. Двунаправленный RNN (Bidirectional LSTM)")
print("=" * 60)

# Используем те же данные 
# Строим двунаправленную модель
# Bidirectional обрабатывает последовательность в обоих направлениях
model_task4 = Sequential([
    Input(shape=(n_steps, 1)),                                           # входной слой задаёт форму данных
    Bidirectional(LSTM(units=n_neurons, activation='tanh')),             # двунаправленный LSTM
    Dense(1)
])

model_task4.compile(optimizer='adam', loss='mse')

print("Обучение Bidirectional LSTM...")
model_task4.fit(X_task1, y_task1, epochs=epochs, batch_size=32, verbose=0)

# Предсказание на том же тестовом примере для сравнения
y_pred_task4 = model_task4.predict(test_X_task1, verbose=0)
y_pred_task4_original = scaler_task1.inverse_transform(y_pred_task4.reshape(-1, 1))

print(f"Предсказанное следующее значение (Bidirectional LSTM): {y_pred_task4_original[0, 0]:.4f}")
print(f"Истинное следующее значение:                           {y_true_original[0, 0]:.4f}")

# Эксперимент с return_sequences=True в Bidirectional
# При return_sequences=True слой возвращает выходы для каждого временного шага
# Для этого нужен ещё один рекуррентный слой или Flatten после него
model_task4_seq = Sequential([
    Input(shape=(n_steps, 1)),                                                    # входной слой задаёт форму данных
    Bidirectional(LSTM(units=32, activation='tanh', return_sequences=True)),      # возвращает последовательность
    LSTM(units=16, activation='tanh'),                                            # второй LSTM обрабатывает последовательность
    Dense(1)
])

model_task4_seq.compile(optimizer='adam', loss='mse')

print("\nОбучение двухслойного Bidirectional LSTM (return_sequences=True)...")
model_task4_seq.fit(X_task1, y_task1, epochs=epochs, batch_size=32, verbose=0)

y_pred_seq = model_task4_seq.predict(test_X_task1, verbose=0)
y_pred_seq_original = scaler_task1.inverse_transform(y_pred_seq.reshape(-1, 1))

print(f"Предсказанное (Bidirectional + LSTM, return_sequences): {y_pred_seq_original[0, 0]:.4f}")
print(f"Истинное следующее значение:                            {y_true_original[0, 0]:.4f}")

print("\n" + "=" * 60)
print("ИТОГОВОЕ СРАВНЕНИЕ МОДЕЛЕЙ")
print("=" * 60)

# Вычисляем ошибку для каждой модели на тестовом примере
true_val = y_true_original[0, 0]

results = [
    ("SimpleRNN (tanh)",                 y_pred_original[0, 0]),
    ("LSTM + Dense",                     y_pred_task2_original[0, 0]),
    ("Bidirectional LSTM",               y_pred_task4_original[0, 0]),
    ("Bidirectional + LSTM (sequences)", y_pred_seq_original[0, 0]),
]

print(f"{'Модель':<40} {'Предсказано':>12} {'|Ошибка|':>10}")
print("-" * 65)
for name, pred in results:
    error = abs(pred - true_val)
    print(f"{name:<40} {pred:>12.4f} {error:>10.4f}")
print(f"\nИстинное значение: {true_val:.4f}")

# Удаляем временный CSV файл
if os.path.exists(csv_filename):
    os.remove(csv_filename)
    print(f"\nВременный файл '{csv_filename}' удалён.")
