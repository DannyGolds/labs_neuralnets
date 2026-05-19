import os
import numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow.keras.models import Model # type: ignore
from tensorflow.keras.layers import Input, Dense # type: ignore
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1. Генерация синтетических данных
def generate_data(n_samples, input_dim):
    X = np.random.rand(n_samples, input_dim)  # случайные данные
    return X

# 2. Настройка параметров
input_dim = 10          # размерность входных данных
encoding_dim = 2        # размерность латентного представления (ЛП)
n_samples = 1000        # количество образцов
noise_factor = 0.1      # уровень шума для шумоподавляющего автоэнкодера

# 3. Создание данных
X = generate_data(n_samples, input_dim)

# 4. Добавление шума (для обучения шумоподавляющего автоэнкодера)
X_noisy = X + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=X.shape)
X_noisy = np.clip(X_noisy, 0., 1.)  # ограничение значений в диапазоне [0, 1]

# 5. Разделение на обучающую и тестовую выборки
X_train, X_test, X_noisy_train, X_noisy_test = train_test_split(
    X, X_noisy, test_size=0.2, random_state=42
)

# 6. Построение модели автоэнкодера
# Входной слой
input_layer = Input(shape=(input_dim,))
# Кодировщик (энкодер)
encoded = Dense(encoding_dim, activation='relu')(input_layer)
# Декодировщик (декодер)
decoded = Dense(input_dim, activation='sigmoid')(encoded)
# Сборка модели
autoencoder = Model(input_layer, decoded)

# 7. Компиляция модели
autoencoder.compile(optimizer='adam', loss='mse')

# 8. Обучение модели
print("=== Часть 1: Обучение на синтетических данных ===")
history = autoencoder.fit(
    X_noisy_train, X_train,
    epochs=50,
    batch_size=32,
    shuffle=True,
    validation_data=(X_noisy_test, X_test)
)

# 9. Предсказание
# Отдельная модель энкодера для получения латентного представления
encoder = Model(input_layer, encoded)
encoded_output = encoder.predict(X_noisy_test)
decoded_output = autoencoder.predict(X_noisy_test)

# 10. Визуализация: оригинал vs восстановление (синтетические данные)
n = 10  # количество образцов для отображения
plt.figure(figsize=(20, 4))
for i in range(n):
    # Отображение исходных данных
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(X_test[i].reshape(1, -1), cmap='gray')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    if i == 0:
        ax.set_ylabel('Оригинал')

    # Отображение восстановленных данных
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_output[i].reshape(1, -1), cmap='gray')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    if i == 0:
        ax.set_ylabel('Восстановл.')
plt.suptitle('Часть 1: Синтетические данные — оригинал и восстановление')
plt.show()

# 11. Оценка модели
loss = autoencoder.evaluate(X_noisy_test, X_test, verbose=0)
print(f"Test loss (синтетические данные): {loss:.6f}")

# График потерь при обучении
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Потери (обучение)')
plt.plot(history.history['val_loss'], label='Потери (валидация)')
plt.xlabel('Эпоха')
plt.ylabel('MSE')
plt.title('Часть 1: Кривая обучения')
plt.legend()
plt.grid(True)
plt.show()

# Визуализация латентного пространства (2D)
plt.figure(figsize=(6, 5))
plt.scatter(encoded_output[:, 0], encoded_output[:, 1], s=10, alpha=0.6)
plt.xlabel('Латентная переменная 1')
plt.ylabel('Латентная переменная 2')
plt.title('Часть 1: Латентное пространство (ЛП)')
plt.grid(True)
plt.show()

print("\n=== Часть 2: Обучение на MNIST ===")

# Загрузка датасета MNIST
(x_train_mnist, y_train_mnist), (x_test_mnist, y_test_mnist) = \
    tf.keras.datasets.mnist.load_data()

# Нормализация пикселей в диапазон [0, 1] и выравнивание в вектор
x_train_mnist = x_train_mnist.astype('float32') / 255.0
x_test_mnist = x_test_mnist.astype('float32') / 255.0
x_train_flat = x_train_mnist.reshape(-1, 784)   # 28*28 = 784
x_test_flat = x_test_mnist.reshape(-1, 784)

# Добавление шума к изображениям
noise_factor_mnist = 0.3
x_train_noisy = x_train_flat + noise_factor_mnist * np.random.normal(
    loc=0.0, scale=1.0, size=x_train_flat.shape
)
x_test_noisy = x_test_flat + noise_factor_mnist * np.random.normal(
    loc=0.0, scale=1.0, size=x_test_flat.shape
)
x_train_noisy = np.clip(x_train_noisy, 0., 1.)
x_test_noisy = np.clip(x_test_noisy, 0., 1.)

# Параметры модели для MNIST
mnist_input_dim = 784
mnist_encoding_dim = 32  # размерность латентного представления

# Построение модели автоэнкодера для MNIST
mnist_input = Input(shape=(mnist_input_dim,))
# Энкодер: два слоя для лучшего сжатия
x = Dense(128, activation='relu')(mnist_input)
mnist_encoded = Dense(mnist_encoding_dim, activation='relu')(x)
# Декодер: два слоя для восстановления
x = Dense(128, activation='relu')(mnist_encoded)
mnist_decoded = Dense(mnist_input_dim, activation='sigmoid')(x)

# Сборка и компиляция
mnist_autoencoder = Model(mnist_input, mnist_decoded)
mnist_autoencoder.compile(optimizer='adam', loss='mse')

# Обучение
mnist_history = mnist_autoencoder.fit(
    x_train_noisy, x_train_flat,
    epochs=20,
    batch_size=128,
    shuffle=True,
    validation_data=(x_test_noisy, x_test_flat)
)

# Предсказание
mnist_encoder = Model(mnist_input, mnist_encoded)
mnist_decoded_imgs = mnist_autoencoder.predict(x_test_noisy)
mnist_encoded_imgs = mnist_encoder.predict(x_test_flat)

# Оценка
mnist_loss = mnist_autoencoder.evaluate(x_test_noisy, x_test_flat, verbose=0)
print(f"Test loss (MNIST): {mnist_loss:.6f}")

# Визуализация: зашумлённые → восстановленные → оригинал
n = 10
plt.figure(figsize=(20, 6))
for i in range(n):
    # Зашумлённые изображения
    ax = plt.subplot(3, n, i + 1)
    plt.imshow(x_test_noisy[i].reshape(28, 28), cmap='gray')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    if i == 0:
        ax.set_ylabel('Шум')

    # Восстановленные изображения
    ax = plt.subplot(3, n, i + 1 + n)
    plt.imshow(mnist_decoded_imgs[i].reshape(28, 28), cmap='gray')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    if i == 0:
        ax.set_ylabel('Восстановл.')

    # Оригинальные изображения
    ax = plt.subplot(3, n, i + 1 + 2 * n)
    plt.imshow(x_test_flat[i].reshape(28, 28), cmap='gray')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    if i == 0:
        ax.set_ylabel('Оригинал')
plt.suptitle('Часть 2: MNIST — шум / восстановление / оригинал')
plt.show()

# График потерь MNIST
plt.figure(figsize=(8, 4))
plt.plot(mnist_history.history['loss'], label='Потери (обучение)')
plt.plot(mnist_history.history['val_loss'], label='Потери (валидация)')
plt.xlabel('Эпоха')
plt.ylabel('MSE')
plt.title('Часть 2: Кривая обучения MNIST')
plt.legend()
plt.grid(True)
plt.show()

# Визуализация латентного пространства MNIST (первые 2 компоненты)
plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    mnist_encoded_imgs[:, 0], mnist_encoded_imgs[:, 1],
    c=y_test_mnist, cmap='tab10', s=3, alpha=0.5
)
plt.colorbar(scatter, label='Цифра')
plt.xlabel('Латентная переменная 1')
plt.ylabel('Латентная переменная 2')
plt.title('Часть 2: Латентное пространство MNIST (первые 2 компоненты)')
plt.grid(True)
plt.show()

print("\n=== Часть 3: Сравнение при разных уровнях шума ===")

noise_levels = [0.1, 0.3, 0.5]
plt.figure(figsize=(20, 4 * len(noise_levels)))

for row, nf in enumerate(noise_levels):
    # Создание зашумлённых данных
    x_noisy = x_test_flat + nf * np.random.normal(
        loc=0.0, scale=1.0, size=x_test_flat.shape
    )
    x_noisy = np.clip(x_noisy, 0., 1.)
    # Восстановление автоэнкодером
    x_restored = mnist_autoencoder.predict(x_noisy, verbose=0)

    for i in range(n):
        # Зашумлённое
        ax = plt.subplot(len(noise_levels) * 2, n, row * 2 * n + i + 1)
        plt.imshow(x_noisy[i].reshape(28, 28), cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == 0:
            ax.set_ylabel(f'Шум {nf}')

        # Восстановленное
        ax = plt.subplot(len(noise_levels) * 2, n, row * 2 * n + i + 1 + n)
        plt.imshow(x_restored[i].reshape(28, 28), cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
        if i == 0:
            ax.set_ylabel('Результат')

plt.suptitle('Часть 3: Сравнение восстановления при разных уровнях шума')
plt.tight_layout()
plt.show()