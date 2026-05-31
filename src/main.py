# =============================================================================
# 1. IMPORTS & KONFIGURACE
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

DATA_PATH   = '../data/imdb_labelled.txt'
OUTPUT_PATH = '../outputs/'

VOCAB_SIZE     = 3000
MAX_LEN        = 35
EMBEDDING_DIM  = 64
RANDOM_SEED = 42

tf.keras.utils.set_random_seed(RANDOM_SEED)

# =============================================================================
# 2. NAČTENÍ DAT
# =============================================================================
texts, labels = [], []
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) == 2:
            texts.append(parts[0])
            labels.append(int(parts[1]))

df = pd.DataFrame({'text': texts, 'label': labels})
print(f"Načteno řádků: {len(df)} | rozložení: {df['label'].value_counts().to_dict()}")

# =============================================================================
# 3. ROZDĚLENÍ DAT
# =============================================================================
labels    = df['label'].values
X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    df['text'].values, labels, test_size=0.2, random_state=RANDOM_SEED, stratify=labels
)
X_train_txt, X_val_txt, y_train, y_val = train_test_split(
    X_train_txt, y_train, test_size=0.2, random_state=RANDOM_SEED, stratify=y_train
)

# =============================================================================
# 4. PŘEDZPRACOVÁNÍ — tokenizace a padding
# =============================================================================
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train_txt)

def encode(texts):
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=MAX_LEN, padding='post', truncating='post').astype('int32')

X_train = encode(X_train_txt)
X_val   = encode(X_val_txt)
X_test  = encode(X_test_txt)

train_seqs = tokenizer.texts_to_sequences(X_train_txt)
lengths = [len(s) for s in train_seqs]

print(f"Délky vět — min: {min(lengths)}, max: {max(lengths)}, "
      f"průměr: {np.mean(lengths):.1f}, medián: {np.median(lengths):.0f}")
print(f"95. percentil: {np.percentile(lengths, 95):.0f}")
print(f"99. percentil: {np.percentile(lengths, 99):.0f}")
print(f"Unikátních tokenů ve slovníku: {len(tokenizer.word_index)}")

# =============================================================================
# 5. DEFINICE MODELU
# =============================================================================
def build_model(num_filters=64, kernel_size=5, dense_units=64,
                activation='relu', dropout_rate=0.0, two_conv=False):
    model = models.Sequential()
    model.add(layers.Embedding(VOCAB_SIZE, EMBEDDING_DIM))
    model.add(layers.Conv1D(num_filters, kernel_size, activation=activation))
    if two_conv:
        model.add(layers.Conv1D(num_filters // 2, kernel_size - 2, activation=activation))
    model.add(layers.GlobalMaxPooling1D())
    if dropout_rate > 0:
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(dense_units, activation=activation))
    if dropout_rate > 0:
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(1, activation='sigmoid'))
    return model

# =============================================================================
# 6. HELPER FUNKCE
# =============================================================================
def plot_history(history, name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['accuracy'],     label='train')
    ax1.plot(history.history['val_accuracy'], label='val')
    ax1.set_title(f'{name} — Přesnost')
    ax1.set_xlabel('Epocha')
    ax1.set_ylabel('Přesnost')
    ax1.legend()

    ax2.plot(history.history['loss'],     label='train')
    ax2.plot(history.history['val_loss'], label='val')
    ax2.set_title(f'{name} — Ztráta')
    ax2.set_xlabel('Epocha')
    ax2.set_ylabel('Ztráta')
    ax2.legend()

    plt.tight_layout()
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    plt.savefig(f'{OUTPUT_PATH}{name}.png', dpi=150)
    plt.close()


def run_experiment(name, epochs=10, batch_size=32, num_filters=64, kernel_size=5,
                   dense_units=64, activation='relu', optimizer='adam',
                   loss='binary_crossentropy', dropout_rate=0.0, two_conv=False, early_stop=False):
    print(f"  {name}...", end=' ', flush=True)
    model = build_model(num_filters, kernel_size, dense_units,
                        activation, dropout_rate, two_conv)
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

    callbacks = []
    if early_stop:
        callbacks.append(EarlyStopping(monitor='val_loss', patience=3,
                                       restore_best_weights=True))

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=0
    )
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"acc={test_acc:.4f} | loss={test_loss:.4f}")
    plot_history(history, name)
    return test_acc, test_loss

# =============================================================================
# 7. EXPERIMENTY
# =============================================================================
print("\nSpouštím experimenty...")
results = {}

# baseline
results['baseline']     = run_experiment('model_01_baseline')

# počty epoch
results['epochs_5']     = run_experiment('model_02_epochs_5',   epochs=5)
results['epochs_20']    = run_experiment('model_03_epochs_20',  epochs=20)

# batch size
results['batch_16']     = run_experiment('model_04_batch_16',   batch_size=16)
results['batch_64']     = run_experiment('model_05_batch_64',   batch_size=64)

# počty filtrů
results['filters_32']   = run_experiment('model_06_filters_32', num_filters=32)
results['filters_128']  = run_experiment('model_07_filters_128',num_filters=128)

# aktivační funkce
results['tanh']         = run_experiment('model_08_tanh',       activation='tanh')
results['elu']          = run_experiment('model_09_elu',        activation='elu')

# optimalizátory
results['sgd']          = run_experiment('model_10_sgd',        optimizer='sgd')
results['adamax']       = run_experiment('model_11_adamax',     optimizer='adamax')

# dropout
results['dropout']      = run_experiment('model_12_dropout',    dropout_rate=0.5)

# dvě konvoluční vrstvy
results['two_conv']     = run_experiment('model_13_two_conv',   two_conv=True)

# loss funkce
results['loss_mse']     = run_experiment('model_14_loss_mse', loss='mse')

# early stopping
results['earlystop']    = run_experiment('model_15_earlystop', epochs=20, early_stop=True)

# =============================================================================
# 8. SOUHRNNÉ GRAFY
# =============================================================================
fig, ax = plt.subplots(figsize=(14, 5))

accs   = {k: v[0] for k, v in results.items()}
losses = {k: v[1] for k, v in results.items()}

majority_acc = max(np.mean(y_test), 1 - np.mean(y_test))
print(f"Majoritní klasifikátor (test): {majority_acc:.2%}")

colors = ['green' if v == max(accs.values()) else
          'red'   if v == min(accs.values()) else
          'steelblue' for v in accs.values()]


bars = ax.bar(accs.keys(), accs.values(), color=colors)
ax.set_ylabel('Testovací přesnost')
ax.set_title('Porovnání všech experimentů')
ax.axhline(y=accs['baseline'], color='gray', linestyle='--', alpha=0.7, label='baseline')
ax.axhline(y=majority_acc, color='black', linestyle=':', alpha=0.7, label='majoritní klasifikátor')
plt.xticks(rotation=45, ha='right')

for bar, val in zip(bars, accs.values()):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f'{val:.2%}', ha='center', va='bottom', fontsize=9)

plt.legend()
plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}model_summary_accuracy.png', dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(14, 5))

colors = ['green' if v == min(losses.values()) else
          'red'   if v == max(losses.values()) else
          'steelblue' for v in losses.values()]

bars = ax.bar(losses.keys(), losses.values(), color=colors)
ax.set_ylabel('Testovací ztráta')
ax.set_title('Porovnání všech experimentů — ztrátová funkce')
ax.axhline(y=losses['baseline'], color='gray', linestyle='--', alpha=0.7, label='baseline')
plt.xticks(rotation=45, ha='right')

for bar, val in zip(bars, losses.values()):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f'{val:.3f}', ha='center', va='bottom', fontsize=9)

plt.legend()
plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}model_summary_loss.png', dpi=150)
plt.close()

best = max(accs, key=accs.get)
print(f"\nHotovo. Nejlepší model: {best} (acc={accs[best]:.2%}, loss={losses[best]:.4f})")