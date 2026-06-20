import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from google.colab import drive
import seaborn as sns

def load(root, n, folders):
    images, labels = [], []

    for tp in folders:
        path = os.path.join(root, tp)
        i = 0
        for fn in os.listdir(path):
            if fn.endswith(".txt"):
              continue

            if i < n:
              images.append(cv2.imread(os.path.join(path, fn)))
              labels.append(tp)
              i += 1

            else:
              break

    return images, labels
	
	
def plots(history, f):
  plt.plot(history.history[f])
  plt.plot(history.history[f'val_{f}'])
  plt.title(f'Model {f}')
  plt.ylabel(f)
  plt.xlabel('epoch')
  plt.legend(['Train', 'Validation'], loc='upper left')
  plt.show()
  
  
drive.mount('/content/drive')
data_dir = '/content/drive/MyDrive/Colab Notebooks/Bachelor Paper/Clips'

train_images, train_labels = load(os.path.join(data_dir, "train"), 640)
valid_images, valid_labels = load(os.path.join(data_dir, "validation"), 80)
test__images, test__labels = load(os.path.join(data_dir, "test"), 80)

train_images = prepare(train_images)
valid_images = prepare(valid_images)
test__images = prepare(test__images)

label_encoder = LabelEncoder()
label_encoder.fit(train_labels)

train_labels = label_encoder.transform(train_labels)
valid_labels = label_encoder.transform(valid_labels)
test__labels = label_encoder.transform(test__labels)

model = keras.Sequential(
    [
        keras.Input(shape=train_images[0].shape),
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(len(label_encoder.classes_), activation="softmax"),
    ]
)

model.summary()

model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

y_pred = model.predict(test__images)
y_pred_classes = np.argmax(y_pred, axis=1)

print(f"Accuracy: {accuracy_score(test__labels, y_pred_classes)}")
print(f"Precision: {precision_score(test__labels, y_pred_classes, average='macro')}")
print(f"Recall: {recall_score(test__labels, y_pred_classes, average='macro')}")

plots(history, 'accuracy')
plots(history, 'loss')

cm = confusion_matrix(test__labels, y_pred_classes)
class_names = np.unique(test__labels)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Предсказанные метки")
plt.ylabel("Истинные метки")
plt.show()


