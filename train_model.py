import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# -------------------------------
# DATASET PATHS
# -------------------------------
train_path = "dataset/train"
test_path = "dataset/test"

# -------------------------------
# DATA PREPROCESSING
# -------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    rescale=1./255
)

# -------------------------------
# LOAD TRAIN DATA
# -------------------------------
train_data = train_datagen.flow_from_directory(
    train_path,
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical"
)

# -------------------------------
# LOAD VALIDATION DATA
# -------------------------------
val_data = test_datagen.flow_from_directory(
    test_path,
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical"
)

# -------------------------------
# NUMBER OF CLASSES
# -------------------------------
num_classes = train_data.num_classes

print("Total Classes:", num_classes)
print("Class Labels:", train_data.class_indices)

# -------------------------------
# LOAD PRETRAINED MODEL
# -------------------------------
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224,224,3)
)

# Freeze most layers
for layer in base_model.layers[:-20]:
    layer.trainable = False

# -------------------------------
# CUSTOM CLASSIFICATION LAYERS
# -------------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
outputs = Dense(num_classes, activation="softmax")(x)

# -------------------------------
# FINAL MODEL
# -------------------------------
model = Model(inputs=base_model.input, outputs=outputs)

# -------------------------------
# COMPILE MODEL
# -------------------------------
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -------------------------------
# MODEL SUMMARY
# -------------------------------
model.summary()

# -------------------------------
# EARLY STOPPING
# -------------------------------
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# -------------------------------
# TRAIN MODEL
# -------------------------------
model.fit(
    train_data,
    validation_data=val_data,
    epochs=30,
    callbacks=[early_stop]
)

# -------------------------------
# SAVE MODEL
# -------------------------------
model.save("animal_detection_model.h5")

print("Model trained and saved successfully!")