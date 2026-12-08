
from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import ttk
from tkinter import filedialog
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize
import seaborn as sns
import os
import cv2
import joblib
import pickle
import warnings

warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from PIL import Image
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from lightgbm import LGBMClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Activation, Dropout, Flatten
from tensorflow.keras.layers import Conv2D as Convolution2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.models import model_from_json

from skimage.transform import resize
from skimage.io import imread
from skimage import io, transform
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

import tkinter as tk
from tkinter import filedialog, Text, ttk
from PIL import Image, ImageTk


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

main = Tk()
main.title('Computer Vision–Driven Biscuit Quality Inspection and Defect Classification')
main.geometry("1300x1200")


global filename
global X, Y
global model
global categories, model_folder

filename = None
X = None
Y = None
model = None
history = None

x_train = None
x_test = None
y_train = None
y_test = None

categories = [
    'Defect_Color',
    'Defect_No',
    'Defect_Object',
    'Defect_Shape'
]

model_folder = os.path.join(BASE_DIR, "model")

os.makedirs(model_folder, exist_ok=True)


def uploadDataset():

    global filename, categories, path
    global X, Y, x_train, x_test, y_train, y_test
    global model, history

    selected_folder = filedialog.askdirectory(
        initialdir=BASE_DIR
    )

    if not selected_folder:
        return

    selected_categories = sorted([
        d for d in os.listdir(selected_folder)
        if os.path.isdir(
            os.path.join(selected_folder, d)
        )
    ])

    expected_categories = [
        'Defect_Color',
        'Defect_No',
        'Defect_Object',
        'Defect_Shape'
    ]

    if selected_categories != expected_categories:

        messagebox.showerror(
            "Dataset Error",
            "Please select the Sort_dataset folder "
            "containing the four defect categories."
        )

        return

    filename = selected_folder
    path = filename
    categories = selected_categories

    X = None
    Y = None
    x_train = None
    x_test = None
    y_train = None
    y_test = None
    model = None
    history = None

    text.delete('1.0', END)

    text.insert(END, 'Dataset loaded\n')

    text.insert(
        END,
        "Classes found in dataset: "
        + str(categories) + "\n"
    )


def imageProcessing():

    global X, Y, model_folder
    global filename, X_file, Y_file, categories
    global x_train, x_test, y_train, y_test

    text.delete('1.0', END)

    path = filename or os.path.join(
        BASE_DIR, "Sort_dataset"
    )

    if not os.path.isdir(path):

        messagebox.showerror(
            "Error",
            "Dataset folder not found. "
            "Please upload the dataset first."
        )

        return

    categories = sorted([
        d for d in os.listdir(path)
        if os.path.isdir(os.path.join(path, d))
    ])

    if categories != [
        'Defect_Color',
        'Defect_No',
        'Defect_Object',
        'Defect_Shape'
    ]:

        messagebox.showerror(
            "Error",
            "The dataset must contain all four "
            "original defect categories."
        )

        return

    X_file = os.path.join(
        model_folder, "X.txt.npy"
    )

    Y_file = os.path.join(
        model_folder, "Y.txt.npy"
    )

    try:

        images = []
        labels = []

        for category in categories:

            category_path = os.path.join(
                path, category
            )

            print(f'Loading category: {category}')

            for root, dirs, directory in os.walk(
                category_path
            ):

                for image_name in directory:

                    if not image_name.lower().endswith(
                        ('.jpg', '.jpeg', '.png',
                         '.bmp', '.tif', '.tiff')
                    ):
                        continue

                    image_path = os.path.join(
                        root, image_name
                    )

                    image_data = np.fromfile(
                        image_path, dtype=np.uint8
                    )

                    img_array = cv2.imdecode(
                        image_data, cv2.IMREAD_COLOR
                    )

                    if img_array is None:

                        print(
                            "Skipping unreadable image:",
                            image_path
                        )

                        continue

                    img_resized = resize(
                        img_array, (64, 64, 3)
                    )

                    images.append(
                        img_resized.flatten()
                    )

                    labels.append(
                        categories.index(category)
                    )

        if len(images) == 0:

            messagebox.showerror(
                "Error",
                "No valid images found in dataset."
            )

            return

        X = np.array(images, dtype=np.float32)
        Y = np.array(labels, dtype=np.int32)

        x_train = None
        x_test = None
        y_train = None
        y_test = None

        np.save(
            os.path.join(model_folder, "X_updated.npy"),
            X
        )

        np.save(
            os.path.join(model_folder, "Y_updated.npy"),
            Y
        )

        text.insert(
            END,
            "Dataset Preprocessing completed\n"
        )

        text.insert(
            END,
            "Total Images: " + str(len(X)) + "\n"
        )

        text.insert(
            END,
            "Image Size: 64 x 64\n"
        )

        text.insert(
            END,
            "Classes: " + str(categories) + "\n"
        )

    except Exception as e:

        messagebox.showerror(
            "Image Processing Error", str(e)
        )


def Train_Test_split():

    global X, Y
    global x_train, x_test, y_train, y_test

    if X is None or Y is None:

        messagebox.showwarning(
            "Warning",
            "Please complete Image Processing first."
        )

        return

    try:

        x_train, x_test, y_train, y_test = train_test_split(
            X,
            Y,
            test_size=0.20,
            random_state=42,
            stratify=Y
        )

        text.insert(
            END,
            "Total samples found in training dataset: "
            + str(x_train.shape) + "\n"
        )

        text.insert(
            END,
            "Total samples found in testing dataset: "
            + str(x_test.shape) + "\n"
        )

    except Exception as e:

        messagebox.showerror(
            "Dataset Splitting Error", str(e)
        )


def calculateMetrics(
    algorithm, predict, y_test, probabilities=None
):

    global categories

    labels = list(range(len(categories)))

    a = accuracy_score(y_test, predict) * 100

    p = precision_score(
        y_test,
        predict,
        labels=labels,
        average='macro',
        zero_division=0
    ) * 100

    r = recall_score(
        y_test,
        predict,
        labels=labels,
        average='macro',
        zero_division=0
    ) * 100

    f = f1_score(
        y_test,
        predict,
        labels=labels,
        average='macro',
        zero_division=0
    ) * 100

    text.insert(
        END,
        algorithm + " Accuracy  :  "
        + str(a) + "\n"
    )

    text.insert(
        END,
        algorithm + " Precision : "
        + str(p) + "\n"
    )

    text.insert(
        END,
        algorithm + " Recall    : "
        + str(r) + "\n"
    )

    text.insert(
        END,
        algorithm + " FScore    : "
        + str(f) + "\n"
    )

    conf_matrix = confusion_matrix(
        y_test, predict, labels=labels
    )

    total = np.sum(conf_matrix)

    sensitivity = []
    specificity = []

    for i in range(len(categories)):

        tp = conf_matrix[i, i]

        fn = np.sum(conf_matrix[i, :]) - tp

        fp = np.sum(conf_matrix[:, i]) - tp

        tn = total - tp - fn - fp

        se = tp / (tp + fn) if (tp + fn) > 0 else 0

        sp = tn / (tn + fp) if (tn + fp) > 0 else 0

        sensitivity.append(se)

        specificity.append(sp)

    se = np.mean(sensitivity) * 100

    sp = np.mean(specificity) * 100

    text.insert(
        END,
        algorithm + ' Sensitivity : '
        + str(se) + "\n"
    )

    text.insert(
        END,
        algorithm + ' Specificity : '
        + str(sp) + "\n\n"
    )

    CR = classification_report(
        y_test,
        predict,
        labels=labels,
        target_names=categories,
        zero_division=0
    )

    text.insert(
        END,
        algorithm + ' Classification Report \n'
    )

    text.insert(
        END,
        algorithm + str(CR) + "\n\n"
    )

    # Confusion Matrix

    plt.figure(figsize=(6, 6))

    ax = sns.heatmap(
        conf_matrix,
        xticklabels=categories,
        yticklabels=categories,
        annot=True,
        cmap="viridis",
        fmt="g"
    )

    ax.set_ylim(len(categories), 0)

    plt.title(
        algorithm + " Confusion matrix"
    )

    plt.ylabel('True class')

    plt.xlabel('Predicted class')

    plt.tight_layout()

    plt.show()

    # ROC and AUC

    if probabilities is None:

        text.insert(
            END,
            "ROC-AUC unavailable: "
            "prediction probabilities not supplied.\n"
        )

        return

    if len(categories) > 2:

        y_test_bin = label_binarize(
            y_test,
            classes=labels
        )

        probabilities = np.asarray(probabilities)

        auc_values = []

        plt.figure(figsize=(8, 6))

        for i in range(len(categories)):

            if len(np.unique(y_test_bin[:, i])) < 2:
                continue

            class_auc = roc_auc_score(
                y_test_bin[:, i],
                probabilities[:, i]
            )

            auc_values.append(class_auc)

            fpr, tpr, _ = roc_curve(
                y_test_bin[:, i],
                probabilities[:, i]
            )

            plt.plot(
                fpr,
                tpr,
                label=(
                    f"Class {categories[i]} "
                    f"(AUC = {class_auc:.2f})"
                )
            )

        if auc_values:

            auc_score = np.mean(auc_values)

            text.insert(
                END,
                algorithm
                + ' AUC Score (Macro Avg) : '
                + str(auc_score * 100)
                + "\n\n"
            )

        else:

            text.insert(
                END,
                "AUC unavailable for this test dataset.\n"
            )

        plt.plot(
            [0, 1],
            [0, 1],
            'k--'
        )

        plt.xlabel('False Positive Rate')

        plt.ylabel('True Positive Rate')

        plt.title(
            algorithm + " ROC Curve (Multi-class)"
        )

        plt.legend()

        plt.tight_layout()

        plt.show()

    else:

        if len(np.unique(y_test)) < 2:
            return

        scores = probabilities[:, 1]

        auc_score = roc_auc_score(
            y_test, scores
        )

        text.insert(
            END,
            algorithm + ' AUC Score : '
            + str(auc_score * 100) + "\n\n"
        )

        fpr, tpr, _ = roc_curve(
            y_test, scores
        )

        plt.figure()

        plt.plot(
            fpr,
            tpr,
            color='darkorange',
            lw=2,
            label='ROC curve (area = %0.2f)'
            % auc_score
        )

        plt.plot(
            [0, 1],
            [0, 1],
            color='navy',
            lw=2,
            linestyle='--'
        )

        plt.xlabel('False Positive Rate')

        plt.ylabel('True Positive Rate')

        plt.title(
            algorithm + " ROC Curve"
        )

        plt.legend(loc="lower right")

        plt.show()


def Existing_ETC():

    global x_train, x_test
    global y_train, y_test, model_folder

    if x_train is None:

        messagebox.showwarning(
            "Warning",
            "Please complete Dataset Splitting first."
        )

        return

    text.delete('1.0', END)

    try:

        model_filename = os.path.join(
            model_folder, "ETC_model_updated.pkl"
        )

        mlmodel = ExtraTreesClassifier(
            n_estimators=10,
            max_depth=3,
            random_state=42
        )

        mlmodel.fit(x_train, y_train)

        joblib.dump(
            mlmodel, model_filename
        )

        print(
            f'Model saved to {model_filename}'
        )

        y_pred = mlmodel.predict(x_test)

        probabilities = mlmodel.predict_proba(
            x_test
        )

        calculateMetrics(
            "Existing Extra Trees Classifier",
            y_pred,
            y_test,
            probabilities
        )

    except Exception as e:

        messagebox.showerror(
            "Extra Trees Error", str(e)
        )


def Existing_LDA():

    global x_train, x_test
    global y_train, y_test, model_folder

    if x_train is None:

        messagebox.showwarning(
            "Warning",
            "Please complete Dataset Splitting first."
        )

        return

    text.delete('1.0', END)

    try:

        model_filename = os.path.join(
            model_folder, "LDA_model_updated.pkl"
        )

        mlmodel = LinearDiscriminantAnalysis()

        mlmodel.fit(x_train, y_train)

        joblib.dump(
            mlmodel, model_filename
        )

        print(
            f'Model saved to {model_filename}'
        )

        y_pred = mlmodel.predict(x_test)

        probabilities = mlmodel.predict_proba(
            x_test
        )

        calculateMetrics(
            "Existing LDA Classifier",
            y_pred,
            y_test,
            probabilities
        )

    except Exception as e:

        messagebox.showerror(
            "LDA Error", str(e)
        )


def Existing_LightGBM():

    global x_train, x_test
    global y_train, y_test, model_folder

    if x_train is None:

        messagebox.showwarning(
            "Warning",
            "Please complete Dataset Splitting first."
        )

        return

    text.delete('1.0', END)

    try:

        model_filename = os.path.join(
            model_folder,
            "LightGBM_model_updated.pkl"
        )

        mlmodel = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=31,
            random_state=42
        )

        mlmodel.fit(x_train, y_train)

        joblib.dump(
            mlmodel, model_filename
        )

        print(
            f'Model saved to {model_filename}'
        )

        y_pred = mlmodel.predict(x_test)

        probabilities = mlmodel.predict_proba(
            x_test
        )

        calculateMetrics(
            "Existing LightGBM Classifier",
            y_pred,
            y_test,
            probabilities
        )

    except Exception as e:

        messagebox.showerror(
            "LightGBM Error", str(e)
        )


def ResNet_cnnModel():

    global X, Y
    global x_train, x_test, y_train, y_test
    global model_folder, categories
    global model, history

    if x_train is None:

        messagebox.showwarning(
            "Warning",
            "Please complete Dataset Splitting first."
        )

        return

    text.delete('1.0', END)

    try:

        cnn_x_train = x_train.reshape(
            (-1, 64, 64, 3)
        )

        cnn_x_test = x_test.reshape(
            (-1, 64, 64, 3)
        )

        cnn_y_train = to_categorical(
            y_train,
            num_classes=len(categories)
        )

        cnn_y_test = to_categorical(
            y_test,
            num_classes=len(categories)
        )

        Model_file = os.path.join(
            model_folder,
            "DLmodel_updated.json"
        )

        Model_weights = os.path.join(
            model_folder,
            "DLmodel_updated.weights.h5"
        )

        Model_history = os.path.join(
            model_folder,
            "history_updated.pckl"
        )

        num_classes = len(categories)

        text.insert(
            END,
            "CNN Model Training Started...\n"
        )

        main.update_idletasks()

        model = Sequential()

        model.add(
            Convolution2D(
                32,
                (3, 3),
                input_shape=(64, 64, 3),
                activation='relu'
            )
        )

        model.add(
            MaxPooling2D(pool_size=(2, 2))
        )

        model.add(
            Convolution2D(
                32,
                (3, 3),
                activation='relu'
            )
        )

        model.add(
            MaxPooling2D(pool_size=(2, 2))
        )

        model.add(Flatten())

        model.add(
            Dense(
                units=256,
                activation='relu'
            )
        )

        model.add(
            Dense(
                units=num_classes,
                activation='softmax'
            )
        )

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        model.summary()

        hist = model.fit(
            cnn_x_train,
            cnn_y_train,
            batch_size=16,
            epochs=5,
            validation_data=(
                cnn_x_test,
                cnn_y_test
            ),
            shuffle=True,
            verbose=2
        )

        history = hist.history

        model.save_weights(Model_weights)

        model_json = model.to_json()

        with open(Model_file, "w") as json_file:

            json_file.write(model_json)

        with open(Model_history, 'wb') as f:

            pickle.dump(history, f)

        acc = history['accuracy'][-1] * 100

        print(
            "CNN Model Training Accuracy = "
            + str(acc)
        )

        Y_pred = model.predict(
            cnn_x_test,
            verbose=0
        )

        Y_pred_classes = np.argmax(
            Y_pred,
            axis=1
        )

        calculateMetrics(
            "Proposed CNN",
            Y_pred_classes,
            y_test,
            Y_pred
        )

    except Exception as e:

        model = None

        messagebox.showerror(
            "CNN Model Error", str(e)
        )


def predict():

    global model, categories

    if model is None:

        Model_file = os.path.join(
            model_folder,
            "DLmodel_updated.json"
        )

        Model_weights = os.path.join(
            model_folder,
            "DLmodel_updated.weights.h5"
        )

        if (
            os.path.exists(Model_file)
            and os.path.exists(Model_weights)
        ):

            try:

                with open(Model_file, "r") as f:

                    model = model_from_json(
                        f.read()
                    )

                model.load_weights(
                    Model_weights
                )

            except Exception as e:

                model = None

                messagebox.showerror(
                    "Model Loading Error",
                    str(e)
                )

                return

        else:

            messagebox.showwarning(
                "Warning",
                "Please train the CNN model first."
            )

            return

    filename = filedialog.askopenfilename(
        initialdir=os.path.join(
            BASE_DIR, "testImages"
        ),
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
            ("All Files", "*.*")
        ]
    )

    if not filename:
        return

    try:

        image_data = np.fromfile(
            filename,
            dtype=np.uint8
        )

        original_img = cv2.imdecode(
            image_data,
            cv2.IMREAD_COLOR
        )

        if original_img is None:

            messagebox.showerror(
                "Error",
                "Unable to read the selected image."
            )

            return

        img = resize(
            original_img,
            (64, 64, 3)
        )

        im2arr = np.array(
            img,
            dtype=np.float32
        )

        test = im2arr.reshape(
            -1, 64, 64, 3
        )

        X_test_features = model.predict(
            test,
            verbose=0
        )

        predicted_class = int(
            np.argmax(X_test_features[0])
        )

        result = categories[predicted_class]

        confidence = float(
            X_test_features[0][predicted_class]
        ) * 100

        img = cv2.resize(
            original_img,
            (500, 500)
        )

        cv2.putText(
            img,
            'Classified as : ' + result,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            img,
            f'Confidence: {confidence:.2f}%',
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        text.insert(
            END,
            "\nClassified as : " + result + "\n"
        )

        text.insert(
            END,
            f"Confidence: {confidence:.2f}%\n"
        )

        cv2.imshow(
            'Classified as : ' + result,
            img
        )

        cv2.waitKey(0)

        cv2.destroyAllWindows()

    except Exception as e:

        messagebox.showerror(
            "Prediction Error", str(e)
        )


def graph():

    global history

    if history is None:

        history_file = os.path.join(
            model_folder,
            "history_updated.pckl"
        )

        if os.path.exists(history_file):

            try:

                with open(history_file, 'rb') as f:

                    history = pickle.load(f)

            except Exception as e:

                messagebox.showerror(
                    "History Error", str(e)
                )

                return

        else:

            messagebox.showwarning(
                "Warning",
                "Please train the CNN model first."
            )

            return

    try:

        fig, axs = plt.subplots(
            2, 1,
            figsize=(10, 10)
        )

        # Plot training & validation accuracy

        axs[0].plot(
            history['accuracy']
        )

        axs[0].plot(
            history['val_accuracy']
        )

        axs[0].set_title(
            'Model Accuracy'
        )

        axs[0].set_ylabel(
            'Accuracy'
        )

        axs[0].set_xlabel(
            'Epoch'
        )

        axs[0].legend(
            ['Train', 'Validation'],
            loc='upper left'
        )

        # Plot training & validation loss

        axs[1].plot(
            history['loss']
        )

        axs[1].plot(
            history['val_loss']
        )

        axs[1].set_title(
            'Model Loss'
        )

        axs[1].set_ylabel(
            'Loss'
        )

        axs[1].set_xlabel(
            'Epoch'
        )

        axs[1].legend(
            ['Train', 'Validation'],
            loc='upper left'
        )

        plt.tight_layout()

        plt.show()

    except Exception as e:

        messagebox.showerror(
            "Graph Error", str(e)
        )


def close():

    cv2.destroyAllWindows()

    plt.close('all')

    main.destroy()


# Load Background Image

background_path = os.path.join(
    BASE_DIR,
    "background.jpg"
)

if os.path.exists(background_path):

    bg_image = Image.open(
        background_path
    )

    bg_image = bg_image.resize(
        (1380, 730),
        Image.Resampling.LANCZOS
    )

    bg_photo = ImageTk.PhotoImage(
        bg_image
    )

    bg_label = tk.Label(
        main,
        image=bg_photo
    )

    bg_label.place(
        relwidth=1,
        relheight=1
    )


font = ('times', 15, 'bold')

title = Label(
    main,
    text='AUTOMATED VISUAL INSPECTION PIPELINES FOR BAKED GOODS: QUALITY CONTROL AND DEFECT TAXONOMY'
)

title.config(font=font)

title.place(
    relx=0.5,
    y=10,
    anchor='n'
)

font1 = ('times', 13, 'bold')

ff = ('times', 12, 'bold')


uploadButton = Button(
    main,
    text="Upload Sorted Dataset",
    command=uploadDataset
)

uploadButton.place(
    x=20,
    y=100
)

uploadButton.config(font=ff)


processButton = Button(
    main,
    text="Image Processing",
    command=imageProcessing
)

processButton.place(
    x=20,
    y=150
)

processButton.config(font=ff)


mlpButton = Button(
    main,
    text="Dataset Splitting",
    command=Train_Test_split
)

mlpButton.place(
    x=20,
    y=200
)

mlpButton.config(font=ff)


mlpButton = Button(
    main,
    text="Train Extra Trees Classifier",
    command=Existing_ETC
)

mlpButton.place(
    x=20,
    y=250
)

mlpButton.config(font=ff)


mlpButton = Button(
    main,
    text="Train LDA Classifier",
    command=Existing_LDA
)

mlpButton.place(
    x=20,
    y=300
)

mlpButton.config(font=ff)


mlpButton = Button(
    main,
    text="Train LGBM Classifier",
    command=Existing_LightGBM
)

mlpButton.place(
    x=20,
    y=350
)

mlpButton.config(font=ff)


modelButton = Button(
    main,
    text="Train ResNet-CNN Model",
    command=ResNet_cnnModel
)

modelButton.place(
    x=20,
    y=400
)

modelButton.config(font=ff)


predictButton = Button(
    main,
    text="Prediction from Test Image",
    command=predict
)

predictButton.place(
    x=20,
    y=450
)

predictButton.config(font=ff)


graphButton = Button(
    main,
    text="Accuracy & Loss Graph",
    command=graph
)

graphButton.place(
    x=20,
    y=500
)

graphButton.config(font=ff)


exitButton = Button(
    main,
    text="Exit",
    command=close
)

exitButton.place(
    x=20,
    y=550
)

exitButton.config(font=ff)


font1 = ('times', 12, 'bold')

text = Text(
    main,
    height=22,
    width=70
)

scroll = Scrollbar(
    main,
    command=text.yview
)

text.configure(
    yscrollcommand=scroll.set
)

text.place(
    x=450,
    y=100
)

scroll.place(
    x=1090,
    y=100,
    height=410
)

text.config(font=font1)

main.config(
    bg='DarkOrchid3'
)

main.protocol(
    "WM_DELETE_WINDOW",
    close
)

main.mainloop()
