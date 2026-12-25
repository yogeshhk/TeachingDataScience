"""Code on the DSCoEP classification and clustering slides (nlp_classification, nlp_clustering)."""

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# Classification: TF-IDF features and logistic regression
texts = ["the motor is overheating", "battery drains very fast",
         "robot arm stopped suddenly", "gripper dropped the part",
         "the robot works very well", "smooth and accurate motion",
         "battery lasts very long", "gripper holds the part firmly"]
labels = ["fault", "fault", "fault", "fault", "ok", "ok", "ok", "ok"]

model = make_pipeline(TfidfVectorizer(), LogisticRegression())
model.fit(texts, labels)
print(model.predict(["motor stopped suddenly", "accurate and smooth arm"]))

# Clustering: TF-IDF vectors and K-means, no labels
docs = ["motor speed and torque", "torque of the servo motor",
        "camera image and pixels", "pixels in the camera frame",
        "servo motor speed control", "image from the depth camera"]

X = TfidfVectorizer(stop_words="english").fit_transform(docs)
km = KMeans(n_clusters=2, n_init=10, random_state=0)
print(km.fit_predict(X))
