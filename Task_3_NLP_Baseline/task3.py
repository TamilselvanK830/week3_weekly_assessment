import numpy as np
import pandas as pd
import re
import torch
import torch.nn as nn
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
billing_texts = [
    "payment failed during checkout",
    "credit card charged twice",
    "refund has not arrived",
    "check my invoice",
    "wrong amount on my bill",
    "subscription payment is pending",
    "need refund for my order",
    "transaction was declined",
    "billing amount is incorrect",
    "cannot update payment method",
    "money was deducted twice",
    "cancel my subscription"
]
technical_texts = [
    "application keeps crashing",
    "website is not loading",
    "cannot open dashboard",
    "software is running slowly",
    "screen freezes during login",
    "application shows an error",
    "computer cannot connect to server",
    "download is not working",
    "page displays blank screen",
    "system stopped responding",
    "cannot upload my file",
    "website shows unexpected error"
]
account_texts = [
    "cannot login to my account",
    "forgot my account password",
    "reset my password",
    "my account is locked",
    "change my email address",
    "account verification is failing",
    "cannot update my profile",
    "username is not working",
    "unlock my account",
    "change my phone number",
    "unable to verify my account",
    "account details are incorrect"
]
variations = [
    "please help me",
    "this issue is urgent",
    "please solve this problem",
    "I need support",
    "kindly check this issue",
    "please fix it quickly",
    "I need assistance",
    "please resolve this today",
    "this problem is important",
    "waiting for your response"
]
texts = []
labels = []
for category, sentences in [
    ("billing", billing_texts),
    ("technical", technical_texts),
    ("account", account_texts)
]:
    for sentence in sentences:
        for variation in variations:
            texts.append(sentence + " " + variation)
            labels.append(category)
df = pd.DataFrame({
    "text": texts,
    "label": labels
})
df.to_csv("tickets.csv", index=False)
print("Dataset Shape:", df.shape)
print("\nClass Distribution:")
print(df["label"].value_counts())
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()
df["clean_text"] = df["text"].apply(clean_text)
X = df["clean_text"]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])
tfidf_model.fit(X_train, y_train)
tfidf_predictions = tfidf_model.predict(X_test)
tfidf_accuracy = accuracy_score(y_test, tfidf_predictions)
tfidf_f1 = f1_score(y_test, tfidf_predictions, average="macro")
print("\nTF-IDF Results")
print("Accuracy:", round(tfidf_accuracy, 4))
print("Macro F1:", round(tfidf_f1, 4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, tfidf_predictions))
vectorizer = tfidf_model.named_steps["tfidf"]
classifier = tfidf_model.named_steps["classifier"]
feature_names = vectorizer.get_feature_names_out()
print("\nTop 10 Important Words:")
for i, category in enumerate(classifier.classes_):
    top_indices = np.argsort(classifier.coef_[i])[-10:][::-1]
    print(category, ":", feature_names[top_indices])
print("\nTraining Word2Vec Embeddings...")
sentences = [text.split() for text in X_train]
vocabulary = Counter(word for sentence in sentences for word in sentence)
word_to_id = {
    word: index
    for index, word in enumerate(vocabulary)
}
id_to_word = {
    index: word
    for word, index in word_to_id.items()
}
vocab_size = len(word_to_id)
embedding_size = 50
window_size = 2
training_pairs = []
for sentence in sentences:
    word_ids = [word_to_id[word] for word in sentence]
    for i, target in enumerate(word_ids):
        start = max(0, i - window_size)
        end = min(len(word_ids), i + window_size + 1)
        for j in range(start, end):
            if i != j:
                training_pairs.append((target, word_ids[j]))
input_words = torch.tensor(
    [pair[0] for pair in training_pairs],
    dtype=torch.long
)
target_words = torch.tensor(
    [pair[1] for pair in training_pairs],
    dtype=torch.long
)
class Word2Vec(nn.Module):
    def __init__(self, vocab_size, embedding_size):
        super(Word2Vec, self).__init__()

        self.input_embedding = nn.Embedding(
            vocab_size, embedding_size
        )
        self.output_embedding = nn.Embedding(
            vocab_size, embedding_size
        )
    def forward(self, inputs, targets):
        input_vectors = self.input_embedding(inputs)
        output_vectors = self.output_embedding(targets)
        scores = torch.sum(
            input_vectors * output_vectors,
            dim=1
        )
        return scores
model = Word2Vec(vocab_size, embedding_size)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.BCEWithLogitsLoss()
negative_words = torch.randint(
    0, vocab_size, (len(input_words),)
)
for epoch in range(50):
    model.train()
    optimizer.zero_grad()
    positive_scores = model(input_words, target_words)
    negative_scores = model(input_words, negative_words)
    positive_loss = criterion(
        positive_scores,
        torch.ones_like(positive_scores)
    )
    negative_loss = criterion(
        negative_scores,
        torch.zeros_like(negative_scores)
    )
    loss = positive_loss + negative_loss
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 10 == 0:
        print("Epoch:", epoch + 1, "Loss:", round(loss.item(), 4))
word_vectors = model.input_embedding.weight.detach().numpy()
def most_similar(word, top_n=5):
    if word not in word_to_id:
        print(word, "not found in vocabulary")
        return
    word_vector = word_vectors[word_to_id[word]]
    similarities = np.dot(word_vectors, word_vector)
    norms = np.linalg.norm(word_vectors, axis=1)
    denominator = norms * np.linalg.norm(word_vector) + 1e-8
    similarities = similarities / denominator
    best_indices = np.argsort(similarities)[::-1]
    count = 0
    for index in best_indices:
        if id_to_word[index] == word:
            continue
        print(id_to_word[index], round(similarities[index], 4))
        count += 1
        if count == top_n:
            break
print("\nNearest Words:")
for word in ["payment", "account"]:
    print("\nWords similar to:", word)
    most_similar(word)
def sentence_vector(sentence):
    vectors = [
        word_vectors[word_to_id[word]]
        for word in sentence.split()
        if word in word_to_id
    ]
    if len(vectors) == 0:
        return np.zeros(embedding_size)
    return np.mean(vectors, axis=0)
X_train_vectors = np.array([
    sentence_vector(text) for text in X_train
])
X_test_vectors = np.array([
    sentence_vector(text) for text in X_test
])
embedding_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])
embedding_model.fit(X_train_vectors, y_train)
embedding_predictions = embedding_model.predict(X_test_vectors)
embedding_accuracy = accuracy_score(
    y_test, embedding_predictions
)
embedding_f1 = f1_score(
    y_test, embedding_predictions,
    average="macro"
)
print("\nGloVe / Word2Vec Sentence Embedding Results")
print("Accuracy:", round(embedding_accuracy, 4))
print("Macro F1:", round(embedding_f1, 4))
print("\nModel Comparison")
print("TF-IDF Accuracy:", round(tfidf_accuracy, 4))
print("Word2Vec Accuracy:", round(embedding_accuracy, 4))
print("TF-IDF Macro F1:", round(tfidf_f1, 4))
print("Word2Vec Macro F1:", round(embedding_f1, 4))