"""Core FAQ-matching logic: NLTK preprocessing + TF-IDF + cosine similarity."""
import json
import re
from pathlib import Path

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FAQ_FILE = Path(__file__).parent / "faqs.json"
THRESHOLD = 0.2  # below this similarity, the bot says it did not understand

_stemmer = PorterStemmer()

SMALL_TALK = {
    ("hi", "hello", "hey", "hii", "namaste"): "Hello! 👋 I am the ShopEasy assistant. Ask me about orders, delivery, returns, payments and more.",
    ("thanks", "thank you", "thx", "thankyou"): "You're welcome! 😊 Is there anything else I can help you with?",
    ("bye", "goodbye", "see you"): "Goodbye! Have a great day! 👋",
}


def preprocess(text: str) -> str:
    """Lowercase -> tokenize -> remove stopwords -> stem."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    return " ".join(_stemmer.stem(t) for t in tokens)


class FAQBot:
    def __init__(self, faq_path: Path = FAQ_FILE):
        self.faqs = json.loads(Path(faq_path).read_text(encoding="utf-8"))
        self.questions = [f["question"] for f in self.faqs]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        docs = (f["question"] + " " + f.get("keywords", "") for f in self.faqs)
        self.matrix = self.vectorizer.fit_transform(preprocess(d) for d in docs)

    def small_talk(self, text: str):
        clean = re.sub(r"[^a-z ]", "", text.lower()).strip()
        for keys, reply in SMALL_TALK.items():
            if clean in keys:
                return reply
        return None

    def get_answer(self, user_text: str):
        """Return (answer, matched_question, score)."""
        reply = self.small_talk(user_text)
        if reply:
            return reply, None, 1.0

        vec = self.vectorizer.transform([preprocess(user_text)])
        scores = cosine_similarity(vec, self.matrix)[0]
        best = int(scores.argmax())
        score = float(scores[best])

        if score < THRESHOLD:
            return ("Sorry, I could not find an answer to that. Please try rephrasing, "
                    "or contact support at support@shopeasy.example."), None, score
        return self.faqs[best]["answer"], self.questions[best], score