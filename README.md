# CodeAlpha_FAQChatbot

AI Internship **Task 2** at CodeAlpha: an FAQ chatbot for a fictional online store (ShopEasy).

## How it works
1. **Collect FAQs** - 20 question/answer pairs (plus synonym keywords) stored in `faqs.json` (easy to edit or replace).
2. **Preprocess** - lowercase, tokenize, remove stopwords and stem each question (NLTK `PorterStemmer`).
3. **Vectorize** - TF-IDF (unigrams + bigrams) with scikit-learn.
4. **Match** - cosine similarity between the user's question and every FAQ; the best match is returned.
5. **Fallback** - if similarity is below a threshold (0.2), the bot asks the user to rephrase.
6. **Chat UI** - built with Streamlit, with sidebar sample questions and small talk (hi / thanks / bye).

## Setup
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Project Structure
```
CodeAlpha_FAQChatbot/
├── app.py            # Streamlit chat UI
├── chatbot.py        # preprocessing + cosine-similarity matching
├── faqs.json         # FAQ dataset
├── requirements.txt
└── README.md
```

## Tech Stack
Python · NLTK · scikit-learn · Streamlit