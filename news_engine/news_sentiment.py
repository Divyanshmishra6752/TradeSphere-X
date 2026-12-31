
"""
TradeSphere X - News Sentiment Engine

Performs finance-oriented sentiment analysis on news headlines
and descriptions using a weighted financial lexicon.

This is a rule-based baseline, not a trained financial language model.
"""

import re


POSITIVE_WORDS = {
    "growth": 1.0,
    "profit": 1.5,
    "profitable": 1.5,
    "surge": 1.5,
    "rally": 1.5,
    "upgrade": 1.5,
    "outperform": 1.5,
    "strong": 1.0,
    "record": 1.2,
    "expansion": 1.2,
    "increase": 0.8,
    "improve": 1.0,
    "improved": 1.0,
    "positive": 1.0,
    "bullish": 1.5,
    "dividend": 0.8,
    "acquisition": 0.5,
    "partnership": 0.8,
    "recovery": 1.2,
    "beat": 1.2,
    "exceeds": 1.2,
    "approval": 1.0,
    "innovation": 1.0,
    "gains": 1.0,
    "rise": 0.8,
    "rises": 0.8,
    "higher": 0.7,
}

NEGATIVE_WORDS = {
    "loss": -1.5,
    "losses": -1.5,
    "fraud": -2.0,
    "default": -1.8,
    "decline": -1.2,
    "crash": -2.0,
    "fall": -0.8,
    "falls": -0.8,
    "downgrade": -1.5,
    "weak": -1.0,
    "weakness": -1.0,
    "negative": -1.0,
    "bearish": -1.5,
    "debt": -0.5,
    "penalty": -1.2,
    "fine": -0.8,
    "investigation": -1.0,
    "scandal": -1.8,
    "lawsuit": -1.0,
    "risk": -0.6,
    "risks": -0.6,
    "warning": -1.2,
    "cut": -0.8,
    "cuts": -0.8,
    "drop": -1.0,
    "drops": -1.0,
    "dropped": -1.0,
    "lower": -0.7,
    "layoffs": -1.2,
    "bankruptcy": -2.0,
    "recession": -1.5,
}

NEGATION_WORDS = {
    "not",
    "no",
    "never",
    "without",
    "hardly",
    "isn't",
    "wasn't",
    "doesn't",
    "didn't",
    "won't",
    "can't",
    "cannot",
}

INTENSIFIERS = {
    "very": 1.5,
    "strongly": 1.5,
    "significantly": 1.4,
    "severely": 1.7,
    "sharply": 1.5,
    "substantially": 1.4,
    "slightly": 0.6,
    "marginally": 0.6,
    "moderately": 0.8,
}

TOKEN_PATTERN = re.compile(r"[a-zA-Z']+")


def _tokenize(text: str) -> list:
    """Convert text into lowercase word tokens."""

    return TOKEN_PATTERN.findall(text.lower())


def _calculate_sentiment_score(tokens: list) -> tuple:
    """
    Calculate weighted sentiment score.

    Returns
    -------
    tuple
        Raw sentiment score and number of sentiment matches.
    """

    raw_score = 0.0
    sentiment_matches = 0

    for index, word in enumerate(tokens):

        if word not in POSITIVE_WORDS and word not in NEGATIVE_WORDS:
            continue

        if word in POSITIVE_WORDS:
            word_score = POSITIVE_WORDS[word]
        else:
            word_score = NEGATIVE_WORDS[word]

        # Apply an intensifier from the immediately preceding token.
        if index > 0:
            previous_word = tokens[index - 1]

            if previous_word in INTENSIFIERS:
                word_score *= INTENSIFIERS[previous_word]

        # Check for negation within the previous three tokens.
        preceding_tokens = tokens[max(0, index - 3):index]

        if any(
            token in NEGATION_WORDS
            for token in preceding_tokens
        ):
            word_score *= -1

        raw_score += word_score
        sentiment_matches += 1

    return raw_score, sentiment_matches


def analyze_news_sentiment(
    title: str = "",
    description: str = "",
) -> dict:
    """
    Analyze the sentiment of a financial news article.

    Parameters
    ----------
    title : str
        News headline.

    description : str
        News description.

    Returns
    -------
    dict
        Sentiment label, score, confidence and supporting counts.
    """

    if not isinstance(title, str):
        raise ValueError("title must be a string.")

    if not isinstance(description, str):
        raise ValueError("description must be a string.")

    # Headlines receive greater importance than descriptions.
    title_tokens = _tokenize(title)
    description_tokens = _tokenize(description)

    title_score, title_matches = _calculate_sentiment_score(
        title_tokens
    )

    description_score, description_matches = (
        _calculate_sentiment_score(description_tokens)
    )

    weighted_score = (
        title_score * 2.0
        + description_score
    )

    total_matches = (
        title_matches
        + description_matches
    )

    # Normalize the score using total token count.
    total_tokens = (
        len(title_tokens) * 2
        + len(description_tokens)
    )

    if total_tokens == 0 or total_matches == 0:
        return {
            "sentiment": "Neutral",
            "sentiment_score": 0.0,
            "confidence": 0.0,
            "positive_matches": 0,
            "negative_matches": 0,
            "sentiment_matches": 0,
        }

    normalized_score = weighted_score / max(
        total_tokens,
        1,
    )

    # Keep scores within the range -1 to +1.
    normalized_score = max(
        -1.0,
        min(1.0, normalized_score),
    )

    if normalized_score >= 0.08:
        sentiment = "Positive"

    elif normalized_score <= -0.08:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    positive_matches = sum(
        1
        for token in title_tokens + description_tokens
        if token in POSITIVE_WORDS
    )

    negative_matches = sum(
        1
        for token in title_tokens + description_tokens
        if token in NEGATIVE_WORDS
    )

    # A transparent heuristic, not a calibrated probability.
    confidence = min(
        1.0,
        total_matches / max(total_tokens, 1) * 2.0,
    )

    return {
        "sentiment": sentiment,
        "sentiment_score": round(normalized_score, 4),
        "confidence": round(confidence, 4),
        "positive_matches": positive_matches,
        "negative_matches": negative_matches,
        "sentiment_matches": total_matches,
    }


def analyze_news_batch(articles: list) -> list:
    """
    Analyze sentiment for a collection of news articles.

    Original article fields are preserved.
    Sentiment fields are added to each article.
    """

    if not isinstance(articles, list):
        raise ValueError("articles must be a list.")

    analyzed_articles = []

    for article in articles:

        if not isinstance(article, dict):
            continue

        result = analyze_news_sentiment(
            title=article.get("title", ""),
            description=article.get("description", ""),
        )

        analyzed_article = article.copy()
        analyzed_article.update(result)

        analyzed_articles.append(analyzed_article)

    return analyzed_articles
