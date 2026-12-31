
"""
TradeSphere X - News Classification Engine

Classifies financial news into meaningful business and market
categories using a weighted keyword-based classification system.

This is a rule-based baseline, not a trained ML classifier.
"""

import re


CATEGORY_KEYWORDS = {
    "Earnings and Financial Results": {
        "keywords": {
            "earnings": 2.0,
            "quarterly results": 2.5,
            "financial results": 2.5,
            "revenue": 1.5,
            "profit": 1.5,
            "profits": 1.5,
            "loss": 1.5,
            "losses": 1.5,
            "ebitda": 2.0,
            "net income": 2.0,
            "margin": 1.0,
            "eps": 1.5,
            "dividend": 1.5,
            "annual results": 2.5,
            "financial performance": 2.0,
        },
    },

    "Mergers and Acquisitions": {
        "keywords": {
            "merger": 2.5,
            "acquisition": 2.5,
            "acquires": 2.5,
            "acquired": 2.5,
            "takeover": 2.5,
            "buyout": 2.5,
            "stake purchase": 2.0,
            "strategic investment": 1.5,
            "joint venture": 2.0,
            "subsidiary": 1.0,
        },
    },

    "Corporate Announcements": {
        "keywords": {
            "board meeting": 2.5,
            "shareholder meeting": 2.0,
            "annual general meeting": 2.5,
            "agm": 1.5,
            "corporate announcement": 2.5,
            "stock split": 2.0,
            "bonus issue": 2.0,
            "rights issue": 2.0,
            "buyback": 2.0,
            "fundraising": 1.5,
            "fund raising": 1.5,
        },
    },

    "Regulatory and Legal": {
        "keywords": {
            "sebi": 2.0,
            "rbi": 2.0,
            "regulation": 1.5,
            "regulatory": 1.5,
            "compliance": 1.5,
            "court": 1.5,
            "supreme court": 2.0,
            "high court": 2.0,
            "legal notice": 2.0,
            "penalty": 2.0,
            "fine": 1.5,
            "approval": 1.0,
            "clearance": 1.0,
        },
    },

    "Management Changes": {
        "keywords": {
            "ceo": 2.0,
            "cfo": 2.0,
            "chairman": 1.5,
            "managing director": 2.0,
            "appointed": 1.5,
            "appointment": 1.5,
            "resignation": 2.0,
            "steps down": 2.0,
            "leadership change": 2.5,
            "board of directors": 1.5,
        },
    },

    "Business Expansion": {
        "keywords": {
            "expansion": 2.0,
            "new plant": 2.0,
            "manufacturing facility": 2.0,
            "capacity expansion": 2.5,
            "new facility": 2.0,
            "new factory": 2.0,
            "production capacity": 1.5,
            "enters new market": 2.0,
            "launches": 1.5,
            "new business": 1.5,
            "investment in": 1.0,
        },
    },

    "Stock Recommendations": {
        "keywords": {
            "buy rating": 2.5,
            "sell rating": 2.5,
            "hold rating": 2.5,
            "price target": 2.0,
            "target price": 2.0,
            "brokerage": 1.5,
            "analyst recommendation": 2.5,
            "upgraded": 2.0,
            "downgraded": 2.0,
            "outperform": 1.5,
            "underperform": 1.5,
        },
    },

    "Market and Macroeconomic": {
        "keywords": {
            "inflation": 1.5,
            "interest rate": 1.5,
            "repo rate": 2.0,
            "monetary policy": 2.0,
            "gdp": 1.5,
            "economic growth": 2.0,
            "nifty": 1.5,
            "sensex": 1.5,
            "stock market": 1.5,
            "market rally": 2.0,
            "market crash": 2.0,
            "rupee": 1.0,
            "crude oil": 1.0,
        },
    },

    "Risk and Investigations": {
        "keywords": {
            "fraud": 2.5,
            "investigation": 2.0,
            "accounting irregularities": 2.5,
            "default": 2.0,
            "bankruptcy": 2.5,
            "insolvency": 2.5,
            "scam": 2.5,
            "allegations": 1.5,
            "financial irregularities": 2.5,
            "credit risk": 1.5,
            "debt restructuring": 1.5,
            "liquidity crisis": 2.5,
        },
    },
}


def _normalize_text(text: str) -> str:
    """Normalize text before classification."""

    if not isinstance(text, str):
        return ""

    text = text.casefold()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _calculate_category_scores(text: str) -> dict:
    """Calculate keyword-based scores for all categories."""

    scores = {}

    for category, configuration in CATEGORY_KEYWORDS.items():

        score = 0.0

        for keyword, weight in configuration["keywords"].items():

            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(keyword)
                + r"(?![a-z0-9])"
            )

            matches = re.findall(pattern, text)

            if matches:
                score += weight * min(len(matches), 3)

        scores[category] = score

    return scores


def classify_news_article(
    title: str = "",
    description: str = "",
) -> dict:
    """
    Classify one financial news article.

    Returns
    -------
    dict
        Primary category, score, confidence and category scores.
    """

    if not isinstance(title, str):
        raise ValueError("title must be a string.")

    if not isinstance(description, str):
        raise ValueError("description must be a string.")

    # Headlines receive greater weight.
    title_text = _normalize_text(title)
    description_text = _normalize_text(description)

    title_scores = _calculate_category_scores(
        title_text
    )

    description_scores = _calculate_category_scores(
        description_text
    )

    category_scores = {}

    for category in CATEGORY_KEYWORDS:

        category_scores[category] = (
            title_scores[category] * 2.0
            + description_scores[category]
        )

    ranked_categories = sorted(
        category_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    best_category, best_score = ranked_categories[0]

    second_score = (
        ranked_categories[1][1]
        if len(ranked_categories) > 1
        else 0.0
    )

    if best_score == 0:
        return {
            "category": "Other",
            "classification_confidence": 0.0,
            "category_score": 0.0,
            "category_scores": category_scores,
        }

    # Heuristic confidence based on score separation.
    confidence = (
        (best_score - second_score)
        / best_score
    )

    confidence = max(
        0.0,
        min(1.0, confidence),
    )

    return {
        "category": best_category,
        "classification_confidence": round(
            confidence,
            4,
        ),
        "category_score": round(best_score, 4),
        "category_scores": {
            category: round(score, 4)
            for category, score in category_scores.items()
        },
    }


def classify_news_batch(articles: list) -> list:
    """
    Classify multiple news articles.

    Original article information is preserved.
    """

    if not isinstance(articles, list):
        raise ValueError("articles must be a list.")

    classified_articles = []

    for article in articles:

        if not isinstance(article, dict):
            continue

        result = classify_news_article(
            title=article.get("title", ""),
            description=article.get("description", ""),
        )

        classified_article = article.copy()
        classified_article.update(result)

        classified_articles.append(
            classified_article
        )

    return classified_articles

