
"""
TradeSphere X - News Impact Engine

Estimates the potential significance of financial news.

The score measures news importance, not predicted stock returns
or the direction of future price movements.
"""

from datetime import datetime, timezone


CATEGORY_WEIGHTS = {
    "Earnings and Financial Results": 1.00,
    "Mergers and Acquisitions": 0.95,
    "Risk and Investigations": 1.00,
    "Regulatory and Legal": 0.95,
    "Management Changes": 0.75,
    "Corporate Announcements": 0.80,
    "Business Expansion": 0.80,
    "Stock Recommendations": 0.65,
    "Market and Macroeconomic": 0.70,
    "Other": 0.40,
}

DEFAULT_CATEGORY_WEIGHT = 0.40


def _validate_score(value, field_name: str) -> float:
    """Validate a confidence or sentiment score."""

    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        raise ValueError(
            f"{field_name} must be a numeric value."
        )

    value = float(value)

    if not -1.0 <= value <= 1.0:
        raise ValueError(
            f"{field_name} must be between -1 and 1."
        )

    return value


def _validate_confidence(value, field_name: str) -> float:
    """Validate confidence values between zero and one."""

    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        raise ValueError(
            f"{field_name} must be numeric."
        )

    value = float(value)

    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"{field_name} must be between 0 and 1."
        )

    return value


def _calculate_recency_factor(
    published_at,
    reference_time=None,
) -> float:
    """
    Calculate a time-decay factor.

    Recent articles receive greater importance.

    Articles without publication dates receive a neutral
    recency factor rather than being treated as recent.
    """

    if published_at is None:
        return 0.50

    if not isinstance(published_at, datetime):
        raise ValueError(
            "published_at must be a datetime or None."
        )

    if reference_time is None:
        reference_time = datetime.now(timezone.utc)

    if not isinstance(reference_time, datetime):
        raise ValueError(
            "reference_time must be a datetime."
        )

    if published_at.tzinfo is None:
        published_at = published_at.replace(
            tzinfo=timezone.utc
        )

    if reference_time.tzinfo is None:
        reference_time = reference_time.replace(
            tzinfo=timezone.utc
        )

    age_hours = (
        reference_time - published_at
    ).total_seconds() / 3600

    # Future-dated articles are treated as invalid for recency.
    if age_hours < 0:
        return 0.0

    if age_hours <= 6:
        return 1.00

    if age_hours <= 24:
        return 0.90

    if age_hours <= 72:
        return 0.75

    if age_hours <= 168:
        return 0.60

    if age_hours <= 720:
        return 0.40

    return 0.20


def _impact_level(score: float) -> str:
    """Convert impact score into a readable impact category."""

    if score >= 80:
        return "Critical"

    if score >= 60:
        return "High"

    if score >= 35:
        return "Moderate"

    return "Low"


def calculate_news_impact(
    sentiment_score: float,
    sentiment_confidence: float,
    classification_confidence: float,
    category: str,
    published_at=None,
    reference_time=None,
) -> dict:
    """
    Calculate the estimated significance of one news article.

    Parameters
    ----------
    sentiment_score : float
        Sentiment score between -1 and +1.

    sentiment_confidence : float
        Sentiment confidence between 0 and 1.

    classification_confidence : float
        Classification confidence between 0 and 1.

    category : str
        Primary news category.

    published_at : datetime or None
        Article publication timestamp.

    reference_time : datetime or None
        Optional reference timestamp for reproducible testing.

    Returns
    -------
    dict
        News impact score, level and supporting factors.
    """

    sentiment_score = _validate_score(
        sentiment_score,
        "sentiment_score",
    )

    sentiment_confidence = _validate_confidence(
        sentiment_confidence,
        "sentiment_confidence",
    )

    classification_confidence = _validate_confidence(
        classification_confidence,
        "classification_confidence",
    )

    if not isinstance(category, str) or not category.strip():
        raise ValueError(
            "category must be a non-empty string."
        )

    category = category.strip()

    # Sentiment magnitude represents the strength of sentiment,
    # regardless of whether it is positive or negative.
    sentiment_strength = abs(sentiment_score)

    category_weight = CATEGORY_WEIGHTS.get(
        category,
        DEFAULT_CATEGORY_WEIGHT,
    )

    recency_factor = _calculate_recency_factor(
        published_at,
        reference_time,
    )

    # Weighted components.
    sentiment_component = (
        sentiment_strength * 35
    )

    sentiment_confidence_component = (
        sentiment_confidence * 20
    )

    classification_component = (
        classification_confidence * 15
    )

    category_component = (
        category_weight * 20
    )

    recency_component = (
        recency_factor * 10
    )

    raw_score = (
        sentiment_component
        + sentiment_confidence_component
        + classification_component
        + category_component
        + recency_component
    )

    impact_score = round(
        max(0.0, min(100.0, raw_score)),
        2,
    )

    return {
        "news_impact_score": impact_score,
        "impact_level": _impact_level(impact_score),
        "impact_sentiment": (
            "Positive"
            if sentiment_score > 0
            else "Negative"
            if sentiment_score < 0
            else "Neutral"
        ),
        "category_weight": category_weight,
        "sentiment_strength": round(
            sentiment_strength,
            4,
        ),
        "recency_factor": round(
            recency_factor,
            4,
        ),
    }


def analyze_news_impact_batch(
    articles: list,
    reference_time=None,
) -> list:
    """
    Calculate impact scores for multiple analyzed articles.

    Articles should already contain sentiment and category fields.
    """

    if not isinstance(articles, list):
        raise ValueError(
            "articles must be a list."
        )

    analyzed_articles = []

    for article in articles:

        if not isinstance(article, dict):
            continue

        required_fields = [
            "sentiment_score",
            "confidence",
            "classification_confidence",
            "category",
        ]

        if any(
            field not in article
            for field in required_fields
        ):
            continue

        impact = calculate_news_impact(
            sentiment_score=article["sentiment_score"],
            sentiment_confidence=article["confidence"],
            classification_confidence=article[
                "classification_confidence"
            ],
            category=article["category"],
            published_at=article.get("published_at"),
            reference_time=reference_time,
        )

        updated_article = article.copy()
        updated_article.update(impact)

        analyzed_articles.append(updated_article)

    analyzed_articles.sort(
        key=lambda article: article["news_impact_score"],
        reverse=True,
    )

    return analyzed_articles
