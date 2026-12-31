
"""
TradeSphere X - News Filter

Cleans, validates, deduplicates and filters stock-related news
before sentiment analysis and news classification.
"""

import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse


# Common promotional and low-quality content indicators.
SPAM_KEYWORDS = {
    "sponsored content",
    "advertisement",
    "promotional offer",
    "buy now",
    "limited time offer",
    "discount code",
    "affiliate link",
}


def _normalize_text(value: str) -> str:
    """Normalize text for comparison."""

    if not isinstance(value, str):
        return ""

    value = value.casefold()
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def _is_valid_article(article: dict) -> bool:
    """Validate the minimum required article fields."""

    if not isinstance(article, dict):
        return False

    title = article.get("title")
    url = article.get("url")

    if not isinstance(title, str) or not title.strip():
        return False

    if not isinstance(url, str) or not url.strip():
        return False

    try:
        parsed = urlparse(url)

        if parsed.scheme not in {"http", "https"}:
            return False

        if not parsed.netloc:
            return False

    except ValueError:
        return False

    return True


def _is_spam_article(article: dict) -> bool:
    """Identify obvious promotional articles."""

    text = _normalize_text(
        article.get("title", "")
        + " "
        + article.get("description", "")
    )

    return any(
        keyword in text
        for keyword in SPAM_KEYWORDS
    )


def _is_relevant_article(
    article: dict,
    company_name: str = "",
    ticker: str = "",
) -> bool:
    """
    Check whether an article contains company-related terms.

    If no company or ticker is supplied, retain the article.
    """

    if not company_name and not ticker:
        return True

    text = _normalize_text(
        article.get("title", "")
        + " "
        + article.get("description", "")
    )

    company = _normalize_text(company_name)
    symbol = _normalize_text(
        ticker.replace(".NS", "").replace(".BO", "")
    )

    # Avoid unreliable short ticker matches.
    if company and company in text:
        return True

    if symbol and len(symbol) >= 3:
        pattern = rf"(?<![a-z0-9]){re.escape(symbol)}(?![a-z0-9])"

        if re.search(pattern, text):
            return True

    return False


def _is_within_date_range(
    published_at,
    days: int,
) -> bool:
    """Check whether an article falls within the requested date range."""

    if published_at is None:
        return True

    if not isinstance(published_at, datetime):
        return False

    if published_at.tzinfo is None:
        published_at = published_at.replace(
            tzinfo=timezone.utc
        )

    cutoff = datetime.now(timezone.utc) - timedelta(
        days=days
    )

    return published_at >= cutoff


def _deduplicate_articles(
    articles: list,
) -> list:
    """Remove duplicate articles using URL and normalized title."""

    unique_articles = []
    seen_urls = set()
    seen_titles = set()

    for article in articles:

        url = _normalize_text(
            article.get("url", "")
        ).rstrip("/")

        title = _normalize_text(
            article.get("title", "")
        )

        if not url or not title:
            continue

        if url in seen_urls or title in seen_titles:
            continue

        seen_urls.add(url)
        seen_titles.add(title)

        unique_articles.append(article)

    return unique_articles


def filter_stock_news(
    articles: list,
    company_name: str = "",
    ticker: str = "",
    max_age_days: int = 30,
    remove_spam: bool = True,
    max_results: int = 50,
) -> list:
    """
    Filter and clean stock news articles.

    Parameters
    ----------
    articles : list
        News articles returned by news_fetcher.

    company_name : str
        Company name used for relevance filtering.

    ticker : str
        NSE or BSE stock ticker.

    max_age_days : int
        Maximum age of articles in days.
        Articles with unknown dates are retained.

    remove_spam : bool
        Whether to remove obvious promotional articles.

    max_results : int
        Maximum number of articles returned.

    Returns
    -------
    list[dict]
        Cleaned, filtered and sorted news articles.
    """

    if not isinstance(articles, list):
        raise ValueError(
            "articles must be a list."
        )

    if (
        not isinstance(max_age_days, int)
        or isinstance(max_age_days, bool)
        or max_age_days < 1
    ):
        raise ValueError(
            "max_age_days must be a positive integer."
        )

    if (
        not isinstance(max_results, int)
        or isinstance(max_results, bool)
        or max_results < 1
    ):
        raise ValueError(
            "max_results must be a positive integer."
        )

    if not isinstance(company_name, str):
        raise ValueError(
            "company_name must be a string."
        )

    if not isinstance(ticker, str):
        raise ValueError(
            "ticker must be a string."
        )

    filtered_articles = []

    for article in articles:

        if not _is_valid_article(article):
            continue

        if remove_spam and _is_spam_article(article):
            continue

        if not _is_relevant_article(
            article,
            company_name,
            ticker,
        ):
            continue

        if not _is_within_date_range(
            article.get("published_at"),
            max_age_days,
        ):
            continue

        filtered_articles.append(article)

    filtered_articles = _deduplicate_articles(
        filtered_articles
    )

    filtered_articles.sort(
        key=lambda article: (
            article.get("published_at")
            or datetime.min.replace(
                tzinfo=timezone.utc
            )
        ),
        reverse=True,
    )

    return filtered_articles[:max_results]
