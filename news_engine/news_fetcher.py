
"""
TradeSphere X - News Fetcher

Retrieves Indian stock-related news through Google News RSS.

No paid API key is required.

Output fields:
- title
- source
- url
- published_at
- description
- search_query
"""

import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape


GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"


class NewsFetchError(Exception):
    """Raised when stock news cannot be retrieved."""


def _clean_html(value: str) -> str:
    """Remove HTML tags and decode HTML entities."""

    if not value:
        return ""

    value = re.sub(r"<[^>]+>", " ", value)
    value = unescape(value)

    return re.sub(r"\s+", " ", value).strip()


def _parse_publication_date(value: str):
    """Convert an RSS publication date into a timezone-aware datetime."""

    if not value:
        return None

    try:
        parsed = parsedate_to_datetime(value)

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    except (TypeError, ValueError, OverflowError):
        return None


def _build_search_query(
    company_name: str = "",
    ticker: str = "",
) -> str:
    """Build a stock-specific Google News search query."""

    if not isinstance(company_name, str):
        raise ValueError("company_name must be a string.")

    if not isinstance(ticker, str):
        raise ValueError("ticker must be a string.")

    company_name = company_name.strip()
    ticker = ticker.strip().upper()

    if not company_name and not ticker:
        raise ValueError(
            "Provide a company name or stock ticker."
        )

    # Remove recognized exchange suffixes.
    if ticker.endswith(".NS") or ticker.endswith(".BO"):
        ticker = ticker.rsplit(".", 1)[0]

    search_parts = []

    if company_name:
        search_parts.append(f'"{company_name}"')

    if ticker and ticker.casefold() != company_name.casefold():
        search_parts.append(ticker)

    return f"({' OR '.join(search_parts)}) stock"


def _is_valid_article_url(url: str) -> bool:
    """Check whether an article URL is a valid HTTP or HTTPS URL."""

    if not isinstance(url, str) or not url.strip():
        return False

    try:
        parsed = urllib.parse.urlparse(url.strip())

        return (
            parsed.scheme.lower() in {"http", "https"}
            and bool(parsed.netloc)
        )

    except ValueError:
        return False


def _fetch_rss_feed(
    search_query: str,
    language: str = "en-IN",
    country: str = "IN",
    timeout: int = 15,
) -> list:
    """Fetch and parse one Google News RSS feed."""

    language = language.strip()
    country = country.strip().upper()

    language_code = language.split("-")[0]

    params = {
        "q": search_query,
        "hl": language,
        "gl": country,
        "ceid": f"{country}:{language_code}",
    }

    url = (
        GOOGLE_NEWS_RSS_URL
        + "?"
        + urllib.parse.urlencode(params)
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 "
                "(compatible; TradeSphereX/1.0)"
            )
        },
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:

            xml_data = response.read()

    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
    ) as error:

        raise NewsFetchError(
            f"Unable to retrieve news: {error}"
        ) from error

    try:
        root = ET.fromstring(xml_data)

    except ET.ParseError as error:

        raise NewsFetchError(
            "The news provider returned invalid RSS data."
        ) from error

    articles = []

    for item in root.findall(".//item"):

        title = _clean_html(
            item.findtext("title", default="")
        )

        link = item.findtext(
            "link",
            default="",
        ).strip()

        if not title or not _is_valid_article_url(link):
            continue

        description = _clean_html(
            item.findtext(
                "description",
                default="",
            )
        )

        source_element = item.find("source")

        source = (
            _clean_html(source_element.text)
            if source_element is not None
            and source_element.text
            else "Unknown source"
        )

        publication_text = item.findtext(
            "pubDate",
            default="",
        )

        published_at = _parse_publication_date(
            publication_text
        )

        articles.append({
            "title": title,
            "source": source,
            "url": link,
            "published_at": published_at,
            "description": description,
            "search_query": search_query,
        })

    return articles


def fetch_stock_news(
    company_name: str = "",
    ticker: str = "",
    max_results: int = 20,
    language: str = "en-IN",
    country: str = "IN",
    timeout: int = 15,
) -> list:
    """
    Fetch news related to a listed company.

    Parameters
    ----------
    company_name : str
        Company name, e.g. Reliance Industries.

    ticker : str
        NSE stock symbol, e.g. RELIANCE.

    max_results : int
        Maximum number of unique articles returned.

    language : str
        News language and locale.

    country : str
        Country code. IN for India.

    timeout : int
        Network timeout in seconds.

    Returns
    -------
    list[dict]
        Unique news articles sorted by publication date.

    Raises
    ------
    ValueError
        If input parameters are invalid.

    NewsFetchError
        If news retrieval fails.
    """

    if (
        not isinstance(max_results, int)
        or isinstance(max_results, bool)
        or max_results < 1
    ):
        raise ValueError(
            "max_results must be a positive integer."
        )

    if (
        not isinstance(timeout, int)
        or isinstance(timeout, bool)
        or timeout < 1
    ):
        raise ValueError(
            "timeout must be a positive integer."
        )

    if not isinstance(language, str) or not language.strip():
        raise ValueError(
            "language must be a non-empty string."
        )

    if not isinstance(country, str) or not country.strip():
        raise ValueError(
            "country must be a non-empty string."
        )

    search_query = _build_search_query(
        company_name=company_name,
        ticker=ticker,
    )

    articles = _fetch_rss_feed(
        search_query=search_query,
        language=language,
        country=country,
        timeout=timeout,
    )

    # Remove duplicate articles.
    unique_articles = {}

    for article in articles:

        key = article["url"].strip().casefold()

        if key not in unique_articles:
            unique_articles[key] = article

    articles = list(unique_articles.values())

    # Newest articles first.
    articles.sort(
        key=lambda article: (
            article["published_at"]
            or datetime.min.replace(
                tzinfo=timezone.utc
            )
        ),
        reverse=True,
    )

    return articles[:max_results]
