
"""
TradeSphere X - News Fetcher

Retrieves stock-related news through Google News RSS.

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


GOOGLE_NEWS_RSS_URL = (
    "https://news.google.com/rss/search"
)


class NewsFetchError(Exception):
    """Raised when stock news cannot be retrieved."""


def _clean_html(value: str) -> str:
    """Remove HTML tags and decode HTML entities."""

    if not value:
        return ""

    value = re.sub(
        r"<[^>]+>",
        " ",
        value,
    )

    value = unescape(value)

    return re.sub(
        r"\s+",
        " ",
        value,
    ).strip()


def _parse_publication_date(value: str):
    """Convert an RSS publication date into a datetime."""

    if not value:
        return None

    try:
        parsed = parsedate_to_datetime(value)

        if parsed.tzinfo is None:
            parsed = parsed.replace(
                tzinfo=timezone.utc
            )

        return parsed

    except (TypeError, ValueError, OverflowError):
        return None


def _build_search_query(
    company_name: str,
    ticker: str = None,
) -> str:
    """Build a stock-specific Google News search query."""

    company_name = (company_name or "").strip()
    ticker = (ticker or "").strip()

    if not company_name and not ticker:
        raise ValueError(
            "Provide a company name or stock ticker."
        )

    search_parts = []

    if company_name:
        search_parts.append(
            f'"{company_name}"'
        )

    if ticker:
        clean_ticker = ticker.upper().replace(
            ".NS", ""
        ).replace(".BO", "")

        # Avoid adding the same name twice.
        if clean_ticker.lower() != company_name.lower():
            search_parts.append(
                clean_ticker
            )

    return " OR ".join(search_parts) + " stock"


def _fetch_rss_feed(
    search_query: str,
    language: str = "en-IN",
    country: str = "IN",
    timeout: int = 15,
) -> list:
    """Fetch and parse one Google News RSS feed."""

    params = {
        "q": search_query,
        "hl": language,
        "gl": country,
        "ceid": f"{country}:{language.split('-')[0]}",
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

        description = _clean_html(
            item.findtext(
                "description",
                default="",
            )
        )

        source_element = item.find("source")

        source = (
            source_element.text.strip()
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

        if not title or not link:
            continue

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

    if not isinstance(max_results, int) or isinstance(
        max_results, bool
    ) or max_results < 1:
        raise ValueError(
            "max_results must be a positive integer."
        )

    if not isinstance(timeout, int) or isinstance(
        timeout, bool
    ) or timeout < 1:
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
        company_name,
        ticker,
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

        key = (
            article["url"].strip().lower()
            or article["title"].strip().lower()
        )

        if key not in unique_articles:
            unique_articles[key] = article

    articles = list(
        unique_articles.values()
    )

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
