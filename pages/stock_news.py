
"""
TradeSphere X - Stock News Intelligence

Integrates:
1. Google News RSS fetching.
2. News filtering.
3. Sentiment analysis.
4. News classification.
5. News impact scoring.
"""

import streamlit as st
import pandas as pd

from datetime import datetime

from news_engine.news_fetcher import (
    fetch_stock_news,
    NewsFetchError,
)

from news_engine.news_filter import (
    filter_stock_news,
)

from news_engine.news_sentiment import (
    analyze_news_batch,
)

from news_engine.news_classifier import (
    classify_news_batch,
)

from news_engine.news_impact import (
    analyze_news_impact_batch,
)


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

def render_stock_news_page():

    st.markdown(
        """
        <div class="page-eyebrow">
            INDIAN EQUITY MARKETS / NEWS INTELLIGENCE
        </div>

        <div class="page-title">
            Stock News Intelligence
        </div>

        <div class="page-description">
            Track company-related news, analyse sentiment,
            classify financial events and evaluate news significance.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ======================================================
    # 2. SEARCH CONTROLS
    # ======================================================

    st.subheader("Company News Search")

    with st.form("stock_news_search_form"):

        col1, col2, col3 = st.columns([1.5, 1, 1])

        with col1:
            company_name = st.text_input(
                "Company Name",
                value="Reliance Industries",
                placeholder="Example: Reliance Industries",
            )

        with col2:
            ticker = st.text_input(
                "NSE Ticker",
                value="RELIANCE",
                placeholder="Example: TCS",
            )

        with col3:
            max_results = st.selectbox(
                "Maximum Articles",
                options=[10, 20, 30, 50],
                index=1,
            )

        search_clicked = st.form_submit_button(
            "Search Company News",
            use_container_width=True,
            type="primary",
        )

    # ======================================================
    # 3. FETCH AND PROCESS NEWS
    # ======================================================

    if search_clicked:

        if not company_name.strip() and not ticker.strip():
            st.error(
                "Enter a company name or NSE ticker."
            )
            return

        try:

            with st.spinner(
                "Fetching and analysing company news..."
            ):

                articles = fetch_stock_news(
                    company_name=company_name.strip(),
                    ticker=ticker.strip(),
                    max_results=max_results,
                )

                articles = filter_stock_news(
                    articles=articles,
                    company_name=company_name.strip(),
                    ticker=ticker.strip(),
                    max_results=max_results,
                )

                articles = analyze_news_batch(
                    articles
                )

                articles = classify_news_batch(
                    articles
                )

                articles = analyze_news_impact_batch(
                    articles
                )

                st.session_state[
                    "tradesphere_stock_news"
                ] = articles

                st.session_state[
                    "tradesphere_stock_news_company"
                ] = (
                    company_name.strip()
                    or ticker.strip()
                )

        except (ValueError, NewsFetchError) as error:

            st.error(
                f"News retrieval failed: {error}"
            )
            return

        except Exception as error:

            st.error(
                f"Unexpected news processing error: {error}"
            )
            return

    # ======================================================
    # 4. DISPLAY RESULTS
    # ======================================================

    if "tradesphere_stock_news" not in st.session_state:

        st.info(
            "Enter a company name or NSE ticker and click "
            "'Search Company News' to begin."
        )
        return

    articles = st.session_state[
        "tradesphere_stock_news"
    ]

    selected_company = st.session_state.get(
        "tradesphere_stock_news_company",
        "Selected Company",
    )

    st.markdown("---")

    st.subheader(
        f"News Intelligence: {selected_company}"
    )

    if not articles:

        st.warning(
            "No relevant news articles were found. "
            "Try another company name or ticker."
        )
        return

    # ======================================================
    # 5. NEWS METRICS
    # ======================================================

    total_articles = len(articles)

    positive_count = sum(
        1 for article in articles
        if article.get("sentiment") == "Positive"
    )

    negative_count = sum(
        1 for article in articles
        if article.get("sentiment") == "Negative"
    )

    neutral_count = sum(
        1 for article in articles
        if article.get("sentiment") == "Neutral"
    )

    high_impact_count = sum(
        1 for article in articles
        if article.get("impact_level") in [
            "High",
            "Critical",
        ]
    )

    metric_columns = st.columns(5)

    metrics = [
        ("TOTAL NEWS", total_articles),
        ("POSITIVE", positive_count),
        ("NEGATIVE", negative_count),
        ("NEUTRAL", neutral_count),
        ("HIGH IMPACT", high_impact_count),
    ]

    for column, metric in zip(
        metric_columns,
        metrics,
    ):

        with column:

            st.metric(
                label=metric[0],
                value=metric[1],
            )

    st.markdown("---")

    # ======================================================
    # 6. FILTER CONTROLS
    # ======================================================

    st.subheader("Filter News")

    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:

        sentiment_filter = st.selectbox(
            "Sentiment",
            [
                "All",
                "Positive",
                "Negative",
                "Neutral",
            ],
        )

    with filter_col2:

        impact_filter = st.selectbox(
            "Impact Level",
            [
                "All",
                "Critical",
                "High",
                "Moderate",
                "Low",
            ],
        )

    with filter_col3:

        category_options = sorted(
            {
                article.get("category", "Other")
                for article in articles
            }
        )

        category_filter = st.selectbox(
            "News Category",
            ["All"] + category_options,
        )

    filtered_articles = articles.copy()

    if sentiment_filter != "All":

        filtered_articles = [
            article
            for article in filtered_articles
            if article.get("sentiment") == sentiment_filter
        ]

    if impact_filter != "All":

        filtered_articles = [
            article
            for article in filtered_articles
            if article.get("impact_level") == impact_filter
        ]

    if category_filter != "All":

        filtered_articles = [
            article
            for article in filtered_articles
            if article.get("category") == category_filter
        ]

    st.caption(
        f"Showing {len(filtered_articles)} of "
        f"{total_articles} processed articles."
    )

    # ======================================================
    # 7. NEWS IMPACT RANKING
    # ======================================================

    st.markdown("---")

    st.subheader("News Impact Ranking")

    ranking_data = []

    for article in articles:

        ranking_data.append({
            "Impact Score": article.get(
                "news_impact_score", 0
            ),
            "Impact Level": article.get(
                "impact_level", "Low"
            ),
            "Sentiment": article.get(
                "sentiment", "Neutral"
            ),
            "Category": article.get(
                "category", "Other"
            ),
            "Headline": article.get(
                "title", ""
            ),
        })

    ranking_df = pd.DataFrame(ranking_data)

    ranking_df = ranking_df.sort_values(
        by="Impact Score",
        ascending=False,
    )

    st.dataframe(
        ranking_df,
        use_container_width=True,
        hide_index=True,
    )

    # ======================================================
    # 8. INDIVIDUAL NEWS ARTICLES
    # ======================================================

    st.markdown("---")

    st.subheader("Processed News Articles")

    for index, article in enumerate(
        filtered_articles,
        start=1,
    ):

        title = article.get(
            "title",
            "Untitled Article",
        )

        source = article.get(
            "source",
            "Unknown Source",
        )

        description = article.get(
            "description",
            "",
        )

        sentiment = article.get(
            "sentiment",
            "Neutral",
        )

        sentiment_score = article.get(
            "sentiment_score",
            0,
        )

        confidence = article.get(
            "confidence",
            0,
        )

        category = article.get(
            "category",
            "Other",
        )

        impact_score = article.get(
            "news_impact_score",
            0,
        )

        impact_level = article.get(
            "impact_level",
            "Low",
        )

        url = article.get("url", "")

        published_at = article.get(
            "published_at"
        )

        if isinstance(published_at, datetime):

            published_text = published_at.strftime(
                "%d %b %Y, %H:%M UTC"
            )

        else:

            published_text = "Publication date unavailable"

        with st.expander(
            f"{index}. {title}",
            expanded=False,
        ):

            st.markdown(
                f"**Source:** {source}"
            )

            st.caption(
                f"Published: {published_text}"
            )

            if description:

                st.write(description)

            st.markdown("---")

            detail_col1, detail_col2, detail_col3 = (
                st.columns(3)
            )

            with detail_col1:

                st.metric(
                    "News Impact Score",
                    f"{impact_score:.2f}/100",
                )

            with detail_col2:

                st.metric(
                    "Sentiment",
                    sentiment,
                )

            with detail_col3:

                st.metric(
                    "Category",
                    category,
                )

            st.write(
                f"**Impact Level:** {impact_level}"
            )

            st.write(
                f"**Sentiment Score:** {sentiment_score:.3f}"
            )

            st.write(
                f"**Sentiment Confidence:** "
                f"{confidence:.2%}"
            )

            st.write(
                f"**Classification Confidence:** "
                f"{article.get('classification_confidence', 0):.2%}"
            )

            if url and url.startswith(("http://", "https://")):

                st.link_button(
                    "Read Original Article",
                    url,
                )

    # ======================================================
    # 9. DISCLAIMER
    # ======================================================

    st.markdown("---")

    st.caption(
        "News sentiment, classification and impact scores are "
        "heuristic analytical estimates. They do not establish "
        "the truth of an article or predict future stock prices."
    )
