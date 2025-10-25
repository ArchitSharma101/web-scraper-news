import requests
import time
from config import API_KEY, CREDIBLE_DOMAINS

def get_news_urls(keywords, results_per_keyword=50, only_credible=True, max_pages=5):
    """
    Collects URLs from NewsAPI for multiple keywords with optional credible site filter.
    Includes retry logic for rate limiting (429) and error handling for invalid keys (401).

    Parameters:
        keywords (list): List of buzzwords/topics
        results_per_keyword (int): Max URLs per keyword (<=50 to prevent API exhaustion)
        only_credible (bool): If True, only include BBC, Reuters, The Hindu, CNN
                              If False, include all returned URLs
        max_pages (int): Max pages to fetch per keyword to prevent API exhaustion

    Returns:
        urls (list): Combined list of news URLs
    """
    print(f"Using API Key: {API_KEY[:10]}...")  # Debug: show first 10 chars
    all_urls = []
    max_retries = 3
    backoff_factor = 2  # seconds

    for keyword in keywords:
        print(f"Fetching URLs for: {keyword}")
        page = 1
        collected = 0

        while collected < results_per_keyword and page <= max_pages:
            page_size = min(100, results_per_keyword - collected)
            api_url = f"https://newsapi.org/v2/everything?q={keyword}&language=en&pageSize={page_size}&page={page}&apiKey={API_KEY}"

            for attempt in range(max_retries):
                try:
                    response = requests.get(api_url, timeout=10)
                    status_code = response.status_code
                    print(f"HTTP Status: {status_code}")

                    if status_code == 200:
                        data = response.json()
                        print(f"API Response: {data}")  # Debug: print full response
                        articles = data.get("articles", [])
                        total_results = data.get("totalResults", 0)
                        print(f"Total results available: {total_results}")

                        if not articles:
                            print("No articles in response, breaking")
                            break  # no more results

                        for article in articles:
                            link = article.get('url')
                            if link and link not in all_urls:
                                if only_credible:
                                    if any(domain in link for domain in CREDIBLE_DOMAINS):
                                        all_urls.append(link)
                                        collected += 1
                                else:
                                    all_urls.append(link)
                                    collected += 1
                                if collected >= results_per_keyword:
                                    break

                        page += 1
                        break  # success, exit retry loop

                    elif status_code == 401:
                        print("HTTP Error: Invalid API key. Please check your NewsAPI key in config.py")
                        return []  # stop fetching for this keyword

                    elif status_code == 429:
                        print(f"Rate limited. Retrying in {backoff_factor ** attempt} seconds...")
                        time.sleep(backoff_factor ** attempt)
                        continue  # retry

                    else:
                        print(f"HTTP Error: {status_code} - {response.text}")
                        break  # don't retry for other errors

                except requests.exceptions.RequestException as e:
                    print(f"Request error: {e}. Retrying in {backoff_factor ** attempt} seconds...")
                    time.sleep(backoff_factor ** attempt)

            else:
                print("Max retries exceeded for this request.")
                break  # exit while loop if max retries hit

    return all_urls

def get_top_headlines(country=None, category=None, sources=None, q=None, page_size=100):
    """
    Fetches top headlines from NewsAPI with retry logic for rate limiting.

    Parameters:
        country (str): Country code (e.g., 'us', 'gb')
        category (str): Category (e.g., 'business', 'entertainment', 'general', 'health', 'science', 'sports', 'technology')
        sources (str): Comma-separated source IDs
        q (str): Keywords or phrases to search for
        page_size (int): Number of results (<=100)

    Returns:
        list: List of article URLs
    """
    import time
    max_retries = 3
    for attempt in range(max_retries):
        url = f"https://newsapi.org/v2/top-headlines?apiKey={API_KEY}&pageSize={page_size}"
        if country:
            url += f"&country={country}"
        if category:
            url += f"&category={category}"
        if sources:
            url += f"&sources={sources}"
        if q:
            url += f"&q={q}"

        response = requests.get(url)
        if response.status_code == 429:
            print(f"Rate limited, retrying in {2 ** attempt} seconds...")
            time.sleep(2 ** attempt)
            continue
        response_json = response.json()
        if response_json.get("status") != "ok":
            print(f"Error: {response_json}")
            return []

        articles = response_json.get("articles", [])
        urls = [article.get('url') for article in articles if article.get('url')]
        return urls
    print("Max retries exceeded for top headlines.")
    return []
