from bs4 import BeautifulSoup

from src.selector_engine import find_first

def parse_listings(html):

    soup = BeautifulSoup(html, "html.parser")

    cards = soup.select("div.js__card")

    data = []

    for card in cards:

        title = find_first(card, [
            "h3",
            ".re__card-title",
            "[class*='title']"
        ])

        price = find_first(card, [
            ".re__card-config-price",
            "[class*='price']"
        ])

        data.append({
            "title": title,
            "price": price
        })

    return data

