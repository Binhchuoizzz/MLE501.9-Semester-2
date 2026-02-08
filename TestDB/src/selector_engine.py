def find_first(card, selectors):

    for s in selectors:
        el = card.select_one(s)
        if el:
            return el.text.strip()

    return None
