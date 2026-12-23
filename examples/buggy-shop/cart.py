"""A tiny shopping cart with two planted bugs, to try DevPilot on."""


def total(items, discount_percent=0):
    """items: list of (price, quantity). Returns the total after the discount, rounded to 2 decimals."""
    subtotal = sum(price for price, qty in items)
    return round(subtotal - subtotal * discount_percent / 100, 2)


def most_expensive(items):
    """Price of the most expensive item, or None for an empty cart."""
    return max(price for price, _ in items)
