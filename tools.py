
from langchain_core.tools import tool
from datetime import datetime
from decimal import Decimal, InvalidOperation

from dataset import UTILITY_DATA


# ==========================================
# 1. KM to Miles Conversion
# ==========================================

@tool
def km_to_miles(km: float) -> str:
    """
    Convert kilometres into miles.
    Use this tool when the user asks to convert
    kilometres into miles.
    """

    miles = km * 0.621371

    return f"{km} kilometres equals {miles:.2f} miles."


# ==========================================
# 2. Text Counter
# ==========================================

@tool
def count_text(text: str) -> str:
    """
    Provides word count and character count.
    Use when the user asks for word count,
    character count, or text length.
    """

    word_count = len(text.split())
    character_count = len(text)

    return (
        f"Number of words: {word_count}. "
        f"Number of characters: {character_count}."
    )


# ==========================================
# 3. Current Date and Time
# ==========================================

@tool
def current_date_time() -> str:
    """
    Provides current date and time.
    Use when the user asks for today's date
    or current time.
    """

    return f"Current datetime is {datetime.now()}"


# ==========================================
# 4. Percentage Calculator
# ==========================================

@tool
def percentage_calculator(
    amount: float,
    percentage: float,
    operation: str = "add"
):
    """
    Calculate a percentage on a monetary amount.

    Use for GST, tax, discount, markup,
    increase, decrease, or percentage addition
    and subtraction.

    operation must be 'add' or 'subtract'.
    """

    try:

        base_amount = Decimal(str(amount))
        rate = Decimal(str(percentage))

        if base_amount < 0:
            return "Amount cannot be negative."

        if rate < 0:
            return "Percentage cannot be negative."

        operation = operation.strip().lower()

        if operation not in ["add", "subtract"]:
            return "Operation must be add or subtract."

        percentage_value = (
            base_amount * rate / Decimal("100")
        )

        if operation == "add":

            final_amount = base_amount + percentage_value

        else:

            final_amount = base_amount - percentage_value

        return (
            f"Original amount: {base_amount:,.2f}. "
            f"Percentage: {rate}%. "
            f"Percentage value: {percentage_value:,.2f}. "
            f"Final amount: {final_amount:,.2f}."
        )

    except (ValueError, InvalidOperation):
        return "Please provide valid numeric values."


# ==========================================
# 5. Utility Information Lookup
# ==========================================

@tool
def lookup_utility_information(topic: str):
    """
    Look up information from predefined utility dataset.

    Use when the user asks about GST rates,
    supported conversions, or other structured
    utility information.
    """

    key = topic.strip().lower()

    if key not in UTILITY_DATA:

        available_topics = ", ".join(UTILITY_DATA.keys())

        return (
            f"No information found for {topic}. "
            f"Available topics: {available_topics}"
        )

    return f"Information for {key}: {UTILITY_DATA[key]}"
