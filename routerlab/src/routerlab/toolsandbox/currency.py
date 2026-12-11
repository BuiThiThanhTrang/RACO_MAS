from __future__ import annotations

from functools import wraps
from typing import Any


PROVIDER_HOST = "currency-converter5.p.rapidapi.com"
CONVERT_URL = f"https://{PROVIDER_HOST}/currency/convert"


def parse_converted_amount(response: dict[str, Any], target_currency: str) -> float:
    """Parse natkapral/currency-converter5's conversion response."""

    if response.get("status") != "success":
        detail = str(response.get("message") or "provider returned a non-success status")
        raise RuntimeError(f"Currency conversion failed: {detail}")
    target = target_currency.upper()
    try:
        rate = response["rates"][target]
        return float(rate["rate_for_amount"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Currency conversion response is malformed") from exc


def install_currency_converter5() -> None:
    """Replace ToolSandbox's retired Currency Converter 18 backend in-process.

    The public function name, signature and ToolSandbox registration metadata are
    retained, so scenario tool traces and the official evaluator remain unchanged.
    """

    from tool_sandbox.tools import rapid_api_search_tools as upstream

    original = upstream.convert_currency
    if getattr(original, "_routerlab_currency_provider", None) == PROVIDER_HOST:
        return

    @wraps(original)
    def implementation(
        amount: float | int,
        from_currency_code: str,
        to_currency_code: str,
    ) -> float:
        upstream.validate_currency_code(from_currency_code)
        upstream.validate_currency_code(to_currency_code)
        response = upstream.rapid_api_get_request(
            url=CONVERT_URL,
            params={
                "format": "json",
                "from": from_currency_code.upper(),
                "to": to_currency_code.upper(),
                "amount": amount,
            },
            headers={"X-RapidAPI-Host": PROVIDER_HOST},
        )
        return parse_converted_amount(response, to_currency_code)

    typed_implementation = upstream.typechecked(implementation)
    convert_currency = upstream.register_as_tool(
        visible_to=original.visible_to,
        backend=original.backend,
    )(typed_implementation)
    convert_currency._routerlab_currency_provider = PROVIDER_HOST  # type: ignore[attr-defined]
    upstream.convert_currency = convert_currency
