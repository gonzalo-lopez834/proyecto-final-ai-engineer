"""Personal data must be masked before a trace leaves the machine; legal text must survive."""

import pytest

from tenant_copilot.observability.redaction import REDACTED, redact_pii


@pytest.mark.parametrize(
    "text",
    [
        "escribime a juan.perez@example.com por favor",
        "CUIT 20-12345678-9 del locador",
        "CUIL 20123456789",
        "DNI 12.345.678 de la locataria",
        "DNI N° 30123456",
        "documento 30.123.456",
        "CBU 0170099220000067797370 del banco",
        "llamame al +54 9 11 5555-1234",
        "tel 011 5555 1234",
    ],
)
def test_personal_identifiers_are_masked(text: str) -> None:
    redacted = redact_pii(text)

    assert REDACTED in redacted
    for secret in ("example.com", "12345678", "12.345.678", "30123456", "30.123.456",
                   "0170099220000067797370", "5555"):
        assert secret not in redacted


@pytest.mark.parametrize(
    "text",
    [
        "Ley 27.551, artículo 14",
        "DNU 70/2023 art. 257",
        "[ccyc_locacion:1198] plazo de dos años",
        "alquiler de $350.000 por mes",
        "alquiler de $1.250.000 por mes",
        "alquiler de $ 1.250.000 por mes",
        "depósito de 3.500.000 pesos",
        "plazo de 24 meses desde el 1 de marzo de 2026",
        "Código Civil y Comercial, artículos 1187 a 1226",
        "",
    ],
)
def test_legal_text_and_amounts_are_left_untouched(text: str) -> None:
    assert redact_pii(text) == text


def test_the_surrounding_text_is_preserved() -> None:
    assert redact_pii("Contacto: a@b.com, plazo 24 meses") == f"Contacto: {REDACTED}, plazo 24 meses"


def test_nested_structures_are_redacted_recursively() -> None:
    data = {
        "task": "revisar",
        "messages": [{"content": "mi mail es a@b.com"}, ("DNI 12.345.678", 3)],
        "count": 7,
        "flag": True,
        "nothing": None,
    }

    assert redact_pii(data) == {
        "task": "revisar",
        "messages": [{"content": f"mi mail es {REDACTED}"}, (f"{REDACTED}", 3)],
        "count": 7,
        "flag": True,
        "nothing": None,
    }


def test_the_input_is_not_mutated() -> None:
    data = {"text": "a@b.com"}

    redact_pii(data)

    assert data == {"text": "a@b.com"}


def test_dictionary_keys_are_kept() -> None:
    assert set(redact_pii({"a@b.com": 1, "plain": 2})) == {"a@b.com", "plain"}
