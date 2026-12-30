"""Thai or English text for one request, from its Accept-Language header. Thai unless English comes first."""

from contextvars import ContextVar

ENGLISH: ContextVar[bool] = ContextVar("english", default=False)


def t(th: str, en: str) -> str:
    return en if ENGLISH.get() else th
