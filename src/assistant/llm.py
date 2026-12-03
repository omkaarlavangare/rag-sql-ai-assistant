"""Hosted chat-model factory."""

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import SecretStr

from assistant.config import Settings
from assistant.llm_gateway import LLMErrorCategory, LLMGatewayError


class LLMConfigurationError(LLMGatewayError):
    """Raised when the selected provider has no configured credentials."""

    def __init__(self, internal_message: str) -> None:
        self.internal_message = internal_message
        super().__init__(LLMErrorCategory.CONFIGURATION, None)


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Create the configured hosted chat model."""
    if settings.llm_provider == "groq":
        if not settings.groq_api_key:
            raise LLMConfigurationError(
                "Set GROQ_API_KEY in your environment or .env file to use the assistant."
            )
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.llm_model,
            api_key=SecretStr(settings.groq_api_key),
            temperature=0,
            timeout=settings.llm_provider_timeout_seconds,
            max_retries=0,
        )

    if not settings.google_api_key:
        raise LLMConfigurationError(
            "Set GOOGLE_API_KEY in your environment or .env file to use Gemini."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        api_key=SecretStr(settings.google_api_key),
        temperature=0,
        timeout=max(1, round(settings.llm_provider_timeout_seconds * 1000)),
        max_retries=1,
    )
