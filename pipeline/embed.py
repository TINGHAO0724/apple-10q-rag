"""Stage 3 — Embeddings: text vectors + image captions via Claude."""

import base64
import anthropic


_MEDIA_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "webp": "image/webp",
}


def caption_image(data: bytes, ext: str, client: anthropic.Anthropic) -> str:
    """Return a 1-2 sentence caption for an image extracted from an Apple 10-Q."""
    b64 = base64.standard_b64encode(data).decode()
    media_type = _MEDIA_TYPES.get(ext.lower(), "image/png")
    try:
        resp = client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=200,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": media_type, "data": b64},
                    },
                    {
                        "type": "text",
                        "text": (
                            "This image is from an Apple Inc. 10-Q SEC filing. "
                            "Describe it in 1-2 sentences, focusing on any financial data, "
                            "chart trends, logos, or diagrams shown."
                        ),
                    },
                ],
            }],
        )
        return resp.content[0].text.strip()
    except Exception as e:
        return f"[Image — caption unavailable: {e}]"


class Embedder:
    """Thin wrapper around SentenceTransformer for batch text embedding."""

    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(self.MODEL_NAME)
        self.dims: int = self._model.get_embedding_dimension()

    def embed_batch(self, texts: list[str], batch_size: int = 128) -> list[list[float]]:
        results: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            vecs = self._model.encode(texts[i:i + batch_size], normalize_embeddings=True)
            results.extend(vecs.tolist())
        return results

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]
