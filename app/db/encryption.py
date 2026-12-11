from base64 import b64decode

from langgraph.checkpoint.serde.encrypted import EncryptedSerializer

from app.services.errors import ServiceError


def encrypted_serializer() -> EncryptedSerializer:
    try:
        return EncryptedSerializer.from_pycryptodome_aes()
    except ValueError as exc:
        raise ServiceError('CONFIG_INVALID', 'checkpoint_encryption_key') from exc


def decode_legacy_content(value: str | None) -> str | None:
    prefix = 'chatbot.enc.v1:'
    if value is None or not value.startswith(prefix):
        return value
    ciphertext = b64decode(value[len(prefix):], validate=True)
    return encrypted_serializer().cipher.decrypt('aes', ciphertext).decode('utf-8')
