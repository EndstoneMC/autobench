"""Self-signed offline login: the ES384 identity token and the client data JWT."""

import base64
import json
import struct
import time
import uuid
from typing import Any

import nethernet
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

SELF_SIGNED_AUTHENTICATION_TYPE = 2
MULTIPLAYER_AUDIENCE = "api://auth-minecraft-services/multiplayer"
TOKEN_LIFETIME_SECONDS = 31536000
DEVICE_MODEL = "autobench"
UNKNOWN_BUILD_PLATFORM = -1
PLATFORM_TYPE = 1
MOUSE_INPUT_MODE = 1
GUI_SCALE = -1
LANGUAGE_CODE = "en_GB"
SKIN_SIZE = 64
SKIN_ID = "autobench-bot-skin"
SKIN_RESOURCE_PATCH = b'{"geometry":{"default":"geometry.humanoid.custom"}}'
SKIN_GEOMETRY_ENGINE_VERSION = b"1.14.0"
SKIN_COLOR = "#ffb37b62"
SKIN_PIXEL = bytes([0x80, 0x80, 0x80, 0xFF])
SIGNATURE_PART_BYTES = 48


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def sign_jwt(key: ec.EllipticCurvePrivateKey, public_key: str, claims: dict[str, Any]) -> str:
    header = {"alg": "ES384", "x5u": public_key}
    signing_input = ".".join(b64url(json.dumps(part, separators=(",", ":")).encode()) for part in (header, claims))
    r, s = decode_dss_signature(key.sign(signing_input.encode(), ec.ECDSA(hashes.SHA384())))
    return (
        f"{signing_input}.{b64url(r.to_bytes(SIGNATURE_PART_BYTES, 'big') + s.to_bytes(SIGNATURE_PART_BYTES, 'big'))}"
    )


def length_prefixed(data: bytes) -> bytes:
    return struct.pack("<I", len(data)) + data


SKIN = {
    "SkinId": SKIN_ID,
    "SkinData": b64(SKIN_PIXEL * SKIN_SIZE * SKIN_SIZE),
    "SkinImageWidth": SKIN_SIZE,
    "SkinImageHeight": SKIN_SIZE,
    "CapeData": "",
    "CapeImageWidth": 0,
    "CapeImageHeight": 0,
    "SkinResourcePatch": b64(SKIN_RESOURCE_PATCH),
    "SkinGeometryData": "",
    "SkinGeometryDataEngineVersion": b64(SKIN_GEOMETRY_ENGINE_VERSION),
    "SkinAnimationData": "",
    "AnimatedImageData": [],
    "ArmSize": "wide",
    "SkinColor": SKIN_COLOR,
    "PersonaPieces": [],
    "PieceTintColors": [],
    "TrustedSkin": False,
    "PremiumSkin": False,
    "PersonaSkin": False,
    "OverrideSkin": False,
    "CapeOnClassicSkin": False,
    "CapeId": "",
    "ProfileHash": "",
}


class Login:
    """A player identity: `name` and `player_id` fixed by the caller, a fresh key per login."""

    def __init__(self, name: str, player_id: uuid.UUID, server_address: str, game_version: str) -> None:
        self.name = name
        self.player_id = player_id
        self.server_address = server_address
        self.game_version = game_version
        self.key = ec.generate_private_key(ec.SECP384R1())
        der = self.key.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        self.public_key = b64(der)
        self.token = sign_jwt(
            self.key,
            self.public_key,
            {
                "xid": "",
                "mid": "",
                "nid": "",
                "pid": "",
                "xname": name,
                "nname": "",
                "pname": "",
                "exp": int(time.time()) + TOKEN_LIFETIME_SECONDS,
                "cpk": self.public_key,
                "aud": MULTIPLAYER_AUDIENCE,
                "leguuid": str(player_id),
            },
        )

    def signer(self) -> nethernet.PlayerSigner:
        return nethernet.PlayerSigner(self.token, self.key)

    def connection_request(self) -> bytes:
        auth = json.dumps({"Token": self.token, "AuthenticationType": SELF_SIGNED_AUTHENTICATION_TYPE}).encode()
        return length_prefixed(auth) + length_prefixed(self.client_data().encode())

    def client_data(self) -> str:
        claims = {
            "SelfSignedId": str(self.player_id),
            "ServerAddress": self.server_address,
            "ClientRandomId": self.player_id.int >> 65,
            **SKIN,
            "ClientIsEditorCapable": False,
            "ClientEditorConnectionIntent": 0,
            "GameVersion": self.game_version,
            "DeviceModel": DEVICE_MODEL,
            "DeviceOS": UNKNOWN_BUILD_PLATFORM,
            "DefaultInputMode": MOUSE_INPUT_MODE,
            "CurrentInputMode": MOUSE_INPUT_MODE,
            "GuiScale": GUI_SCALE,
            "LanguageCode": LANGUAGE_CODE,
            "ThirdPartyName": self.name,
            "PlatformOnlineId": "",
            "PlatformOfflineId": "",
            "PlatformType": PLATFORM_TYPE,
            "DeviceId": str(self.player_id),
            "CompatibleWithClientSideChunkGen": True,
            "MemoryTier": 0,
            "MaxViewDistance": 0,
            "GraphicsMode": 1,
            "UIProfile": 0,
            "FilterProfanity": False,
        }
        return sign_jwt(self.key, self.public_key, claims)
