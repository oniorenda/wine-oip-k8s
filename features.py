import math
import socket

import numpy as np

N_FEATURES = 13
FLOAT32_MAX = float(np.finfo(np.float32).max)


class FeatureStoreError(Exception):
    pass


class RedisFeatureStore:
    def __init__(self, host: str, port: int, password: str | None, key_prefix: str, timeout: float = 2.0):
        self.host = host
        self.port = port
        self.password = password
        self.key_prefix = key_prefix
        self.timeout = timeout

    def get_rows(self, ids: list[str]) -> list[list[float] | None]:
        keys = [self.key_prefix + wine_id for wine_id in ids]
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
                reader = sock.makefile("rb")
                if self.password:
                    send_command(sock, "AUTH", self.password)
                    read_reply(reader)
                send_command(sock, "MGET", *keys)
                values = read_reply(reader)
        except (OSError, ValueError) as e:
            raise FeatureStoreError(f"feature store unavailable: {e}") from e

        if not isinstance(values, list) or len(values) != len(keys):
            raise FeatureStoreError("unexpected reply from feature store")
        return [None if value is None else parse_row(value) for value in values]


def send_command(sock: socket.socket, *args: str) -> None:
    parts = [f"*{len(args)}\r\n".encode()]
    for arg in args:
        data = arg.encode()
        parts.append(f"${len(data)}\r\n".encode() + data + b"\r\n")
    sock.sendall(b"".join(parts))


def read_line(reader) -> bytes:
    line = reader.readline(64 * 1024)
    if not line.endswith(b"\r\n"):
        raise ValueError("connection closed")
    return line[:-2]


def read_reply(reader):
    line = read_line(reader)
    kind, rest = line[:1], line[1:]
    if kind == b"+":
        return rest.decode()
    if kind == b"-":
        raise FeatureStoreError(rest.decode(errors="replace"))
    if kind == b":":
        return int(rest)
    if kind == b"$":
        size = int(rest)
        if size < 0:
            return None
        data = reader.read(size + 2)
        if len(data) != size + 2:
            raise ValueError("connection closed")
        return data[:-2].decode(errors="replace")
    if kind == b"*":
        count = int(rest)
        if count < 0:
            return None
        return [read_reply(reader) for _ in range(count)]
    raise ValueError("unknown reply type")


def parse_row(value: str) -> list[float]:
    parts = value.split(",")
    if len(parts) != N_FEATURES:
        raise FeatureStoreError(f"stored row has {len(parts)} values, expected {N_FEATURES}")
    row = []
    for part in parts:
        try:
            number = float(part)
        except ValueError:
            raise FeatureStoreError("stored row contains a non-numeric value") from None
        if not math.isfinite(number) or abs(number) > FLOAT32_MAX:
            raise FeatureStoreError("stored row contains a value outside FP32 range")
        row.append(number)
    return row
