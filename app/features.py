"""Минимальный RESP клиент с AUTH, ограничениями ответа и тайм-аутом."""
import math
import os
import socket


def command(stream, *args):
    parts = [str(x).encode() for x in args]
    stream.write(b"*%d\r\n" % len(parts) + b"".join(b"$%d\r\n" % len(x) + x + b"\r\n" for x in parts))
    stream.flush()
    line = stream.readline(4096)
    if not line.endswith(b"\r\n"):
        raise RuntimeError("Invalid Redis response")
    if line.startswith(b"+"):
        return line[1:-2]
    if not line.startswith(b"$"):
        raise RuntimeError("Redis command failed")
    size = int(line[1:-2])
    if not 0 <= size <= 128:
        raise ValueError("Missing or invalid feature")
    value = stream.read(size)
    if len(value) != size or stream.read(2) != b"\r\n":
        raise RuntimeError("Truncated Redis response")
    return value


def feature_gain():
    with socket.create_connection((os.getenv("REDIS_HOST", "redis"), int(os.getenv("REDIS_PORT", "6379"))), timeout=2) as sock:
        with sock.makefile("rwb") as stream:
            if command(stream, "AUTH", os.environ["REDIS_PASSWORD"]) != b"OK":
                raise RuntimeError("Redis authentication failed")
            value = float(command(stream, "GET", "mnist:gain"))
    if not math.isfinite(value) or not 0 <= value <= 10:
        raise ValueError("Feature gain must be finite and between 0 and 10")
    return value
