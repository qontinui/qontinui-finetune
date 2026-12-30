"""Turn the image reference of a VLM training sample into a local path."""

from __future__ import annotations

from urllib.request import url2pathname

_FILE_SCHEME = "file://"


def image_path_from_uri(raw: str) -> str:
    """Return the local path for ``raw``, a ``file:`` URI or a plain path.

    The exporters write ``Path.as_uri()``, so the URI is percent-decoded and a
    POSIX path keeps its leading slash. ``urlparse`` is not used: older exports
    did not encode their paths, and it would cut one at a literal ``#``. A
    network share is ``file://server/share/x.png`` and needs its ``//`` back.
    """
    if not raw.startswith(_FILE_SCHEME):
        return raw
    path = raw[len(_FILE_SCHEME) :]
    if not path.startswith("/") and path[1:2] != ":":
        path = f"//{path}"
    return url2pathname(path)
