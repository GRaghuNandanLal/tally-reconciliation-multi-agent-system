"""``python -m tally_recon``: validate config, then serve.

A configuration problem prints one line naming the variables and exits 1, before any
connection is attempted.
"""

from __future__ import annotations

import sys

import uvicorn

from tally_recon.api.app import create_app
from tally_recon.config import AppEnv, load_settings
from tally_recon.errors import ConfigError
from tally_recon.logging import configure_logging


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"{exc.code.value}: {exc.detail}", file=sys.stderr)
        return 1
    configure_logging(settings.log_level, json=settings.app_env is not AppEnv.LOCAL)
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        proxy_headers=True,
        forwarded_allow_ips=settings.trusted_proxy_ips,
        log_config=None,  # structlog owns logging
        access_log=False,  # the request middleware logs requests with their request id
        timeout_graceful_shutdown=int(settings.shutdown_grace_s) + 5,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
