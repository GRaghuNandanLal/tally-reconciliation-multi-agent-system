#!/bin/sh
# Container entrypoint.
#
#   serve    (default) apply migrations, then serve. Migrations run here, before the app,
#            because Render's free plan has no pre-deploy step; set MIGRATE_ON_START=false
#            when a platform pre-deploy step (`entrypoint migrate`) runs them instead.
#   migrate  apply migrations and exit.
#   *        run any other command, e.g. `entrypoint python scripts/...`.
#
# `exec` makes the app PID 1, so it receives SIGTERM directly and shuts down gracefully
# (in-flight runs are recorded as interrupted; see docs/error-handling.md §4.3).
set -eu

case "${1:-serve}" in
  serve)
    if [ "${MIGRATE_ON_START:-true}" = "true" ]; then
      echo '{"event": "migrations.start", "command": "alembic upgrade head"}' >&2
      alembic upgrade head
      echo '{"event": "migrations.done"}' >&2
    fi
    exec python -m tally_recon
    ;;
  migrate)
    exec alembic upgrade head
    ;;
  *)
    exec "$@"
    ;;
esac
