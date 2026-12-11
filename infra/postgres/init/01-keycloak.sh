#!/bin/sh
# Runs once, when the data volume is first created: a separate database and login for Keycloak,
# so the identity provider cannot read the assistant's tables (and the other way round).
set -eu
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  -v kc_password="$KEYCLOAK_DB_PASSWORD" <<'SQL'
CREATE ROLE keycloak LOGIN PASSWORD :'kc_password';
CREATE DATABASE keycloak OWNER keycloak;
REVOKE ALL ON DATABASE helix FROM PUBLIC;
SQL
