#!/bin/bash
# Espera a que el servidor responda y abre la pantalla en Firefox a pantalla completa.
URL=http://localhost:8091
for i in $(seq 120); do
  curl -s --max-time 2 "$URL/estado" >/dev/null && break
  sleep 1
done
exec firefox --kiosk "$URL"
