#!/bin/bash
# Instala el arranque automático (sin sudo): servidor como servicio de usuario + pantalla al iniciar sesión.
set -e
D="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/.config/systemd/user ~/.config/autostart
cp "$D/utopia.service" ~/.config/systemd/user/utopia.service
cp "$D/utopia-pantalla.desktop" ~/.config/autostart/utopia-pantalla.desktop
chmod +x "$D/abrir_pantalla.sh"
systemctl --user daemon-reload
systemctl --user enable utopia.service
loginctl enable-linger "$USER"       # arranca al prender, aunque nadie haya iniciado sesión
systemctl --user restart utopia.service
echo "Listo. Estado: systemctl --user status utopia   ·   Registro: journalctl --user -u utopia -f"
