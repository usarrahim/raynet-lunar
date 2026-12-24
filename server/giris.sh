#!/bin/bash
# Opens one T4 machine, mounts Drive, and starts the service. Needs one consent click by the owner:
# open the printed link, allow Drive, then run "touch ~/raynet-onay" on the server.
set -e
cd /
C="sudo -u p-raynet-colab env HOME=/srv/raynet-colab/veri PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring /srv/raynet-colab/app/.venv/bin/colab"
OK=$HOME/raynet-onay
rm -f "$OK"

press_enter() {  # wait up to 20 minutes for the approval file, then send Enter to the CLI
  for _ in $(seq 1200); do [ -f "$OK" ] && break; sleep 1; done
  echo
  sleep 5
}

mounted() { $C ls -s raynet /content/drive/MyDrive </dev/null 2>&1 | grep -q raynet-crc; }

echo "1/3 Google girisi"
$C sessions </dev/null
echo "2/3 T4 aciliyor"
$C sessions </dev/null | grep -q '\[raynet\]' || $C new -s raynet --gpu T4 </dev/null
echo "3/3 Drive izni"
# CLI 0.8 returns 0 even when the mount fails, so look at the mount itself. The first mount can
# fail when the consent takes long. The machine keeps the consent, so a second try can work.
for try in 1 2 3; do
  echo "deneme $try"
  press_enter | script -qec "$C drivemount -s raynet" /dev/null || true
  mounted && break
  [ -f "$OK" ] || break
done
rm -f "$OK"
if ! mounted; then
  $C stop -s raynet </dev/null
  echo "HATA: Drive baglanamadi, T4 birakildi."
  exit 1
fi
# New small files for the pipeline wait in ~/raynet-yukle. They go to /content, the pipeline
# copies them to Drive, and nothing stays on the server.
for f in "$HOME"/raynet-yukle/*; do
  [ -f "$f" ] || continue
  sudo install -o p-raynet-colab -m 600 "$f" "/srv/raynet-colab/veri/$(basename "$f")"
  $C upload -s raynet "/srv/raynet-colab/veri/$(basename "$f")" "/content/$(basename "$f")" </dev/null
  sudo rm -f "/srv/raynet-colab/veri/$(basename "$f")"
  $C ls -s raynet /content </dev/null 2>&1 | grep -q "$(basename "$f")" && rm -f "$f" || echo "UYARI: $(basename "$f") yuklenmedi"
done
sudo systemctl enable p-raynet-colab
sudo systemctl restart p-raynet-colab
echo "TAMAM: is sunucudan yonetiliyor."
