#!/bin/bash
# One-time sign-in, run by the owner: Google login, one T4 machine, Drive consent, then the service.
set -e
cd /
C="sudo -u p-raynet-colab env HOME=/srv/raynet-colab/veri PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring /srv/raynet-colab/app/.venv/bin/colab"
echo "1/3 Google girisi"
$C sessions
echo "2/3 T4 aciliyor"
$C sessions | grep -q '\[raynet\]' || $C new -s raynet --gpu T4
echo "3/3 Drive izni"
# CLI 0.8 returns 0 even when the mount fails, so look at the mount itself.
$C drivemount -s raynet || true
if ! $C ls -s raynet /content/drive/MyDrive | grep -q raynet-crc; then
  $C stop -s raynet
  echo "HATA: Drive baglanamadi, T4 birakildi."
  exit 1
fi
sudo systemctl enable p-raynet-colab
sudo systemctl restart p-raynet-colab
echo "TAMAM: egitim sunucudan yonetiliyor, bu pencereyi kapatabilirsin."
