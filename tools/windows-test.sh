#!/usr/bin/env bash
# Windows-Test des echten Installationswegs, vom Mac aus auf dem Gaming-PC (per ssh):
# Arbeitskopie hinüberkopieren -> install_win.ps1 (uv, Python, GPU-Erkennung, Pakete, Modelle) ->
# Server -> /health, /samples, /tts je Engine -> Ergebnisse zurück nach ./windows-test-out/.
# Läuft unter dem normalen Konto des PCs (ssh-Alias aus dem streaming-pc-Repo, mac/install-mac.sh).
#
#   tools/windows-test.sh [Engine … | all]  Standard: xtts f5 moss (nacheinander, eine Installation)
#                                          Engine[+Variante…], z. B. xtts+native (Varianten: windows-test-all.ps1)
#     --amd       AMD-Rechner statt Gaming-PC: erwartet rocm_win, Standard-Engines = all
#     --keep      vorhandene Installation auf dem PC weiterverwenden (sonst jedes Mal frisch)
#     --cold      zusätzlich uvs Wheel-Cache umgehen (echte Erstinstallation inkl. Downloads)
#     --no-wake   PC nicht per Wake-on-LAN wecken, wenn er nicht erreichbar ist
#
# Umgebung (optional):
#   GAMING_PC        ssh-Host-Alias               (Standard: gaming-pc)
#   GAMING_PC_MAC    MAC-Adresse für WoL           (ohne: kein Wake-on-LAN)
#   WOL_BROADCAST    zusätzliche Broadcast-Adresse (z. B. 192.0.2.255; Standard: nur 255.255.255.255)
#   REMOTE_TEST_DIR  Testordner auf dem PC         (Standard: E:/EchokrauttsTest — C: hat zu wenig Platz;
#                                                   mit --amd C:/EchokrauttsTest)
#   AMD_PC           ssh-Host-Alias bei --amd      (Standard: amd-pc)
#   AMD_PC_MAC       MAC-Adresse für WoL bei --amd (ohne: kein Wake-on-LAN)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/windows-test-out"
KEEP=0; COLD=0; WAKE=1; AMD=0; ALL=0; ENGINES=()

for a in "$@"; do
    case "$a" in
        --amd) AMD=1 ;;
        --keep) KEEP=1 ;;
        --cold) COLD=1 ;;
        --no-wake) WAKE=0 ;;
        # pocket-6 = Pocket, 6 Layer; omnivoice-8/-32 = OmniVoice mit 8/32 Schritten;
        # "+variante" (z. B. xtts+native) prüft windows-test-all.ps1
        xtts*|f5*|moss*|pocket*|qwen-0.6b*|qwen-1.7b*|omnivoice*)
            case "${a%%+*}" in
                xtts|f5|moss|pocket|pocket-6|qwen-0.6b|qwen-1.7b|omnivoice|omnivoice-8|omnivoice-32) ENGINES+=("$a") ;;
                *) echo "Unbekannte Engine: $a" >&2; exit 2 ;;
            esac ;;
        all) ALL=1 ;;   # die Liste aller Engines steht nur in windows-test-all.ps1
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "Unbekanntes Argument: $a" >&2; exit 2 ;;
    esac
done

if [[ $AMD -eq 1 ]]; then
    HOST="${AMD_PC:-amd-pc}"; MAC="${AMD_PC_MAC:-}"; MAC_VAR=AMD_PC_MAC
    DIR="${REMOTE_TEST_DIR:-C:/EchokrauttsTest}"
    EXPECT_BACKEND=rocm_win
    [[ ${#ENGINES[@]} -gt 0 ]] || ALL=1
else
    HOST="${GAMING_PC:-gaming-pc}"; MAC="${GAMING_PC_MAC:-}"; MAC_VAR=GAMING_PC_MAC
    DIR="${REMOTE_TEST_DIR:-E:/EchokrauttsTest}"
    EXPECT_BACKEND=cuda
    [[ ${#ENGINES[@]} -gt 0 || $ALL -eq 1 ]] || ENGINES=(xtts f5 moss)
fi
[[ $ALL -eq 1 ]] && ENGINES=()
WOL_BROADCAST="${WOL_BROADCAST:-}"

reachable() { ssh -o ConnectTimeout=5 -o BatchMode=yes "$HOST" exit >/dev/null 2>&1; }
remote()    { ssh -o BatchMode=yes "$HOST" "$1"; }

# 1. PC erreichbar machen
if ! reachable; then
    [[ $WAKE -eq 1 ]] || { echo "$HOST nicht erreichbar (--no-wake)." >&2; exit 1; }
    [[ -n $MAC ]] || { echo "$HOST nicht erreichbar, $MAC_VAR nicht gesetzt (kein Wake-on-LAN)." >&2; exit 1; }
    echo "==> $HOST schläft, sende Wake-on-LAN an $MAC"
    python3 - "$MAC" "$WOL_BROADCAST" <<'EOF'
import socket, sys
mac = bytes.fromhex(sys.argv[1].replace(':', '').replace('-', ''))
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
for addr in ['255.255.255.255'] + [a for a in sys.argv[2:] if a]:
    s.sendto(b'\xff' * 6 + mac * 16, (addr, 9))
EOF
    for _ in $(seq 1 30); do reachable && break; sleep 10; done
    reachable || { echo "$HOST nach 5 min nicht erreichbar." >&2; exit 1; }
fi

# 2. Testordner vorbereiten: alte Server beenden, ohne --keep alles löschen
echo "==> Testordner $DIR auf $HOST vorbereiten"
remote "\$d = '$DIR'
Get-CimInstance Win32_Process | Where-Object { \$_.ExecutablePath -and \$_.ExecutablePath -like ((\$d -replace '/', '\\') + '*') } |
    ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }
if ($KEEP -eq 0 -and (Test-Path \$d)) { cmd /c rd /s /q (\$d -replace '/', '\\') }
New-Item -ItemType Directory -Force \$d | Out-Null
exit 0"   # ohne exit meldet powershell -c den Status des letzten Befehls

# 3. Arbeitskopie übertragen (getrackte + neue, nicht ignorierte Dateien — auch Uncommittetes)
echo "==> Arbeitskopie übertragen"
(cd "$REPO" && git ls-files -co --exclude-standard -z | COPYFILE_DISABLE=1 xargs -0 tar -cf -) |
    ssh -o BatchMode=yes "$HOST" "tar -xf - -C '$DIR'"

# 4. Alle Engines testen: Schleife, Erwartungen und Übersicht liegen in windows-test-all.ps1 (dasselbe
#    Skript startet AMD-Test.bat im Tester-Kit). Es leert windows-test-out vorher selbst.
args="-ExpectBackend $EXPECT_BACKEND"
[[ ${#ENGINES[@]} -gt 0 ]] && args="$args -Engines '${ENGINES[*]}'"
[[ $COLD -eq 1 ]] && args="$args -Cold"
status=0
remote "powershell -NoProfile -ExecutionPolicy Bypass -File '$DIR/tools/windows-test-all.ps1' $args; exit \$LASTEXITCODE" || status=$?

# 5. Ergebnisse holen
# scp statt tar: PowerShell 5.1 kann die Binärausgabe eines nativen Programms (WAV im tar) umkodieren.
rm -rf "$OUT"
scp -q -r -o BatchMode=yes "$HOST:$DIR/windows-test-out" "$REPO/" || echo "Warnung: Ergebnisse nicht abholbar" >&2
echo; echo "Ergebnisse: $OUT"
exit $status
