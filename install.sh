#!/usr/bin/env bash
#
# install.sh - build EOL_Tester.exe from this folder and install it on this PC.
#
# Run from Git Bash on the tester PC, with the program closed:
#
#     ./install.sh                  # build, install, check, add shortcuts
#     ./install.sh --help           # every option
#
# To update the station later: git pull, then ./install.sh again.
#
# The program is built as one folder with its libraries beside the .exe
# (--contents-directory .), not as a single file: every module finds its
# settings next to itself and several write them there - cameras, taught
# parts, COM ports. A single-file program would lose them each time it closed.

set -euo pipefail

APP_NAME="EOL Tester"
EXE_NAME="EOL_Tester"
ENTRY="mainconsole.py"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# As C:/... for Python, which Git Bash gives /c/... unchanged if it holds a '
command -v cygpath >/dev/null && HERE="$(cygpath -m "$HERE")"
cd "$HERE"

VENV="build/venv"
VPY="$VENV/Scripts/python.exe"
DIST="build/dist/$EXE_NAME"
ICON="build/app.ico"
DEST="${LOCALAPPDATA:-$HOME/AppData/Local}/Programs/$APP_NAME"

DO_BUILD=1
DO_INSTALL=1
MAKE_SHORTCUTS=1
CLEAN=0
CONSOLE=0
INIT_DB=0
RESET_CONFIG=0

usage() {
    cat <<'USAGE'
Usage: ./install.sh [options]

  --build-only     Build build/dist/EOL_Tester and stop.
  --install-only   Skip the build; install what is in build/dist/EOL_Tester.
  --dest <path>    Install folder (also --dir).
                   Default: %LOCALAPPDATA%\Programs\EOL Tester
  --no-shortcut    Do not add the Desktop and Start Menu shortcuts.
  --clean          Delete the last build before building.
  --console        Build a program that opens with a terminal. The default one
                   has none, and keeps those lines in logs\terminal.log.
  --init-db        Also create the MySQL database and its tables. The program
                   does this itself at each start; use it to test the login.
  --reset-config   Replace the station's settings with the ones in this folder.
  -h, --help       Show this message.

The station's settings
  .config, camera_cfg.ini, vision_config.json, the PLC address and employee
  code .txt files, the label .prn files and vision_models/ are copied from this
  folder when the station does not have them yet. One it has is never touched,
  so an update keeps its COM ports, cameras, taught parts and labels. From then
  on change them in the install folder: the ones here are no longer read.
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --build-only)   DO_INSTALL=0 ;;
        --install-only) DO_BUILD=0 ;;
        --dest|--dir)   [ $# -ge 2 ] || { echo "$1 needs a folder" >&2; exit 2; }
                        DEST="$2"; shift ;;
        --no-shortcut)  MAKE_SHORTCUTS=0 ;;
        --clean)        CLEAN=1 ;;
        --console)      CONSOLE=1 ;;
        --init-db)      INIT_DB=1 ;;
        --reset-config) RESET_CONFIG=1 ;;
        -h|--help)      usage; exit 0 ;;
        *)              echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
command -v cygpath >/dev/null && DEST="$(cygpath -m "$DEST")"

say()  { printf '\n==> %s\n' "$*"; }
note() { printf '    %s\n' "$*"; }
warn() { printf '    WARNING: %s\n' "$*"; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# --- One run at a time ----------------------------------------------------
# Two at once would share build/venv, and could leave it half written.
mkdir -p build
LOCK_DIR="build/.install.lock"
STAMP="build/.build.stamp"
mkdir "$LOCK_DIR" 2>/dev/null || die "Another install.sh is running. If not, delete the folder
       $HERE/$LOCK_DIR and try again."
trap 'rm -f "$STAMP"; rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM

running() { tasklist 2>/dev/null | grep -qi "^$EXE_NAME.exe"; }
! running || die "$APP_NAME is running. Close it, then run this again."

# --- What goes beside the program -----------------------------------------
# Data files a module reads from its own folder aren't picked up with the
# code. Without colour_presets.json camera 2 would name stripe colours from
# the marker app's defaults instead of its own calibrated ones.
DATA_FILES=(vision_engine/stripes/colour_presets.json)
# Shipped with every install, replacing the old copy
APP_DIRS=(assets)
# The station's own: copied when missing, never replaced
CONFIG_FILES=(.config camera_cfg.ini vision_config.json plc_config.json
              process_monitor_config.json)
CONFIG_DIRS=(vision_models)
# Without these a station cannot test; what each is for is on the Help page
NEEDED_FILES=(MachineOnPLCCoilAddress.txt ProcessStatus.txt ProgramSelectionInPLC.txt
              InputRegisters.txt InputSensors.txt EmployeeCodes.txt
              BarcodePrintFileNames.txt partlabels.txt)

# --- Build ------------------------------------------------------------------
if [ "$DO_BUILD" = 1 ]; then
    say "Finding Python"
    PY=""
    for candidate in "py -3" python python3; do
        if $candidate -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
            PY="$candidate"; break
        fi
    done
    [ -n "$PY" ] || die "Python 3.10 or newer was not found. Install it from python.org
       (tick 'tcl/tk' and 'Add to PATH'), then run this again."
    note "$($PY --version 2>&1)"
    $PY -c 'import tkinter' 2>/dev/null \
        || die "This Python has no tkinter. Run its installer again and tick 'tcl/tk and IDLE'."

    say "Preparing the build environment ($VENV)"
    [ -f "$VPY" ] || $PY -m venv "$HERE/$VENV"
    [ -f "$VPY" ] || die "$VENV looks broken. Delete that folder and run this again."
    # Downloads only what is missing, so an update usually needs no internet
    "$VPY" -m pip install --quiet --disable-pip-version-check \
        -r requirements.txt "pyinstaller>=6.0" \
        || die "The Python libraries could not be installed. The first run needs the internet."

    if [ "$CLEAN" = 1 ]; then
        say "Deleting the last build"
        rm -rf "$DIST" build/work "build/$EXE_NAME.spec"
    fi

    # The company's logo as the program's icon
    "$VPY" - assets/infac_india.png "$ICON" <<'PY'
import sys
from PIL import Image
logo = Image.open(sys.argv[1]).convert("RGBA")
logo.thumbnail((240, 240), Image.Resampling.LANCZOS)
icon = Image.new("RGBA", (256, 256), "white")
icon.paste(logo, ((256 - logo.width) // 2, (256 - logo.height) // 2), logo)
icon.save(sys.argv[2], sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
PY

    say "Building $EXE_NAME.exe (a few minutes)"
    ARGS=(--noconfirm --onedir --name "$EXE_NAME" --contents-directory . --icon app.ico
          --distpath build/dist --workpath build/work --specpath build --log-level WARN)
    if [ "$CONSOLE" = 1 ]; then ARGS+=(--console); else ARGS+=(--windowed); fi
    for file in "${DATA_FILES[@]}"; do
        ARGS+=(--add-data "$HERE/$file;$(dirname "$file")")
    done
    # The MySQL driver loads its error messages and login plugins by name
    # while connecting, so the build can't see them: without them logins fail
    # and every database error reads "No localization support".
    ARGS+=(--collect-all customtkinter
           --collect-submodules mysql.connector
           --hidden-import babel.numbers
           --hidden-import pynput.keyboard._win32
           --hidden-import pynput.mouse._win32)

    # An interrupted build leaves the last one standing; the .exe has to be
    # newer than this file to count as this run's
    : > "$STAMP"
    "$VPY" -m PyInstaller "${ARGS[@]}" "$ENTRY" || die "The build failed; see the lines above."
    [ "$DIST/$EXE_NAME.exe" -nt "$STAMP" ] \
        || die "This run did not write $DIST/$EXE_NAME.exe. Run it again with --clean."
    for dir in "${APP_DIRS[@]}"; do cp -r "$dir" "$DIST/"; done
    note "built $DIST"
fi

[ "$DO_INSTALL" = 1 ] || exit 0

# --- Install ----------------------------------------------------------------
[ -f "$DIST/$EXE_NAME.exe" ] || die "$DIST not found. Run this without --install-only."

# Refused before anything is copied: an old build would install without a word
STALE=0
while IFS= read -r file; do
    if [ "$file" -nt "$DIST/$EXE_NAME.exe" ]; then
        note "changed after the build: $file"
        STALE=$((STALE + 1))
    fi
done < <(printf '%s\n' *.py; find vision_engine marker_engine -name '*.py')
[ "$STALE" -eq 0 ] || die "$STALE file(s) are newer than the build. Run this without --install-only."

say "Installing to $DEST"
case "$(printf '%s' "$DEST" | tr 'A-Z' 'a-z')" in
    */program\ files*) warn "Under Program Files the program cannot save its settings unless
             it is run as administrator." ;;
esac
! running || die "$APP_NAME is running. Close it, then run this again."
if [ -f "$DEST/$EXE_NAME.exe" ]; then note "found an install there: updating it"; fi
mkdir -p "$DEST/logs"
cp -r "$DIST/." "$DEST/"

# --- The station's settings -------------------------------------------------
say "Settings in $DEST"
provide() {
    local name="$1"
    if [ ! -e "$DEST/$name" ]; then
        cp -r "$name" "$DEST/"
        note "copied   $name"
    elif [ "$RESET_CONFIG" = 1 ]; then
        cp -r "$name" "$DEST/"
        note "replaced $name"
    elif [ -f "$name" ] && ! diff -q --strip-trailing-cr "$name" "$DEST/$name" >/dev/null; then
        note "kept     $name (the one in this folder is different)"
    else
        note "kept     $name"
    fi
}
for name in "${CONFIG_FILES[@]}" "${CONFIG_DIRS[@]}" *.txt *.prn; do
    [ -e "$name" ] && [ "$name" != requirements.txt ] || continue
    provide "$name"
done

# --- Check --------------------------------------------------------------------
say "Checking the install"
MISSING=0
for name in "$EXE_NAME.exe" "${DATA_FILES[@]}" "${APP_DIRS[@]}"; do
    if [ -e "$DEST/$name" ]; then note "ok       $name"
    else note "MISSING  $name"; MISSING=$((MISSING + 1)); fi
done
if ( : > "$DEST/.writetest" ) 2>/dev/null; then
    rm -f "$DEST/.writetest"
    note "ok       the folder can be written to"
else
    note "MISSING  the folder cannot be written to, so no setting could be saved"
    MISSING=$((MISSING + 1))
fi
[ "$MISSING" -eq 0 ] || die "$MISSING item(s) missing; see the list above."
LACKING=()
for name in "${NEEDED_FILES[@]}"; do
    if [ -s "$DEST/$name" ]; then note "ok       $name"
    else warn "$name is missing or empty"; LACKING+=("$name"); fi
done

# --- Database -----------------------------------------------------------------
if [ "$INIT_DB" = 1 ]; then
    say "Creating the database"
    [ -f "$VPY" ] || die "--init-db needs $VENV. Run this without --install-only."
    "$VPY" -c 'import db; db.init_database(raise_on_error=True)' \
        || die "The database could not be reached. Check that MySQL is running, and the login in db.py."
    note "ok"
fi

# --- Shortcuts ----------------------------------------------------------------
# The values go by environment, so any character in a path is safe
if [ "$MAKE_SHORTCUTS" = 1 ]; then
    say "Adding the shortcuts"
    LINK_NAME="$APP_NAME" LINK_DIR="$(cygpath -w "$DEST")" \
    LINK_EXE="$(cygpath -w "$DEST/$EXE_NAME.exe")" \
    powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command '
        $ErrorActionPreference = "Stop"
        try {
            $shell = New-Object -ComObject WScript.Shell
            $places = @([Environment]::GetFolderPath("Desktop"),
                        [Environment]::GetFolderPath("Programs"))
            foreach ($place in $places) {
                $path = Join-Path $place ($env:LINK_NAME + ".lnk")
                $link = $shell.CreateShortcut($path)
                $link.TargetPath = $env:LINK_EXE
                $link.Arguments = ""
                $link.WorkingDirectory = $env:LINK_DIR
                $link.IconLocation = $env:LINK_EXE + ",0"
                $link.Description = "End of line tester"
                $link.Save()
                if (-not (Test-Path -LiteralPath $path)) { throw "$path was not made" }
                Write-Output "    $path"
            }
        } catch { Write-Output "    $_"; exit 1 }' \
        || die "The program is installed, but its shortcuts could not be added."
fi

say "Installed"
note "Start $APP_NAME from its Desktop shortcut."
note "Program and settings: $DEST"
if [ "${#LACKING[@]}" -gt 0 ]; then
    note "Before testing, add these files there: ${LACKING[*]}"
fi
