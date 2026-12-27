#!/bin/zsh
set -euo pipefail
cd "${0:A:h}/../.."
project="$PWD"
out="$project/macos/dist"
mkdir -p "$out"
tmp=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
APP_DIR="$tmp/FrigateDetector.app"
resources="$APP_DIR/Contents/Resources"
payload="$resources/app"
mkdir -p "$payload/detector" "$APP_DIR/Contents/MacOS"
# Explicit inputs keep cache files, environments and credentials out of releases.
cp detector/{model_util,zmq_onnx_client}.py "$payload/detector/"
cp macos/requirements-workers.txt "$payload/requirements.txt"
cp README.md LICENSE "$payload/"
cp macos/AppIcon.icns "$resources/"
install -m 755 macos/scripts/FrigateDetector.command "$payload/FrigateDetector.command"
cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>FrigateDetector</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.jcuna.FrigateDetector</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>FrigateDetector</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.2.1</string>
    <key>CFBundleVersion</key>
    <string>4</string>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
    <key>LSUIElement</key>
    <false/>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
PLIST

cat > "$APP_DIR/Contents/MacOS/FrigateDetector" <<'EXEC'
#!/bin/zsh
set -eu
exec /usr/bin/open -a Terminal "${0:A:h}/../Resources/app/FrigateDetector.command"
EXEC
chmod 755 "$APP_DIR/Contents/MacOS/FrigateDetector"
plutil -lint "$APP_DIR/Contents/Info.plist"
zsh -n "$APP_DIR/Contents/MacOS/FrigateDetector"
zsh -n "$payload/FrigateDetector.command"
cd "$tmp"
ditto -c -k --norsrc --keepParent FrigateDetector.app FrigateDetector.app.zip
unzip -tq FrigateDetector.app.zip
shasum -a 256 FrigateDetector.app.zip > FrigateDetector.app.zip.sha256
mv FrigateDetector.app.zip FrigateDetector.app.zip.sha256 "$out/"
echo "Built standalone ZIP and checksum in $out"
