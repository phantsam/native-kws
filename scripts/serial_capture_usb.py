"""Reset a board on the chip's native USB-Serial/JTAG (board 2, the ESP32-S3) and capture
what it prints. The native-USB counterpart of scripts/serial_capture.py.

Resetting the chip resets its USB peripheral too, so the COM port disappears and comes
back; a handle opened before the reset goes dead. This pulses the reset the way esptool
does (RTS high with DTR low), closes the port, waits for it to re-enumerate, reopens it
and reads. app_main.cpp waits KWS_USB_START_DELAY_MS after boot on native-USB builds so
nothing is printed before the port is back.

  python scripts/serial_capture_usb.py --port COM3 --seconds 20 --out out.txt
"""
import argparse
import re
import time

import serial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--seconds", type=float, default=20, help="how long to read after reopening")
    ap.add_argument("--reopen-timeout", type=float, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    s = serial.Serial(a.port, 115200, timeout=0.2)
    s.dtr = False
    s.rts = True                 # chip into reset
    time.sleep(0.1)
    s.rts = False                # release: normal boot (IO0 not held)
    try:
        s.close()
    except serial.SerialException:
        pass

    t0 = time.time()
    s = None
    while time.time() - t0 < a.reopen_timeout:
        time.sleep(0.2)
        try:
            s = serial.Serial(a.port, 115200, timeout=0.2)
            break
        except serial.SerialException:
            continue
    if s is None:
        raise SystemExit(f"{a.port} did not come back within {a.reopen_timeout} s")
    s.dtr = False
    s.rts = False
    print(f"reopened {a.port} {time.time() - t0:.1f} s after reset")

    buf = bytearray()
    t1 = time.time()
    while time.time() - t1 < a.seconds:
        try:
            buf += s.read(4096)
        except serial.SerialException:
            break
    s.close()
    text = re.sub(r"\x1b\[[0-9;]*m", "", buf.decode("ascii", "replace")).replace("\r", "")
    open(a.out, "w", encoding="utf-8").write(text)
    print(f"{len(buf)} bytes -> {a.out}")


if __name__ == "__main__":
    main()
